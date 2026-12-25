"""Local dataset build, validation gates and atomic publication (TASK 123 §9).

Sequence (staging throughout):

    instrument master -> calendar -> EOD acquisition -> corporate-action
    reconciliation -> price normalization -> quality gate -> news acquisition
    -> sentiment -> daily aggregation -> base dataset -> quant features
    -> macro (side artifact) -> downstream checks -> full validation
    -> generation audit + provenance -> atomic publication

Publication is attempted only when every required gate passes. A failure keeps
the existing ``active.json`` untouched, preserves staging, writes a report and
returns a non-zero exit code. Nothing writes to Supabase.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from app.core.logging import get_logger
from ml.acquisition.capital_flow import build_capital_flow_quality
from ml.acquisition.eod import EODConfig, acquire_eod
from ml.acquisition.instruments import (
    DEFAULT_REFERENCE,
    build_instrument_master,
    save_master,
    validate_master,
)
from ml.acquisition.macro import ingest_world_bank, save_macro
from ml.acquisition.news import (
    build_news_dataset,
    fetch_feed_articles,
    save_news_store,
)
from ml.acquisition.prices import build_clean_prices
from ml.features.quant import build_feature_dataset
from ml.preprocessing.build_base_dataset import run_build
from ml.preprocessing.daily_sentiment import build_daily_sentiment_dataset
from ml.preprocessing.dataset_store import (
    GENERATION_MANIFEST,
    materialize_generation,
    publish_generation,
    read_active_manifest,
    write_json_atomic,
)
from ml.preprocessing.idx_calendar import load_calendar_source, source_metadata
from ml.preprocessing.quality_gate import build_report as build_quality_report
from ml.preprocessing.trading_calendar import derive_trading_calendar, save_calendar
from ml.validation.generation_audit import (
    audit_generation,
    render_markdown as render_audit_markdown,
    write_provenance,
)
from ml.validation.validate_dataset import run_all_checks

logger = get_logger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = _PROJECT_ROOT / "ml" / "data"
DEFAULT_REPORTS = _PROJECT_ROOT / "ml" / "reports"

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_GATE_BLOCKED = 2


@dataclass
class BuildConfig:
    data_root: Path = DEFAULT_DATA_ROOT
    reports_dir: Path = DEFAULT_REPORTS
    run_id: Optional[str] = None
    tickers: Optional[List[str]] = None
    start: date = date(2024, 10, 7)
    end: Optional[date] = None
    universe_scope: str = "IDX30"
    feature_version: str = "quant_features_v1"
    freshness_days: int = 7
    rate_limit_seconds: float = 1.0
    retries: int = 3
    timeout: float = 30.0
    overlap_days: int = 5
    publish: bool = True
    candidate: bool = False
    acquire_news: bool = True
    ingest_macro: bool = True
    accept_corrections: bool = False


@dataclass
class BuildOutcome:
    exit_code: int
    status: str
    report: Dict[str, Any]
    staging_dir: Optional[Path] = None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_run_id(prefix: str = "task123") -> str:
    return f"{prefix}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"


def _sentiment_input(news: pd.DataFrame) -> pd.DataFrame:
    """Adapt the local news store to the daily-sentiment aggregator contract."""
    columns = ["id", "ticker", "sentiment_label", "sentiment_score", "published_at", "scraped_at"]
    if news is None or news.empty:
        return pd.DataFrame(columns=columns)
    mapped = news[news["mapping_status"] == "MAPPED"].copy()
    if mapped.empty:
        return pd.DataFrame(columns=columns)
    mapped = mapped[mapped["sentiment_label"].notna()]
    out = pd.DataFrame({
        "id": mapped["article_id"].astype(str),
        "ticker": mapped["ticker"].astype(str).str.upper(),
        "sentiment_label": mapped["sentiment_label"],
        "sentiment_score": mapped["sentiment_score"],
        "published_at": pd.to_datetime(mapped["published_at"], errors="coerce", utc=True),
        "scraped_at": pd.to_datetime(mapped["scraped_at"], errors="coerce", utc=True),
    })
    return out.reset_index(drop=True)


def run_local_build(config: Optional[BuildConfig] = None) -> BuildOutcome:
    """Execute the full local build. Publication only after all gates pass."""
    config = config or BuildConfig()
    run_id = config.run_id or _new_run_id()
    staging = config.data_root / "staging" / run_id
    if staging.exists():
        raise RuntimeError(f"Staging directory already exists: {staging}")
    staging.mkdir(parents=True, exist_ok=False)
    config.reports_dir.mkdir(parents=True, exist_ok=True)

    previous = read_active_manifest(config.data_root)
    stages: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {}
    failure: Optional[str] = None
    data_as_of: Optional[str] = None

    def stage(name: str, status: str, **details: Any) -> None:
        stages.append({"name": name, "status": status, "details": details})

    tickers = config.tickers or _tracked_tickers()

    try:
        # 1. Instrument master
        master = build_instrument_master(reference_path=DEFAULT_REFERENCE)
        master_errors = validate_master(master)
        if master_errors:
            raise RuntimeError(f"Instrument master invalid: {master_errors[:5]}")
        master_path = config.data_root / "universe" / "instrument_master.json"
        save_master(master, master_path)
        stage("instrument_master", "ok",
              instruments=master["counts"]["total"],
              types=master["counts"]["by_type"],
              complete=master["complete"])
        metrics["instrument_master"] = master["counts"]

        # 2. Calendar source
        calendar_source = load_calendar_source()
        calendar_meta = source_metadata()
        stage("calendar_source", "ok",
              calendar_version=calendar_meta["calendar_version"],
              effective_to=calendar_meta["effective_to"])

        # 3. EOD acquisition
        acquisition = acquire_eod(
            tickers,
            raw_path=config.data_root / "acquisition" / "eod_raw.parquet",
            report_path=config.reports_dir / f"eod_acquisition_{run_id}.json",
            config=EODConfig(
                history_start=config.start,
                end=config.end,
                overlap_days=config.overlap_days,
                rate_limit_seconds=config.rate_limit_seconds,
                retries=config.retries,
                timeout=config.timeout,
                accept_corrections=config.accept_corrections,
            ),
        )
        metrics["eod_acquisition"] = {
            "ok": len(acquisition["ok"]),
            "empty": acquisition["empty"],
            "failed": acquisition["failed"],
            "skipped": len(acquisition["skipped"]),
            "new_rows": acquisition["total_new_rows"],
            "conflicts": acquisition["total_conflicts"],
            "last_date": acquisition["last_date"],
        }
        stage("eod_acquisition",
              "ok" if not acquisition["failed"] else "warning",
              ok=len(acquisition["ok"]), failed=acquisition["failed"],
              new_rows=acquisition["total_new_rows"],
              last_date=acquisition["last_date"])
        if not acquisition["ok"]:
            raise RuntimeError("EOD acquisition produced no usable ticker.")

        raw = pd.read_parquet(config.data_root / "acquisition" / "eod_raw.parquet")

        # 4. Corporate-action reconciliation + 5. price normalization
        built = build_clean_prices(raw, calendar_source=calendar_source)
        if built.frame.empty:
            raise RuntimeError("Clean price dataset is empty.")
        prices_path = staging / "prices_clean.parquet"
        built.frame.to_parquet(prices_path, index=False)
        metrics["prices"] = built.metrics
        data_as_of = built.metrics["last_date"]
        stage("price_normalization", "ok",
              rows=built.metrics["output_rows"],
              tickers=built.metrics["tickers"],
              sessions=built.metrics["sessions"],
              closure_rows_excluded=built.metrics["closure_rows_excluded"],
              split_events=built.metrics["corporate_actions"]["split_events"])

        # 6. Quality gate
        quality = build_quality_report(built.frame, input_path=prices_path)
        (config.reports_dir / f"quality_gate_{run_id}.md").write_text(
            _render_quality(quality), encoding="utf-8"
        )
        metrics["quality_gate"] = {
            "errors": quality.error_count,
            "warnings": quality.warning_count,
            "return_anomalies": len(quality.return_anomalies),
        }
        if quality.has_errors:
            raise RuntimeError(f"Quality gate found {quality.error_count} error(s).")
        stage("quality_gate", "ok", errors=0, warnings=quality.warning_count)

        # 7. News acquisition (local RSS only)
        news_frame = pd.DataFrame()
        if config.acquire_news:
            raw_articles, feed_errors = fetch_feed_articles()
            result = build_news_dataset(raw_articles, watch_tickers=list(tickers))
            news_frame = result.articles
            store_path = config.data_root / "acquisition" / "news_store.parquet"
            if not news_frame.empty:
                save_news_store(news_frame, store_path)
            metrics["news"] = result.report
            stage("news_acquisition",
                  "ok" if not feed_errors or news_frame.shape[0] else "warning",
                  articles=result.report["articles_total"],
                  mapped=result.report["mapped"],
                  feed_errors=len(feed_errors))
        else:
            stage("news_acquisition", "skipped", reason="disabled")

        # 8 + 9. Sentiment processing and daily aggregation
        calendar_path = staging / "trading_calendar.parquet"
        calendar = derive_trading_calendar(built.frame, calendar_source=calendar_source)
        save_calendar(calendar, calendar_path)
        stage("trading_calendar", "ok", sessions=int(calendar["is_trading_day"].sum()))

        sentiment_input = _sentiment_input(news_frame)
        daily_sentiment = build_daily_sentiment_dataset(
            news_df=sentiment_input,
            save=True,
            output_path=staging / "daily_sentiment.parquet",
            calendar_path=calendar_path,
            run_id=run_id,
            reports_dir=config.reports_dir,
        )
        audit = daily_sentiment.attrs.get("mapping_audit", {})
        # Preserve verified prior sentiment observations that remain valid in the
        # new price layer. These are real aggregates already published, not
        # fabricated values; the carry-forward is recorded for audit.
        carry = _carry_forward_sentiment(
            config.data_root, built.frame, staging / "daily_sentiment.parquet"
        )
        if carry is not None:
            daily_sentiment = carry["frame"]
            metrics["sentiment_carry_forward"] = {
                "rows": carry["rows"],
                "source": carry["source"],
            }
        metrics["sentiment"] = {"rows": int(len(daily_sentiment)), **audit}
        stage("sentiment", "ok", rows=int(len(daily_sentiment)),
              carried_forward=(carry or {}).get("rows", 0), **audit)

        # 10. Base dataset
        base = run_build(
            prices_path=prices_path,
            sentiment_path=staging / "daily_sentiment.parquet",
            output_path=staging / "base_dataset.parquet",
            save=True,
        )
        if base.empty:
            raise RuntimeError("Base dataset is empty.")
        stage("base_dataset", "ok", rows=int(len(base)),
              tickers=int(base["ticker"].nunique()))

        # 11. Quant features
        build_feature_dataset(
            input_path=prices_path,
            output_path=staging / "quant_features.parquet",
            manifest_path=config.reports_dir / f"quant_features_{run_id}_manifest.json",
            report_path=config.reports_dir / f"quant_features_{run_id}_quality.json",
        )
        stage("quant_features", "ok")

        # 12. Fundamentals (explicitly unavailable)
        stage("fundamentals", "skipped",
              reason="no verified fundamental dataset installed; IDX reports return HTTP 403")
        metrics["fundamentals"] = {"status": "UNAVAILABLE"}

        # 13. Macro (side artifact, not part of the required generation)
        if config.ingest_macro:
            try:
                macro = ingest_world_bank()
                save_macro(macro.observations, macro.report,
                           config.data_root / "acquisition" / "macro_observations.parquet")
                metrics["macro"] = {
                    "observations": int(len(macro.observations)),
                    "errors": macro.report["errors"],
                }
                stage("macro", "ok",
                      observations=int(len(macro.observations)),
                      errors=len(macro.report["errors"]))
            except Exception as exc:
                metrics["macro"] = {"error": str(exc)}
                stage("macro", "warning", error=str(exc))

        # 14. Capital-flow quality (no provider; classification only)
        cf_quality = build_capital_flow_quality(
            observations=None, price_panel=built.frame
        )
        metrics["capital_flow"] = cf_quality
        stage("capital_flow", "ok", available=cf_quality["actual_flow"].get("describes_money_flow", False))

        # 15. Full validation
        report = run_all_checks(
            base_path=staging / "base_dataset.parquet",
            prices_path=prices_path,
            sentiment_path=staging / "daily_sentiment.parquet",
            as_of_date=date.today(),
            freshness_threshold_days=config.freshness_days,
        )
        counts = report.counts
        metrics["validation"] = {"counts": counts, "age_days": report.metrics.get("age_days")}
        if report.has_failures:
            raise RuntimeError(
                f"TASK 106 validation failed: {counts.get('FAIL', 0)} FAIL check(s)."
            )
        stage("validation", "ok", pass_count=counts.get("PASS", 0),
              warn_count=counts.get("WARN", 0))

        # 16. Generation audit + provenance
        write_provenance(
            staging,
            source_generation=run_id,
            calendar_version=calendar_meta["calendar_version"],
            data_as_of=data_as_of or "",
            feature_version=config.feature_version,
            refreshed_at=_utc_now(),
            universe_scope=config.universe_scope,
            notes=["local-only acquisition (TASK 123); no Supabase writes"],
        )
        audit_report = audit_generation(
            staging, expected_calendar_version=calendar_meta["calendar_version"]
        )
        if audit_report["status"] == "FAIL":
            fails = [c["name"] for c in audit_report["checks"] if c["status"] == "FAIL"]
            raise RuntimeError(f"Generation audit FAILED: {fails}")
        (config.reports_dir / f"generation_audit_{run_id}.md").write_text(
            render_audit_markdown(audit_report), encoding="utf-8"
        )
        metrics["generation_audit"] = {"status": audit_report["status"]}
        stage("generation_audit", "ok", audit_status=audit_report["status"])

    except Exception as exc:
        failure = str(exc)
        logger.error("Local build failed: %s", exc)
        stage("build", "failed", error=failure)

    # 17. Publication (only on success)
    published = None
    if failure is None and config.candidate:
        # Candidate: materialize with checksums but do NOT touch active.json.
        try:
            published = materialize_generation(
                staging,
                config.data_root,
                run_id,
                metadata={
                    "refreshed_at": _utc_now(),
                    "data_as_of": data_as_of,
                    "notes": [
                        "Candidate generation (TASK 124); active.json untouched.",
                        f"universe_scope={config.universe_scope}",
                        f"feature_version={config.feature_version}",
                    ],
                },
            )
            stage("candidate_materialize", "ok",
                  generation=str(published.path), data_as_of=data_as_of)
            status = "CANDIDATE"
            exit_code = EXIT_OK
        except Exception as exc:
            failure = f"Candidate materialization failed: {exc}"
            stage("candidate_materialize", "failed", error=failure)
            status = "FAILED"
            exit_code = EXIT_GATE_BLOCKED
    elif failure is None and config.publish:
        try:
            published = publish_generation(
                staging,
                config.data_root,
                run_id,
                metadata={
                    "refreshed_at": _utc_now(),
                    "data_as_of": data_as_of,
                    "notes": [
                        "Published after all gates passed (TASK 123 local build).",
                        f"universe_scope={config.universe_scope}",
                        f"feature_version={config.feature_version}",
                    ],
                },
            )
            stage("publication", "ok",
                  generation=str(published.path), data_as_of=data_as_of)
            status = "SUCCESS"
            exit_code = EXIT_OK
        except Exception as exc:
            failure = f"Publication failed: {exc}"
            stage("publication", "failed", error=failure)
            status = "FAILED"
            exit_code = EXIT_GATE_BLOCKED
    elif failure is not None:
        status = "FAILED"
        exit_code = EXIT_GATE_BLOCKED
    else:
        status = "BUILT_NOT_PUBLISHED"
        exit_code = EXIT_OK

    report = {
        "schema_version": 1,
        "task": "TASK 124" if config.candidate else "TASK 123",
        "run_id": run_id,
        "generated_at": _utc_now(),
        "status": status,
        "published": published is not None and not config.candidate,
        "candidate": config.candidate,
        "data_as_of": data_as_of,
        "universe_scope": config.universe_scope,
        "tickers_requested": len(tickers),
        "stages": stages,
        "metrics": _json_safe(metrics),
        "previous_generation": {
            "run_id": (previous or {}).get("run_id"),
            "data_as_of": (previous or {}).get("data_as_of"),
        } if previous else None,
        "generation": {
            "run_id": run_id,
            "generation": published.manifest.get("generation") if published else None,
            "manifest": f"{published.manifest.get('generation')}/{GENERATION_MANIFEST}"
            if published else None,
            "data_as_of": published.manifest.get("data_as_of") if published else None,
        } if published else None,
        "staging_dir": str(staging),
        "failure_reason": failure,
        "supabase_writes": False,
        "paid_credentials_used": False,
        "notes": [
            "Local-only acquisition; no Supabase writes.",
            "Staging is preserved on failure; active.json is untouched.",
        ],
    }
    report_path = config.reports_dir / f"local_build_{run_id}.json"
    write_json_atomic(report_path, report)
    write_json_atomic(config.reports_dir / "local_build_latest.json", report)
    report["report_path"] = str(report_path)
    return BuildOutcome(exit_code, status, report, staging)


def _carry_forward_sentiment(
    data_root: Path,
    prices: pd.DataFrame,
    current_path: Path,
) -> Optional[Dict[str, Any]]:
    """Merge still-valid prior sentiment rows into the new aggregation.

    Only rows whose ``(ticker, trading_date)`` still exist as a price session in
    the new generation are carried forward. Values are copied verbatim from the
    previously published artifact — they are real observations, not estimates.
    """
    if prices is None or prices.empty or not current_path.is_file():
        return None
    # Locate the previous active generation's sentiment artifact.
    previous = read_active_manifest(data_root)
    if not previous:
        return None
    generation = previous.get("generation")
    if not generation:
        return None
    prior_path = data_root / generation / "daily_sentiment.parquet"
    if not prior_path.is_file():
        return None

    prior = pd.read_parquet(prior_path)
    if prior.empty:
        return None

    current = pd.read_parquet(current_path)
    price_keys = {
        (str(row["ticker"]).upper(), pd.Timestamp(row["trading_date"]).date())
        for _, row in prices.iterrows()
    }
    prior = prior.copy()
    prior["ticker"] = prior["ticker"].astype(str).str.upper()
    prior["trading_date"] = pd.to_datetime(prior["trading_date"])
    valid = prior[
        [
            (row["ticker"], pd.Timestamp(row["trading_date"]).date()) in price_keys
            for _, row in prior.iterrows()
        ]
    ]
    if valid.empty:
        return None

    existing_keys = set()
    if not current.empty:
        current = current.copy()
        current["ticker"] = current["ticker"].astype(str).str.upper()
        current["trading_date"] = pd.to_datetime(current["trading_date"])
        existing_keys = {
            (str(row["ticker"]).upper(), pd.Timestamp(row["trading_date"]).date())
            for _, row in current.iterrows()
        }

    carried = valid[
        [
            (row["ticker"], pd.Timestamp(row["trading_date"]).date()) not in existing_keys
            for _, row in valid.iterrows()
        ]
    ]
    if carried.empty:
        return None

    merged = pd.concat([current, carried], ignore_index=True) if not current.empty else carried
    merged = merged.sort_values(["ticker", "trading_date"]).reset_index(drop=True)
    merged.to_parquet(current_path, index=False)
    return {
        "frame": merged,
        "rows": int(len(carried)),
        "source": f"previous_generation:{previous.get('run_id')}",
    }


def _tracked_tickers() -> List[str]:
    """Default acquisition universe: the verified official equity universe.

    Falls back to the documented IDX30 list only if the official snapshot is
    unavailable.
    """
    try:
        from ml.acquisition.universe_expansion import (
            TIER_ACTIVE_LISTED,
            build_expansion_plan,
        )

        plan = build_expansion_plan(TIER_ACTIVE_LISTED)
        if plan.universe:
            return list(plan.universe)
    except Exception as exc:  # pragma: no cover - optional snapshot
        logger.warning("Official universe unavailable (%s); using IDX30.", exc)
    from app.core.aliases import WATCH_TICKERS

    return list(WATCH_TICKERS)


def _json_safe(value: Any) -> Any:
    if value is None or value is pd.NaT:
        return None
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, float) and (value != value):
        return None
    if hasattr(value, "item"):
        return _json_safe(value.item())
    return value


def _render_quality(report) -> str:
    """Minimal quality summary without importing the heavy Markdown renderer."""
    lines = [
        "# Price Quality Gate",
        "",
        f"**Rows:** {report.total_rows} · **Tickers:** {report.total_tickers}",
        f"**ERROR:** {report.error_count} · **WARNING:** {report.warning_count}",
        "",
    ]
    if report.has_errors:
        lines.append("**FAILED** — resolve ERROR findings before publication.")
    else:
        lines.append("**PASSED** — no blocking errors.")
    return "\n".join(lines) + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Local-only EOD acquisition, dataset build and publication (TASK 123)."
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--start", default="2024-10-07")
    parser.add_argument("--end", default=None)
    parser.add_argument("--universe-scope", default="ACTIVE_LISTED")
    parser.add_argument("--freshness-days", type=int, default=7)
    parser.add_argument("--rate-limit", type=float, default=1.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--no-publish", action="store_true")
    parser.add_argument(
        "--candidate", action="store_true",
        help="Materialize into generations/ with checksums but leave active.json "
             "untouched (candidate generation).",
    )
    parser.add_argument("--no-news", action="store_true")
    parser.add_argument("--no-macro", action="store_true")
    parser.add_argument(
        "--accept-corrections", action="store_true",
        help="Write provider corrections instead of preserving original bars.",
    )
    args = parser.parse_args(argv)

    from app.core.logging import setup_logging

    setup_logging()
    outcome = run_local_build(BuildConfig(
        data_root=args.data_root,
        reports_dir=args.reports_dir,
        run_id=args.run_id,
        start=date.fromisoformat(args.start),
        end=date.fromisoformat(args.end) if args.end else None,
        universe_scope=args.universe_scope,
        freshness_days=args.freshness_days,
        rate_limit_seconds=args.rate_limit,
        retries=args.retries,
        publish=not (args.no_publish or args.candidate),
        candidate=args.candidate,
        acquire_news=not args.no_news,
        ingest_macro=not args.no_macro,
        accept_corrections=args.accept_corrections,
    ))
    print(json.dumps({
        "status": outcome.status,
        "run_id": outcome.report["run_id"],
        "data_as_of": outcome.report["data_as_of"],
        "published": outcome.report["published"],
        "failure_reason": outcome.report["failure_reason"],
        "stages": [(s["name"], s["status"]) for s in outcome.report["stages"]],
        "report": outcome.report.get("report_path"),
    }, indent=2))
    return outcome.exit_code


if __name__ == "__main__":
    import sys

    sys.exit(main())
