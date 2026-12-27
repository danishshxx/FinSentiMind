"""Local generation build + publication gate tests (TASK 123 §9).

Providers are replaced with deterministic fakes; nothing touches the network or
Supabase. Publication is exercised against a real temp data root so the actual
atomic ``active.json`` mechanics are covered.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from ml.acquisition.generation import BuildConfig, run_local_build
from ml.preprocessing.dataset_store import (
    read_active_manifest,
    resolve_active_dataset,
    rollback_to_generation,
)

OPEN_DAYS = ["2026-06-02", "2026-06-03", "2026-06-04", "2026-06-05", "2026-06-08"]


def _fake_eod_frame():
    price = list(range(100, 100 + len(OPEN_DAYS)))
    return pd.DataFrame({
        "trading_date": pd.to_datetime(OPEN_DAYS),
        "open": [float(p) for p in price],
        "high": [float(p + 1) for p in price],
        "low": [float(p - 1) for p in price],
        "close": [float(p) + 0.5 for p in price],
        "adj_close": [float(p) for p in price],
        "volume": [1000 + index for index in range(len(OPEN_DAYS))],
        "dividends": [0.0] * len(OPEN_DAYS),
        "stock_splits": [0.0] * len(OPEN_DAYS),
    })


@pytest.fixture()
def patched(monkeypatch):
    def fake_fetcher(symbol, start, end, timeout):
        return _fake_eod_frame()

    monkeypatch.setattr(
        "ml.acquisition.eod._default_fetcher",
        lambda symbol, start, end, timeout: _fake_eod_frame(),
    )
    # No network for news/macro in the build.
    monkeypatch.setattr(
        "ml.acquisition.generation.fetch_feed_articles",
        lambda *a, **k: ([], []),
    )
    monkeypatch.setattr(
        "ml.acquisition.generation.ingest_world_bank",
        lambda *a, **k: type("M", (), {
            "observations": pd.DataFrame(),
            "report": {"errors": [], "observations": 0},
        })(),
    )
    return monkeypatch


def _config(tmp_path: Path, **overrides) -> BuildConfig:
    defaults = dict(
        data_root=tmp_path / "data",
        reports_dir=tmp_path / "reports",
        tickers=["AAAA", "BBBB"],
        start=date(2026, 6, 1),
        end=date(2026, 6, 8),
        rate_limit_seconds=0,
        retries=1,
        universe_scope="TEST",
        ingest_macro=False,
    )
    defaults.update(overrides)
    return BuildConfig(**defaults)


def test_local_build_publishes_when_gates_pass(patched, tmp_path):
    outcome = run_local_build(_config(tmp_path))
    assert outcome.status == "SUCCESS", outcome.report.get("failure_reason")
    assert outcome.exit_code == 0
    assert outcome.report["published"] is True
    assert outcome.report["supabase_writes"] is False

    manifest = read_active_manifest(tmp_path / "data")
    assert manifest is not None
    assert manifest["run_id"] == outcome.report["run_id"]

    active = resolve_active_dataset(tmp_path / "data", verify_hashes=True)
    for name in (
        "base_dataset.parquet",
        "prices_clean.parquet",
        "daily_sentiment.parquet",
        "trading_calendar.parquet",
    ):
        assert (active.active_dir / name).is_file()
    assert (active.active_dir / "provenance.json").is_file()


def test_local_build_records_no_supabase_and_no_paid_credentials(patched, tmp_path):
    outcome = run_local_build(_config(tmp_path))
    assert outcome.report["supabase_writes"] is False
    assert outcome.report["paid_credentials_used"] is False


def test_local_build_preserves_staging_on_validation_failure(patched, tmp_path):
    # Force an empty/low-quality price by making the fetcher throw for all tickers.
    patched.setattr(
        "ml.acquisition.eod._default_fetcher",
        lambda symbol, start, end, timeout: (_ for _ in ()).throw(RuntimeError("down")),
    )
    outcome = run_local_build(_config(tmp_path))
    assert outcome.status == "FAILED"
    assert outcome.exit_code != 0
    assert outcome.report["published"] is False
    # Active pointer untouched (none existed).
    assert read_active_manifest(tmp_path / "data") is None
    # Staging preserved.
    assert outcome.staging_dir.exists()
    # A detailed report was written.
    assert Path(outcome.report["report_path"]).is_file()


def test_local_build_failure_keeps_previous_active(patched, tmp_path):
    first = run_local_build(_config(tmp_path, run_id="gen-one"))
    assert first.status == "SUCCESS"
    before = read_active_manifest(tmp_path / "data")
    assert before["run_id"] == "gen-one"

    # Now break the provider and attempt a second build.
    patched.setattr(
        "ml.acquisition.eod._default_fetcher",
        lambda symbol, start, end, timeout: (_ for _ in ()).throw(RuntimeError("down")),
    )
    second = run_local_build(_config(tmp_path, run_id="gen-two"))
    assert second.status == "FAILED"
    after = read_active_manifest(tmp_path / "data")
    # Previous active generation is still in use.
    assert after["run_id"] == "gen-one"


def test_local_build_no_publish_builds_only(patched, tmp_path):
    outcome = run_local_build(_config(tmp_path, publish=False))
    assert outcome.status == "BUILT_NOT_PUBLISHED"
    assert outcome.report["published"] is False
    assert read_active_manifest(tmp_path / "data") is None


def test_candidate_generation_materializes_without_activating(patched, tmp_path):
    """Candidate mode writes a checksummed generation but never touches active.json."""
    first = run_local_build(_config(tmp_path, run_id="active-gen"))
    assert first.status == "SUCCESS"
    active_before = read_active_manifest(tmp_path / "data")
    assert active_before["run_id"] == "active-gen"

    outcome = run_local_build(
        _config(tmp_path, run_id="candidate-gen", publish=False, candidate=True)
    )
    assert outcome.status == "CANDIDATE", outcome.report.get("failure_reason")
    # A generation dir with a manifest exists...
    gen_dir = tmp_path / "data" / "generations" / "candidate-gen"
    assert gen_dir.is_dir()
    assert (gen_dir / "generation.json").is_file()
    # ...but active.json still points at the previous generation.
    active_after = read_active_manifest(tmp_path / "data")
    assert active_after["run_id"] == "active-gen"
    # The candidate verifies with checksums.
    from ml.preprocessing.dataset_store import verify_generation
    verification = verify_generation(tmp_path / "data", "candidate-gen")
    assert verification["valid"] is True


def test_rollback_after_publication(patched, tmp_path):
    first = run_local_build(_config(tmp_path, run_id="gen-one"))
    assert first.status == "SUCCESS"
    second = run_local_build(_config(tmp_path, run_id="gen-two"))
    assert second.status == "SUCCESS"
    assert read_active_manifest(tmp_path / "data")["run_id"] == "gen-two"

    result = rollback_to_generation(tmp_path / "data", "gen-one")
    assert result.manifest["run_id"] == "gen-one"
    rolled = read_active_manifest(tmp_path / "data")
    assert rolled["run_id"] == "gen-one"
    assert "rolled_back_at" in rolled


def test_local_build_report_is_json_serialisable(patched, tmp_path):
    outcome = run_local_build(_config(tmp_path))
    json.dumps(outcome.report)
    stage_names = [stage["name"] for stage in outcome.report["stages"]]
    assert "eod_acquisition" in stage_names
    assert "validation" in stage_names
    assert "generation_audit" in stage_names


def test_carry_forward_preserves_valid_prior_sentiment(patched, tmp_path):
    """A still-valid prior sentiment row survives a rebuild that has no new news."""
    from ml.acquisition.generation import _carry_forward_sentiment

    data_root = tmp_path / "data"
    first = run_local_build(_config(tmp_path, run_id="gen-one"))
    assert first.status == "SUCCESS"

    # Write a real prior observation into the active generation's artifact.
    gen_dir = data_root / "generations" / "gen-one"
    prior = pd.read_parquet(gen_dir / "daily_sentiment.parquet")
    prices = pd.read_parquet(gen_dir / "prices_clean.parquet")
    session = prices.iloc[0]
    row = {
        "ticker": session["ticker"],
        "trading_date": session["trading_date"],
        "news_count": 3,
        "sentiment_mean": 0.4,
        "sentiment_std": 0.2,
        "positive_ratio": 0.66,
        "negative_ratio": 0.0,
        "availability_live_ratio": 1.0,
    }
    combined = pd.concat([prior, pd.DataFrame([row])], ignore_index=True)
    combined.to_parquet(gen_dir / "daily_sentiment.parquet", index=False)

    # The new aggregation is a separate, still-empty artifact.
    current_path = tmp_path / "new_sentiment.parquet"
    pd.DataFrame(columns=[
        "ticker", "trading_date", "news_count", "sentiment_mean",
        "sentiment_std", "positive_ratio", "negative_ratio",
        "availability_live_ratio",
    ]).to_parquet(current_path, index=False)

    result = _carry_forward_sentiment(data_root, prices, current_path)
    assert result is not None
    assert result["rows"] >= 1
    assert "previous_generation" in result["source"]
    assert int(result["frame"]["news_count"].max()) == 3
