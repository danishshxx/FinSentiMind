"""Grounded DeepSeek research-memo agent with $0 deterministic fallback.

Secrets are read only from ``os.environ``:

* ``DEEPSEEK_API_KEY`` (required to call the live API; never logged/printed).
* ``DEEPSEEK_BASE_URL`` (optional, default ``https://api.deepseek.com``).
* ``DEEPSEEK_MODEL`` (optional, default ``deepseek-chat``).

Without a key, with ``--dry-run``, or on any HTTP/schema/grounding failure,
the agent returns a deterministic memo built only from the supplied request
payload with ``provider = "deterministic_fallback"`` and
``fallback_used = True``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

from app.schemas.agent_memo import (
    AgentMemoRequest,
    AgentMemoResponse,
    CORE_FUNDAMENTAL_FIELDS,
    INSUFFICIENT_EVIDENCE,
    FundamentalsAnnual,
    MemoConstraints,
    ModelOutput,
    SentimentDualNlp,
    ShapSummary,
    has_fundamentals_available,
    has_sentiment_signals,
    payload_path_exists,
    requires_insufficient_evidence,
    requires_low_liquidity_caveat,
    requires_mdhugol_caveat,
    validate_memo_against_request,
)


logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "ml" / "data"
MAX_AS_OF_DATE = date(2026, 12, 4)

API_KEY_ENV = "DEEPSEEK_API_KEY"
BASE_URL_ENV = "DEEPSEEK_BASE_URL"
MODEL_ENV = "DEEPSEEK_MODEL"
DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"

SHOWCASE_TICKERS: Tuple[str, ...] = ("TLKM", "TAXI", "BAPI")
_LIQUID_MIN_CLOSE_IDR = 100.0
_LIQUID_MIN_MEDIAN_TRADED_VALUE_IDR = 500_000_000.0
# Audited B_LightGBM values from ml/data/models/lgbm_v1/ablation_metrics.json.
_AUDITED_LIQUID_SLICE_METRICS = {
    "liquid_cagr": 0.0006026091181581261,
    "all_active_cagr": 1.6421538702733902,
    "liquid_sharpe": 0.21932035663647467,
    "all_active_sharpe": 2.2596901204312547,
}

SYSTEM_PROMPT = """\
Kamu adalah FinSentiMind Grounded Research Memo Agent. Balas HANYA JSON valid
yang mengikuti kontrak AgentMemoResponse dengan field persis:
ticker, as_of_date, stance, thesis_bullets (maks 3), key_risks, cited_keys,
disclaimer, provider, fallback_used.

ATURAN WAJIB:
1. Gunakan HANYA angka, tanggal, dan fakta yang ada di INPUT JSON. Dilarang
   mengarang metrik, ticker, tanggal, probabilitas, atau angka lain.
2. Setiap item cited_keys wajib berupa dotted JSON path yang benar-benar ADA
   di INPUT (contoh: "fundamentals_annual.roe",
   "model_output.rank_ic_context", "sentiment_dual_nlp.s_hf_damped").
   cited_keys wajib non-kosong; jangan mengutip key yang tidak ada.
3. DILARANG membuat target harga nominal atau prediksi harga: jangan menulis
   "Rp 123", "price target", "target price", "target harga", atau "TP".
4. key_risks WAJIB memuat:
   - survivorship bias: universe 917 ticker aktif tidak memuat 64 saham
     delisted (master-only);
   - bila universe_slice == "liquid_subuniverse" atau regime_flag memuat
     LOW_LIQUIDITY/ILLIQUID/MICROCAP: tulis LOW_LIQUIDITY_CAVEAT dan
     liquid_subuniverse beserta batas point-in-time-nya;
   - bila sentiment_dual_nlp memiliki sinyal: tulis mdhugol neutral
     compression (mean_p_neutral=0.9504) dan penggunaan s_hf_damped.
5. Bila model_output null, ATAU metrik inti fundamentals_annual tidak tersedia
   dan sinyal sentiment_dual_nlp juga tidak tersedia: paksa
   stance="INSUFFICIENT_EVIDENCE", thesis_bullets=[], dan cited_keys tetap
   non-kosong memakai path yang ada di INPUT (mis.
   "model_output", "fundamentals_annual.missing_fields",
   "sentiment_dual_nlp").
6. Stance selain INSUFFICIENT_EVIDENCE wajib punya 1-3 thesis_bullets yang
   sepenuhnya didukung INPUT. Pilih BUY_RESEARCH/HOLD/AVOID secara konservatif;
   hasil ini riset read-only, bukan nasihat investasi, tanpa live order.
7. provider="deepseek", fallback_used=false. Jangan pernah menulis API key.
"""


def _strip_json_fence(text: str) -> str:
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _fmt(value: Any, spec: str = ".4f") -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(number) or math.isinf(number):
        return "unavailable"
    return format(number, spec)


def _deterministic_stance(request: AgentMemoRequest) -> str:
    if requires_insufficient_evidence(request):
        return INSUFFICIENT_EVIDENCE
    model = request.model_output
    assert model is not None
    fundamentals = request.fundamentals_annual
    roe = fundamentals.roe if fundamentals is not None else None
    sentiment = request.sentiment_dual_nlp
    s_hf_damped = sentiment.s_hf_damped if sentiment is not None else None

    positive_model = (
        model.prob_outperform_5d is not None
        and model.expected_excess_return_5d is not None
        and model.prob_outperform_5d > 0.5
        and model.expected_excess_return_5d > 0.0
    )
    negative_signal = (
        (model.expected_excess_return_5d is not None
         and model.expected_excess_return_5d < 0.0)
        or (model.prob_outperform_5d is not None
            and model.prob_outperform_5d < 0.4)
        or (roe is not None and roe < 0.0)
        or (s_hf_damped is not None and s_hf_damped < -0.5)
    )
    if (
        positive_model
        and (roe is None or roe > 0.0)
        and not (s_hf_damped is not None and s_hf_damped < -0.5)
    ):
        return "BUY_RESEARCH"
    if negative_signal:
        return "AVOID"
    return "HOLD"


def _build_thesis_bullets(
    request: AgentMemoRequest,
) -> Tuple[List[str], List[str]]:
    payload = request.model_dump(mode="json")
    bullets: List[str] = []
    cited: List[str] = []

    def add_bullet(text: str, keys: List[str]) -> None:
        valid_keys = [
            key
            for key in keys
            if key and payload_path_exists(payload, key)
        ]
        if valid_keys and len(bullets) < 3:
            bullets.append(text)
            cited.extend(valid_keys)

    fundamentals = request.fundamentals_annual
    if fundamentals is not None and has_fundamentals_available(request):
        parts: List[str] = []
        keys: List[str] = []
        if fundamentals.period_end is not None:
            parts.append(f"period_end={fundamentals.period_end.isoformat()}")
            keys.append("fundamentals_annual.period_end")
        if fundamentals.effective_date is not None:
            parts.append(
                f"effective_date={fundamentals.effective_date.isoformat()}"
            )
            keys.append("fundamentals_annual.effective_date")
        for field, spec in (
            ("fcff", ".4e"),
            ("roe", ".4f"),
            ("debt_to_equity", ".4f"),
            ("interest_coverage", ".4f"),
        ):
            value = getattr(fundamentals, field)
            if value is not None:
                parts.append(f"{field}={_fmt(value, spec)}")
                keys.append(f"fundamentals_annual.{field}")
        if fundamentals.missing_fields:
            parts.append(
                "missing_fields=" + ",".join(fundamentals.missing_fields)
            )
            keys.append("fundamentals_annual.missing_fields")
        add_bullet(
            f"Fundamental tahunan {request.ticker}: " + "; ".join(parts) + ".",
            keys,
        )

    model = request.model_output
    if model is not None:
        parts = [f"model_name={model.model_name}"]
        keys = ["model_output.model_name"]
        if model.rank_ic_context is not None:
            rank = (
                _fmt(model.rank_ic_context, ".4f")
                if isinstance(model.rank_ic_context, (int, float))
                else str(model.rank_ic_context)
            )
            parts.append(f"rank_ic_context={rank}")
            keys.append("model_output.rank_ic_context")
        if model.prob_outperform_5d is not None:
            parts.append(
                f"prob_outperform_5d={_fmt(model.prob_outperform_5d, '.4f')}"
            )
            keys.append("model_output.prob_outperform_5d")
        if model.expected_excess_return_5d is not None:
            parts.append(
                "expected_excess_return_5d="
                f"{_fmt(model.expected_excess_return_5d, '.4f')}"
            )
            keys.append("model_output.expected_excess_return_5d")
        if (
            model.prob_outperform_5d is None
            and model.expected_excess_return_5d is None
        ):
            parts.append(
                "prob_outperform_5d/expected_excess_return_5d tidak tersedia "
                "di artefak agregat"
            )
            keys.extend(
                [
                    "model_output.prob_outperform_5d",
                    "model_output.expected_excess_return_5d",
                ]
            )
        if model.regime_flag is not None:
            parts.append(f"regime_flag={model.regime_flag}")
            keys.append("model_output.regime_flag")
        shap = request.shap_summary
        if shap is not None:
            if shap.family_shares:
                parts.append(
                    "SHAP_families="
                    + ",".join(
                        f"{name}:{_fmt(share, '.4f')}"
                        for name, share in shap.family_shares.items()
                    )
                )
                keys.extend(
                    f"shap_summary.family_shares.{name}"
                    for name in shap.family_shares
                )
            if shap.top_features:
                parts.append(
                    "top_features=" + ",".join(shap.top_features)
                )
                keys.append("shap_summary.top_features")
        add_bullet(
            f"Konteks model {request.ticker}: " + "; ".join(parts) + ".",
            keys,
        )

    sentiment = request.sentiment_dual_nlp
    if sentiment is not None:
        if has_sentiment_signals(request):
            parts = []
            keys = []
            for field, spec in (
                ("s_lexicon", ".4f"),
                ("s_hf", ".6f"),
                ("s_hf_damped", ".6f"),
                ("nlp_divergence", ".6f"),
                ("nlp_divergence_damped", ".6f"),
            ):
                value = getattr(sentiment, field)
                if value is not None:
                    parts.append(f"{field}={_fmt(value, spec)}")
                    keys.append(f"sentiment_dual_nlp.{field}")
            parts.append(
                "pending_future_session_count="
                f"{sentiment.pending_future_session_count}"
            )
            keys.append("sentiment_dual_nlp.pending_future_session_count")
            if sentiment.mean_p_neutral_warning is not None:
                parts.append(
                    "mean_p_neutral_warning="
                    f"{_fmt(sentiment.mean_p_neutral_warning, '.4f')}"
                )
                keys.append("sentiment_dual_nlp.mean_p_neutral_warning")
            add_bullet(
                f"Dual-NLP {request.ticker}: " + "; ".join(parts) + ".",
                keys,
            )
        elif sentiment.pending_future_session_count > 0:
            pending_count = sentiment.pending_future_session_count
            add_bullet(
                f"Dual-NLP {request.ticker}: 0 active sentiment rows "
                "(non-pending, session_date <= "
                f"{request.as_of_date.isoformat()}); {pending_count} "
                "post-cutoff article(s) held in "
                f"pending_future_session_count={pending_count}; "
                "skor sentimen aktif tidak tersedia.",
                ["sentiment_dual_nlp.pending_future_session_count"],
            )

    return bullets[:3], list(dict.fromkeys(cited))


def _insufficient_reasons(request: AgentMemoRequest) -> List[str]:
    reasons: List[str] = []
    if request.model_output is None:
        reasons.append("model_output absen")
    if not has_fundamentals_available(request):
        fundamentals = request.fundamentals_annual
        missing = (
            ",".join(fundamentals.missing_fields)
            if fundamentals is not None and fundamentals.missing_fields
            else ",".join(CORE_FUNDAMENTAL_FIELDS)
        )
        reasons.append(
            "metrik inti fundamentals_annual tidak tersedia "
            f"(missing_fields={missing})"
        )
    if not has_sentiment_signals(request):
        reasons.append("sinyal sentiment_dual_nlp tidak tersedia")
    return reasons


def _build_key_risks(request: AgentMemoRequest, forced: bool) -> List[str]:
    risks: List[str] = []
    if forced:
        reasons = _insufficient_reasons(request)
        risks.append(
            "INSUFFICIENT_EVIDENCE: " + "; ".join(reasons) + "; tidak ada "
            "tesis yang dibuat."
        )

    if requires_low_liquidity_caveat(request):
        metrics = _AUDITED_LIQUID_SLICE_METRICS
        risks.append(
            "LOW_LIQUIDITY_CAVEAT: konteks liquid_subuniverse atau regime "
            "LOW_LIQUIDITY_MICROCAP memakai filter point-in-time close_t >= "
            "100 IDR dan median traded value 20 sesi >= 500,000,000 IDR; "
            "metrik audited Model B LightGBM: liquid_subuniverse CAGR "
            f"{_fmt(metrics['liquid_cagr'], '.4f')} vs all_active "
            f"{_fmt(metrics['all_active_cagr'], '.4f')}, Sharpe "
            f"{_fmt(metrics['liquid_sharpe'], '.4f')} vs "
            f"{_fmt(metrics['all_active_sharpe'], '.4f')}; hasil all_active "
            "tidak boleh digeneralisasi ke microcap/illikuid."
        )

    if requires_mdhugol_caveat(request):
        sentiment = request.sentiment_dual_nlp
        warning = (
            sentiment.mean_p_neutral_warning
            if sentiment is not None
            and sentiment.mean_p_neutral_warning is not None
            else 0.950413
        )
        risks.append(
            "mdhugol neutral compression: mean_p_neutral="
            f"{_fmt(warning, '.4f')}; mayoritas headline dinilai netral "
            "sehingga skor s_hf mentah dekat nol dan wajib dibaca bersama "
            "s_hf_damped."
        )

    risks.append(
        "Survivorship bias: universe 917 ticker aktif tidak memuat 64 saham "
        "delisted (master-only); hasil tidak mewakili universe penuh."
    )

    constraints = request.constraints
    fees = constraints.idx_fees_bps
    risks.append(
        "Batasan eksekusi: riset read-only tanpa live order; asumsi biaya IDX "
        f"buy {fees.buy} bps / sell {fees.sell} bps dan lot {constraints.lot_size}, "
        "tanpa jaminan return."
    )
    return risks


def _insufficient_cited_keys(request: AgentMemoRequest) -> List[str]:
    payload = request.model_dump(mode="json")
    candidates: List[str] = []
    if request.model_output is None:
        candidates.append("model_output")
    fundamentals = request.fundamentals_annual
    if fundamentals is None:
        candidates.append("fundamentals_annual")
    elif not has_fundamentals_available(request):
        if fundamentals.missing_fields:
            candidates.append("fundamentals_annual.missing_fields")
        else:
            candidates.append("fundamentals_annual")
    if request.sentiment_dual_nlp is None:
        candidates.append("sentiment_dual_nlp")
    elif not has_sentiment_signals(request):
        candidates.append("sentiment_dual_nlp")
    if not candidates:
        candidates = ["ticker"]
    valid = [
        key for key in candidates if payload_path_exists(payload, key)
    ]
    return list(dict.fromkeys(valid)) or ["ticker"]


def build_deterministic_memo(request: AgentMemoRequest) -> AgentMemoResponse:
    """Build a deterministic, grounded memo from request evidence only."""
    forced = requires_insufficient_evidence(request)
    constraints = request.constraints
    if forced:
        bullets: List[str] = []
        cited = _insufficient_cited_keys(request)
    else:
        bullets, cited = _build_thesis_bullets(request)
        cited = list(
            dict.fromkeys(
                [
                    *cited,
                    "constraints.idx_fees_bps.buy",
                    "constraints.idx_fees_bps.sell",
                    "constraints.lot_size",
                ]
            )
        )
        if not bullets:
            # Model output exists but may contain no formatted fields; still
            # ground a conservative HOLD on the model object itself.
            bullets = [
                f"Konteks model {request.ticker}: model_output tersedia "
                f"({request.model_output.model_name if request.model_output else 'unavailable'})."
            ]
            cited.append("model_output.model_name")

    memo = AgentMemoResponse(
        ticker=request.ticker,
        as_of_date=request.as_of_date,
        stance=_deterministic_stance(request),
        thesis_bullets=bullets,
        key_risks=_build_key_risks(request, forced),
        cited_keys=cited,
        provider="deterministic_fallback",
        fallback_used=True,
    )
    return validate_memo_against_request(request, memo)


def _deepseek_endpoint() -> Tuple[str, str]:
    base_url = (
        os.environ.get(BASE_URL_ENV) or DEFAULT_BASE_URL
    ).strip().rstrip("/")
    if base_url.endswith("/chat/completions"):
        endpoint = base_url
    else:
        endpoint = f"{base_url}/chat/completions"
    model = (os.environ.get(MODEL_ENV) or DEFAULT_MODEL).strip()
    return endpoint, model


def _call_deepseek(
    request: AgentMemoRequest,
    api_key: str,
    *,
    http_client: Optional[Any] = None,
    timeout: float = 30.0,
) -> Dict[str, Any]:
    endpoint, model = _deepseek_endpoint()
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": json.dumps(
                    request.model_dump(mode="json"),
                    ensure_ascii=False,
                ),
            },
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0.0,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if http_client is None:
        with httpx.Client(timeout=timeout) as client:
            response = client.post(endpoint, headers=headers, json=payload)
    else:
        response = http_client.post(endpoint, headers=headers, json=payload)
    response.raise_for_status()
    body = response.json()
    content = body["choices"][0]["message"]["content"]
    if not isinstance(content, str):
        raise ValueError("DeepSeek response content is not text")
    parsed = json.loads(_strip_json_fence(content))
    if not isinstance(parsed, dict):
        raise ValueError("DeepSeek response is not a JSON object")
    return parsed


def _validate_llm_payload(
    raw: Dict[str, Any], request: AgentMemoRequest
) -> AgentMemoResponse:
    candidate = dict(raw)
    candidate.setdefault("ticker", request.ticker)
    candidate.setdefault("as_of_date", request.as_of_date.isoformat())
    candidate["provider"] = "deepseek"
    candidate["fallback_used"] = False
    if candidate.get("disclaimer") is None:
        candidate.pop("disclaimer", None)
    memo = AgentMemoResponse.model_validate(candidate)
    return validate_memo_against_request(request, memo)


def generate_memo(
    request: AgentMemoRequest,
    *,
    http_client: Optional[Any] = None,
    force_dry_run: bool = False,
    timeout: float = 30.0,
) -> AgentMemoResponse:
    """Generate a grounded memo with deterministic fallback on any failure."""
    api_key = os.environ.get(API_KEY_ENV)
    if force_dry_run or not api_key or not api_key.strip():
        if not force_dry_run:
            logger.info(
                "DeepSeek API key absent; using deterministic fallback."
            )
        return build_deterministic_memo(request)

    try:
        raw = _call_deepseek(
            request,
            api_key.strip(),
            http_client=http_client,
            timeout=timeout,
        )
        return _validate_llm_payload(raw, request)
    except Exception as exc:  # noqa: BLE001 - provider faults always fallback
        logger.warning(
            "DeepSeek memo failed (%s); using deterministic fallback.",
            type(exc).__name__,
        )
        return build_deterministic_memo(request)


# ---------------------------------------------------------------------------
# Showcase request builders from local frozen artifacts (read-only)
# ---------------------------------------------------------------------------

def _load_json(path: Path) -> Dict[str, Any]:
    try:
        if not path.is_file():
            return {}
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except (OSError, ValueError):
        return {}


def _resolve_base_dataset_path(data_root: Path) -> Path:
    active = _load_json(data_root / "active.json")
    generation = active.get("generation")
    if isinstance(generation, str) and generation.strip():
        candidate = data_root / generation / "base_dataset.parquet"
        if candidate.is_file():
            return candidate
    fallback = (
        data_root
        / "generations"
        / "task125_universe_20261204"
        / "base_dataset.parquet"
    )
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(
        f"Base dataset tidak ditemukan di bawah {data_root}"
    )


def _opt_float(pd: Any, value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def build_request_from_artifacts(
    ticker: str,
    data_root: Optional[Path | str] = None,
    as_of_date: Optional[date | str] = None,
) -> AgentMemoRequest:
    """Build an ``AgentMemoRequest`` for one ticker from local artifacts."""
    import pandas as pd

    symbol = ticker.strip().upper()
    root = Path(data_root) if data_root is not None else DEFAULT_DATA_ROOT
    base_path = _resolve_base_dataset_path(root)
    base = pd.read_parquet(
        base_path, columns=["ticker", "trading_date", "close", "volume"]
    )
    base["trading_date"] = pd.to_datetime(base["trading_date"]).dt.date
    base = base[base["trading_date"] <= MAX_AS_OF_DATE]
    if base.empty:
        raise ValueError("Base dataset tidak memuat sesi <= 2026-12-04")

    if as_of_date is None:
        as_of = max(base["trading_date"])
    elif isinstance(as_of_date, date):
        as_of = as_of_date
    else:
        as_of = date.fromisoformat(str(as_of_date))
    if as_of > MAX_AS_OF_DATE:
        raise ValueError("as_of_date harus <= 2026-12-04")
    if as_of > max(base["trading_date"]):
        as_of = max(base["trading_date"])

    history = base[
        (base["ticker"] == symbol) & (base["trading_date"] <= as_of)
    ].sort_values("trading_date")
    if history.empty:
        raise ValueError(f"Ticker {symbol} tidak ada di dataset lokal")

    last = history.iloc[-1]
    tail = history.tail(20)
    traded_value = tail["close"].astype(float) * tail["volume"].astype(float)
    median_20 = float(traded_value.median())
    close_t = float(last["close"])
    in_liquid = (
        close_t >= _LIQUID_MIN_CLOSE_IDR
        and median_20 >= _LIQUID_MIN_MEDIAN_TRADED_VALUE_IDR
    )
    universe_slice = "liquid_subuniverse" if in_liquid else "all_active"
    regime_flag = (
        "LIQUID_SUBUNIVERSE" if in_liquid else "LOW_LIQUIDITY_MICROCAP"
    )

    ablation = _load_json(
        root / "models" / "lgbm_v1" / "ablation_metrics.json"
    )
    rank_ic: Optional[float] = None
    for result in ablation.get("results") or []:
        if not isinstance(result, dict) or result.get("combo") != "B_LightGBM":
            continue
        slice_data = (result.get("slices") or {}).get(universe_slice) or {}
        value = (slice_data.get("pooled_classification") or {}).get(
            "rank_ic_mean"
        )
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            rank_ic = float(value)
        break
    model_output = ModelOutput(
        model_name="B_LightGBM",
        prob_outperform_5d=None,
        expected_excess_return_5d=None,
        rank_ic_context=rank_ic,
        regime_flag=regime_flag,
    )

    shap_data = ablation.get("shap_family_summary") or {}
    families = shap_data.get("families") or {}
    family_shares = {
        str(name): float(item.get("share"))
        for name, item in families.items()
        if isinstance(item, dict)
        and isinstance(item.get("share"), (int, float))
    }
    top_features = [
        str(item.get("feature"))
        for item in shap_data.get("top5_fundamental_features") or []
        if isinstance(item, dict) and item.get("feature")
    ][:5]
    shap_summary = (
        ShapSummary(
            family_shares=family_shares,
            top_features=top_features,
        )
        if family_shares or top_features
        else None
    )

    fundamentals_path = root / "fundamentals" / "fundamental_features.parquet"
    fundamentals: Optional[FundamentalsAnnual] = None
    if fundamentals_path.is_file():
        fundamentals_df = pd.read_parquet(
            fundamentals_path,
            columns=[
                "ticker",
                "period_type",
                "period_end_date",
                "effective_date",
                *CORE_FUNDAMENTAL_FIELDS,
            ],
        )
        annual = fundamentals_df[
            (fundamentals_df["ticker"] == symbol)
            & (fundamentals_df["period_type"] == "annual")
        ].copy()
        annual["period_end_date"] = pd.to_datetime(
            annual["period_end_date"], errors="coerce"
        )
        annual["effective_date"] = pd.to_datetime(
            annual["effective_date"], errors="coerce"
        )
        annual = annual[
            annual["effective_date"].notna()
            & (annual["effective_date"].dt.date <= as_of)
        ]
        if not annual.empty:
            annual = annual.sort_values(
                ["effective_date", "period_end_date"]
            )
            row = annual.iloc[-1]
            period_end_ts = row["period_end_date"]
            effective_ts = row["effective_date"]
            values = {
                field: _opt_float(pd, row.get(field))
                for field in CORE_FUNDAMENTAL_FIELDS
            }
            fundamentals = FundamentalsAnnual(
                period_end=(
                    period_end_ts.date()
                    if pd.notna(period_end_ts)
                    else None
                ),
                effective_date=effective_ts.date(),
                fcff=values["fcff"],
                roe=values["roe"],
                debt_to_equity=values["debt_to_equity"],
                interest_coverage=values["interest_coverage"],
                missing_fields=[
                    field
                    for field in CORE_FUNDAMENTAL_FIELDS
                    if values[field] is None
                ],
            )
    if fundamentals is None:
        fundamentals = FundamentalsAnnual(
            missing_fields=list(CORE_FUNDAMENTAL_FIELDS)
        )

    model_card = _load_json(root / "sentiment" / "hf_model_card.json")
    sentiment: Optional[SentimentDualNlp] = None
    sentiment_path = root / "sentiment" / "dual_nlp_scores.parquet"
    if sentiment_path.is_file():
        scores = pd.read_parquet(sentiment_path)
        rows = scores[scores["ticker"] == symbol].copy()
        if not rows.empty:
            rows["_published_at"] = pd.to_datetime(
                rows["published_at"], errors="coerce", utc=True
            )
            status = (
                rows["session_mapping_status"].astype(str).str.upper()
            )
            session_dates = pd.to_datetime(
                rows["session_date"], errors="coerce"
            )
            after_cutoff = session_dates.dt.normalize() > pd.Timestamp(
                as_of
            )
            pending_mask = (
                status.str.startswith("PENDING")
                | session_dates.isna()
                | after_cutoff.fillna(False)
            )
            pending = int(pending_mask.sum())
            active_rows = rows[~pending_mask].sort_values(
                "_published_at"
            )
            values: Dict[str, Optional[float]] = {
                field: None
                for field in (
                    "s_lexicon",
                    "s_hf",
                    "s_hf_damped",
                    "nlp_divergence",
                    "nlp_divergence_damped",
                )
            }
            if not active_rows.empty:
                row = active_rows.iloc[-1]
                values = {
                    field: _opt_float(pd, row.get(field))
                    for field in values
                }
            mean_warning = None
            if "mdhugol" in str(model_card.get("model_id", "")).lower():
                mean_warning = _opt_float(
                    pd, model_card.get("mean_p_neutral")
                )
            if pending > 0 or any(
                value is not None for value in values.values()
            ):
                sentiment = SentimentDualNlp(
                    s_lexicon=values["s_lexicon"],
                    s_hf=values["s_hf"],
                    s_hf_damped=values["s_hf_damped"],
                    nlp_divergence=values["nlp_divergence"],
                    nlp_divergence_damped=values[
                        "nlp_divergence_damped"
                    ],
                    mean_p_neutral_warning=mean_warning,
                    pending_future_session_count=pending,
                )

    return AgentMemoRequest(
        ticker=symbol,
        as_of_date=as_of,
        universe_slice=universe_slice,
        model_output=model_output,
        shap_summary=shap_summary,
        fundamentals_annual=fundamentals,
        sentiment_dual_nlp=sentiment,
        constraints=MemoConstraints(),
    )


def build_showcase_requests(
    data_root: Optional[Path | str] = None,
) -> List[AgentMemoRequest]:
    """Build the three offline showcase payloads from local artifacts."""
    return [
        build_request_from_artifacts(ticker, data_root=data_root)
        for ticker in SHOWCASE_TICKERS
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate grounded FinSentiMind research memos for the 3 showcase "
            "cases from local frozen artifacts."
        )
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Force deterministic offline fallback; never calls DeepSeek.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Root directory for local research artifacts.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    requests = build_showcase_requests(data_root=args.data_root)
    summaries: List[Dict[str, Any]] = []
    for request in requests:
        memo = generate_memo(request, force_dry_run=args.dry_run)
        summaries.append(memo.model_dump(mode="json"))
    print(json.dumps(summaries, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
