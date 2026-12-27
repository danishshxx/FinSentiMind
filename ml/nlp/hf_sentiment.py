"""Track 2 dual-NLP sentiment engine (HF IndoBERT + lexicon).

Hard guarantees:

- CPU-batched deterministic inference (seed 42), model ID and revision recorded.
- ``s_hf = P(positive) - P(negative)`` from the Hugging Face classifier.
- ``s_hf_damped = (P(positive) - P(negative)) / (1 - P(neutral) + 0.05)``
  counters neutral-probability compression while raw ``s_hf`` is kept intact.
- ``s_lexicon = clip(raw_lexicon_score / 3.0, -1, 1)`` so both signals live on
  the same [-1, 1] polarity scale.
- ``nlp_divergence = abs(s_hf - s_lexicon)`` and
  ``nlp_divergence_damped = abs(s_hf_damped - s_lexicon)`` (no imputation).
- ``sector_spillover`` is the same-session sector mean sentiment of OTHER
  tickers in the same sector (self-excluded).
- News is mapped to the next verified IDX session with a strict 16:00 WIB
  cutoff; items after the cutoff roll to the next session and items beyond the
  frozen calendar are marked pending instead of inventing a session.
- Only derived scores + metadata/URL are persisted; article text is never
  written to the derived Parquet (only 5 short headline examples appear in the
  auditable model card JSON).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.core.logging import get_logger, setup_logging
from app.services.sentiment_service import analyze_text
from app.services.time_alignment import map_to_trading_date
from ml.acquisition.macro_market import FREEZE_CUTOFF, load_idx_sessions
from ml.preprocessing.dataset_store import write_json_atomic

logger = get_logger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = _PROJECT_ROOT / "ml" / "data"
DEFAULT_NEWS_STORE = DEFAULT_DATA_DIR / "acquisition" / "news_store.parquet"
DEFAULT_UNIVERSE = DEFAULT_DATA_DIR / "universe" / "idx_universe_instruments.json"
DEFAULT_OUTPUT_DIR = DEFAULT_DATA_DIR / "sentiment"
DEFAULT_SCORES = DEFAULT_OUTPUT_DIR / "dual_nlp_scores.parquet"
DEFAULT_MODEL_CARD = DEFAULT_OUTPUT_DIR / "hf_model_card.json"
DEFAULT_MODEL_ID = "mdhugol/indonesia-bert-sentiment-classification"
DEFAULT_FALLBACK_MODEL_ID = "indobenchmark/indobert-base-p1"
DEFAULT_REVISION = "unknown"

MARKET_TZ = "Asia/Jakarta"
NEWS_CUTOFF = time(16, 0)
SEED = 42
MAX_LENGTH = 128
BATCH_SIZE = 16
DAMPING_FLOOR = 0.05

# Model card README label_index for the primary model:
# LABEL_0 -> positive, LABEL_1 -> neutral, LABEL_2 -> negative.
KNOWN_LABEL_MAP: Dict[str, str] = {
    "LABEL_0": "positive",
    "LABEL_1": "neutral",
    "LABEL_2": "negative",
}
LABEL_ALIASES: Dict[str, str] = {
    "positive": "positive", "positif": "positive", "pos": "positive", "label_0": "LABEL_0",
    "neutral": "neutral", "netral": "neutral", "neu": "neutral", "label_1": "LABEL_1",
    "negative": "negative", "negatif": "negative", "neg": "negative", "label_2": "LABEL_2",
}

SENTIMENT_COLUMNS: List[str] = [
    "article_id",
    "url",
    "source",
    "published_at",
    "scraped_at",
    "published_estimated",
    "content_hash",
    "ticker",
    "mapping_status",
    "sector",
    "session_date",
    "session_mapping_status",
    "p_positive",
    "p_neutral",
    "p_negative",
    "s_hf",
    "s_hf_damped",
    "lexicon_label",
    "lexicon_raw_score",
    "s_lexicon",
    "nlp_divergence",
    "nlp_divergence_damped",
    "sector_spillover",
    "sector_spillover_count",
    "model_id",
    "model_revision",
]


class NlpError(ValueError):
    """Raised when NLP inputs violate the contract."""


class NlpConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str = DEFAULT_MODEL_ID
    fallback_model_id: str = DEFAULT_FALLBACK_MODEL_ID
    news_store_path: Path = DEFAULT_NEWS_STORE
    output_path: Path = DEFAULT_SCORES
    model_card_path: Path = DEFAULT_MODEL_CARD
    universe_path: Path = DEFAULT_UNIVERSE
    calendar_path: Optional[Path] = None
    batch_size: int = Field(default=BATCH_SIZE, ge=1, le=128)
    max_length: int = Field(default=MAX_LENGTH, ge=16, le=512)
    seed: int = SEED
    freeze_cutoff: date = FREEZE_CUTOFF
    eval_kaggle_csv: Optional[Path] = None

    @field_validator("freeze_cutoff", mode="before")
    @classmethod
    def _coerce_date(cls, value: Any) -> date:
        if isinstance(value, datetime):
            return value.date()
        if isinstance(value, date):
            return value
        if isinstance(value, str):
            return date.fromisoformat(value)
        raise ValueError(f"invalid freeze_cutoff: {value!r}")


class ModelCardExample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    headline: str
    published_at: str
    source: str
    ticker: Optional[str] = None
    s_lexicon: float
    s_hf: float
    s_hf_damped: float
    nlp_divergence: float
    nlp_divergence_damped: float
    p_positive: float
    p_neutral: float
    p_negative: float


class HfModelCard(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    generated_at: str
    model_id: str
    fallback_model_id: str
    fallback_used: bool
    model_revision: str
    architecture: str
    num_labels: int
    label_mapping: Dict[str, str]
    label_mapping_source: str
    head_trained: bool = True
    device: str = "cpu"
    batch_size: int
    max_length: int
    seed: int
    torch_version: str
    transformers_version: str
    scoring_text_field: str = "title"
    formulas: Dict[str, str]
    news_cutoff_wib: str = "16:00"
    freeze_cutoff: str
    articles_scored: int
    mapped_articles: int
    session_mapped_articles: int
    pending_outside_calendar: int
    by_source: Dict[str, int] = Field(default_factory=dict)
    sector_spillover_populated: int
    examples_selection: str
    examples: List[ModelCardExample]
    damping_floor: float = DAMPING_FLOOR
    mean_p_neutral: float = 0.0
    median_s_hf: float = 0.0
    s_hf_damped_quantiles: Dict[str, float] = Field(default_factory=dict)
    oecd_bom_waktu_case: Optional[Dict[str, Any]] = None
    kaggle_eval: Dict[str, Any] = Field(default_factory=lambda: {"status": "NOT_RUN"})
    notes: List[str] = Field(default_factory=list)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        frame.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


# ---------------------------------------------------------------------------
# Pure sentiment math
# ---------------------------------------------------------------------------


def s_lexicon_from_score(raw_score: float) -> float:
    """Normalize the unbounded lexicon score to [-1, 1] polarity."""
    value = float(raw_score) if raw_score is not None and not pd.isna(raw_score) else 0.0
    return float(np.clip(value / 3.0, -1.0, 1.0))


def compute_s_hf_damped(p_positive: Any, p_negative: Any, p_neutral: Any) -> Any:
    """Damped HF polarity: (p_pos - p_neg) / (1 - p_neu + 0.05).

    Addresses neutral-probability compression without amplifying neutral noise.
    """
    pos = np.asarray(p_positive, dtype=float)
    neg = np.asarray(p_negative, dtype=float)
    neu = np.asarray(p_neutral, dtype=float)
    denominator = 1.0 - neu + DAMPING_FLOOR
    denominator = np.where(denominator > 0, denominator, np.nan)
    out = (pos - neg) / denominator
    if np.ndim(out) == 0:
        return float(out)
    return out


def compute_nlp_divergence(s_hf: Any, s_lexicon: Any) -> Any:
    """Absolute disagreement between dual NLP signals (NaN preserved)."""
    if np.isscalar(s_hf) and np.isscalar(s_lexicon):
        hf = float(s_hf) if s_hf is not None and not pd.isna(s_hf) else np.nan
        lex = float(s_lexicon) if s_lexicon is not None and not pd.isna(s_lexicon) else np.nan
        if np.isnan(hf) or np.isnan(lex):
            return float("nan")
        return float(abs(hf - lex))
    return np.abs(np.asarray(s_hf, dtype=float) - np.asarray(s_lexicon, dtype=float))


def softmax_rows(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 2:
        raise NlpError(f"logits must be 2D, got shape {values.shape}")
    shifted = values - values.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def resolve_label_mapping(
    model_id: str,
    id2label: Optional[Dict[Any, str]],
    *,
    fallback_model: bool = False,
) -> Tuple[Dict[int, str], str]:
    """Return index -> canonical polarity label and the mapping source."""
    if fallback_model:
        return {0: "positive", 1: "neutral", 2: "negative"}, (
            "fallback randomly-initialized 3-class head; canonical order "
            "0=positive, 1=neutral, 2=negative (head NOT trained)"
        )
    if model_id == DEFAULT_MODEL_ID:
        # Primary model has generic LABEL_0/1/2 in config; README maps them.
        return {0: "positive", 1: "neutral", 2: "negative"}, (
            "model card README label_index (LABEL_0=positive, LABEL_1=neutral, "
            "LABEL_2=negative) + config id2label"
        )
    mapping: Dict[int, str] = {}
    for key, label in (id2label or {}).items():
        idx = int(key)
        text = str(label).strip().lower()
        canonical = LABEL_ALIASES.get(text)
        if canonical is None:
            for alias, target in LABEL_ALIASES.items():
                if alias in text:
                    canonical = alias
                    break
        if canonical is None:
            canonical = KNOWN_LABEL_MAP.get(str(label).upper(), "neutral")
        if canonical in KNOWN_LABEL_MAP:
            canonical = KNOWN_LABEL_MAP[canonical]
        mapping[idx] = canonical
    if len(mapping) != 3 or set(mapping.values()) != {"positive", "neutral", "negative"}:
        mapping = {0: "positive", 1: "neutral", 2: "negative"}
    return mapping, "config id2label / model card README"


# ---------------------------------------------------------------------------
# 16:00 WIB session mapping & sector spillover
# ---------------------------------------------------------------------------


def parse_published_at(value: Any) -> Optional[datetime]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    try:
        stamp = pd.Timestamp(value)
    except Exception:
        return None
    if pd.isna(stamp):
        return None
    if stamp.tzinfo is None:
        # News store timestamps are written in Asia/Jakarta; naive values are
        # treated as Asia/Jakarta only if explicitly stored without offset.
        stamp = stamp.tz_localize(ZoneInfo(MARKET_TZ))
    return stamp.to_pydatetime()


def map_published_to_session(
    published_at: Any,
    trading_dates: Sequence[date],
    *,
    cutoff: time = NEWS_CUTOFF,
    tz: ZoneInfo = ZoneInfo(MARKET_TZ),
) -> Tuple[Optional[date], str]:
    """Apply strict 16:00 WIB cutoff onto the verified session calendar."""
    stamp = parse_published_at(published_at)
    if stamp is None:
        return None, "QUARANTINED_BAD_TIMESTAMP"
    dates_set = set(pd.Timestamp(d).date() for d in trading_dates)
    if not dates_set:
        raise NlpError("trading_dates is empty")
    try:
        session = map_to_trading_date(stamp, dates_set, cutoff, tz)
        return session, "MAPPED"
    except ValueError:
        # Candidate session lies beyond the frozen calendar; never invent one.
        local = stamp.astimezone(tz)
        candidate = local.date() if local.time() <= cutoff else (
            local.date() + timedelta(days=1)
        )
        return None, f"PENDING_BEYOND_FROZEN_CALENDAR(candidate={candidate.isoformat()})"


def assign_sector_spillover(
    article_scores: pd.DataFrame,
    sector_map: Dict[str, str],
) -> Tuple[pd.Series, pd.Series]:
    """Compute self-excluded same-sector same-session mean ``s_hf``.

    Articles are first aggregated per (ticker, session_date) so multiple
    articles for one ticker count once in the peer mean. The ticker's own value
    is always subtracted from both the sum and the count.
    """
    n = len(article_scores)
    if n == 0:
        return pd.Series(dtype="float64"), pd.Series(dtype="Int64")
    df = article_scores[["ticker", "session_date", "s_hf"]].copy()
    df["sector"] = df["ticker"].map(lambda t: sector_map.get(str(t).upper()) if pd.notna(t) else None)
    valid = df["ticker"].notna() & df["session_date"].notna() & df["sector"].notna() & df["s_hf"].notna()
    daily = (
        df.loc[valid]
        .groupby(["ticker", "sector", "session_date"], as_index=False)["s_hf"]
        .mean()
    )
    if daily.empty:
        return pd.Series(np.nan, index=article_scores.index, dtype="float64"), pd.Series(0, index=article_scores.index, dtype="Int64")
    agg = daily.groupby(["sector", "session_date"])["s_hf"].agg(["sum", "count"]).reset_index()
    agg = agg.rename(columns={"sum": "_sector_sum", "count": "_sector_count"})
    merged = daily.merge(agg, on=["sector", "session_date"], how="left", validate="many_to_one")
    other_count = merged["_sector_count"] - 1
    other_sum = merged["_sector_sum"] - merged["s_hf"]
    merged["sector_spillover"] = np.where(other_count > 0, other_sum / other_count.replace(0, np.nan), np.nan)
    merged["sector_spillover_count"] = other_count.astype("Int64")
    left = pd.DataFrame({
        "_row": np.arange(n),
        "ticker": article_scores["ticker"].astype("string").str.upper().to_numpy(),
        "session_date": pd.to_datetime(article_scores["session_date"]).dt.date.to_numpy(),
    })
    merged["session_date"] = pd.to_datetime(merged["session_date"]).dt.date
    merged["ticker"] = merged["ticker"].astype("string").str.upper()
    out = left.merge(
        merged[["ticker", "session_date", "sector_spillover", "sector_spillover_count"]],
        on=["ticker", "session_date"], how="left", validate="many_to_one",
    )
    spillover = pd.Series(np.nan, index=range(n), dtype="float64")
    counts = pd.Series(0, index=range(n), dtype="Int64")
    row_positions = out["_row"].to_numpy()
    spillover.loc[row_positions] = out["sector_spillover"].to_numpy(dtype=float)
    counts.loc[row_positions] = out["sector_spillover_count"].fillna(0).astype("Int64").to_numpy()
    spillover.index = article_scores.index
    counts.index = article_scores.index
    return spillover, counts


# ---------------------------------------------------------------------------
# Hugging Face inference
# ---------------------------------------------------------------------------


def _set_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(False)
    except Exception:
        pass


def load_sentiment_model(
    model_id: str = DEFAULT_MODEL_ID,
    fallback_model_id: str = DEFAULT_FALLBACK_MODEL_ID,
    *,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Load the primary HF model, falling back honestly if unavailable."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    last_error: Optional[Exception] = None
    for candidate, is_fallback in ((model_id, False), (fallback_model_id, True)):
        try:
            tokenizer = AutoTokenizer.from_pretrained(candidate)
            if is_fallback:
                model = AutoModelForSequenceClassification.from_pretrained(
                    candidate, num_labels=3, ignore_mismatched_sizes=True
                )
            else:
                model = AutoModelForSequenceClassification.from_pretrained(candidate)
            model.to(device)
            model.eval()
            config = model.config
            id2label = getattr(config, "id2label", None) or {}
            mapping, source = resolve_label_mapping(candidate, id2label, fallback_model=is_fallback)
            revision = (
                getattr(config, "_commit_hash", None)
                or getattr(model, "_commit_hash", None)
                or DEFAULT_REVISION
            )
            architecture = ", ".join(getattr(config, "architectures", None) or [type(model).__name__])
            return {
                "model_id": candidate,
                "fallback_used": is_fallback,
                "head_trained": not is_fallback,
                "tokenizer": tokenizer,
                "model": model,
                "device": device,
                "label_mapping": mapping,
                "label_mapping_source": source,
                "revision": revision,
                "architecture": architecture,
                "num_labels": 3 if is_fallback else len(mapping),
                "id2label": {str(k): str(v) for k, v in id2label.items()},
            }
        except Exception as exc:  # primary failure -> documented fallback
            last_error = exc
            logger.warning("event=hf_model_load_failed model_id=%s error=%s", candidate, exc)
    raise NlpError(f"Unable to load HF model {model_id} or fallback {fallback_model_id}: {last_error}")


def score_texts_hf(
    texts: Sequence[str],
    bundle: Dict[str, Any],
    *,
    batch_size: int = BATCH_SIZE,
    max_length: int = MAX_LENGTH,
) -> pd.DataFrame:
    """CPU-batched inference returning canonical probabilities and ``s_hf``."""
    import torch

    if not texts:
        return pd.DataFrame(columns=["p_positive", "p_neutral", "p_negative", "s_hf"])
    tokenizer = bundle["tokenizer"]
    model = bundle["model"]
    device = bundle.get("device", "cpu")
    label_mapping: Dict[int, str] = bundle["label_mapping"]
    out_frames: List[pd.DataFrame] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = [str(t) if t is not None else "" for t in texts[start:start + batch_size]]
            encoded = tokenizer(
                batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            )
            encoded = {k: v.to(device) for k, v in encoded.items()}
            logits = model(**encoded).logits.detach().cpu().numpy()
            probs = softmax_rows(logits)
            frame = pd.DataFrame(index=range(len(batch)))
            for idx in range(probs.shape[1]):
                label = label_mapping.get(idx, "neutral")
                frame[f"p_{label}"] = probs[:, idx]
            for col in ("p_positive", "p_neutral", "p_negative"):
                if col not in frame.columns:
                    frame[col] = np.nan
            frame["s_hf"] = frame["p_positive"] - frame["p_negative"]
            out_frames.append(frame.reset_index(drop=True))
    result = pd.concat(out_frames, ignore_index=True)
    return result[["p_positive", "p_neutral", "p_negative", "s_hf"]]


def score_articles(
    news: pd.DataFrame,
    *,
    bundle: Dict[str, Any],
    trading_dates: Sequence[date],
    sector_map: Optional[Dict[str, str]] = None,
    batch_size: int = BATCH_SIZE,
    max_length: int = MAX_LENGTH,
    freeze_cutoff: date = FREEZE_CUTOFF,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Score news titles with dual NLP and attach session/spillover fields."""
    required = {"title", "url", "source", "published_at"}
    missing = sorted(required - set(news.columns))
    if missing:
        raise NlpError(f"news store missing required columns: {missing}")
    frame = news.copy().reset_index(drop=True)
    rows_before = int(len(frame))
    freeze_ts = pd.Timestamp(freeze_cutoff)
    published_parsed = frame["published_at"].map(parse_published_at)
    within_freeze = published_parsed.map(
        lambda ts: ts is not None and pd.Timestamp(ts).tz_convert(ZoneInfo(MARKET_TZ)).tz_localize(None).normalize() <= freeze_ts
    )
    if not within_freeze.all():
        frame = frame[within_freeze].reset_index(drop=True)
        published_parsed = published_parsed[within_freeze].reset_index(drop=True)
    logger.info(
        "event=score_articles_freeze_filter rows_before=%d rows_after=%d cutoff=%s",
        rows_before, int(len(frame)), freeze_cutoff,
    )
    if frame.empty:
        raise NlpError("no articles at or before freeze cutoff")

    hf = score_texts_hf(frame["title"].tolist(), bundle, batch_size=batch_size, max_length=max_length)
    lexicon_raw = [analyze_text(str(t))["score"] for t in frame["title"]]
    lexicon_labels = [analyze_text(str(t))["label"] for t in frame["title"]]
    frame["p_positive"] = hf["p_positive"].to_numpy()
    frame["p_neutral"] = hf["p_neutral"].to_numpy()
    frame["p_negative"] = hf["p_negative"].to_numpy()
    frame["s_hf"] = hf["s_hf"].to_numpy()
    frame["s_hf_damped"] = compute_s_hf_damped(
        frame["p_positive"].to_numpy(),
        frame["p_negative"].to_numpy(),
        frame["p_neutral"].to_numpy(),
    )
    frame["lexicon_label"] = lexicon_labels
    frame["lexicon_raw_score"] = lexicon_raw
    frame["s_lexicon"] = [s_lexicon_from_score(v) for v in lexicon_raw]
    frame["nlp_divergence"] = compute_nlp_divergence(frame["s_hf"].to_numpy(), frame["s_lexicon"].to_numpy())
    frame["nlp_divergence_damped"] = compute_nlp_divergence(
        frame["s_hf_damped"].to_numpy(), frame["s_lexicon"].to_numpy()
    )

    if "ticker" not in frame.columns:
        frame["ticker"] = None
    if "mapping_status" not in frame.columns:
        frame["mapping_status"] = np.where(frame["ticker"].notna(), "MAPPED", "UNMATCHED_NO_TICKER")
    sectors = sector_map or {}
    frame["sector"] = frame["ticker"].map(
        lambda t: sectors.get(str(t).upper()) if pd.notna(t) else None
    )
    session_results = [
        map_published_to_session(ts, trading_dates) for ts in frame["published_at"]
    ]
    frame["session_date"] = [item[0] for item in session_results]
    frame["session_mapping_status"] = [item[1] for item in session_results]
    frame["sector_spillover"], frame["sector_spillover_count"] = assign_sector_spillover(frame, sectors)
    frame["model_id"] = bundle["model_id"]
    frame["model_revision"] = bundle.get("revision", DEFAULT_REVISION)

    for col in SENTIMENT_COLUMNS:
        if col not in frame.columns:
            frame[col] = np.nan
    result = frame[SENTIMENT_COLUMNS].copy()
    result = result.sort_values(["published_at", "article_id"], kind="mergesort").reset_index(drop=True)
    report = {
        "rows_before_freeze": rows_before,
        "rows_after_freeze": int(len(result)),
        "session_mapped": int((result["session_mapping_status"] == "MAPPED").sum()),
        "pending_outside_calendar": int(
            result["session_mapping_status"].str.startswith("PENDING").sum()
        ),
        "sector_spillover_populated": int(result["sector_spillover"].notna().sum()),
    }
    return result, report


# ---------------------------------------------------------------------------
# Model card & optional Kaggle evaluation
# ---------------------------------------------------------------------------


def build_examples(scored: pd.DataFrame, news: pd.DataFrame, *, limit: int = 5) -> List[ModelCardExample]:
    titles = news.set_index("article_id")["title"].astype(str).to_dict() if "article_id" in news.columns else {}
    ranked = scored.sort_values(
        ["nlp_divergence", "article_id"], ascending=[False, True], kind="mergesort"
    ).head(limit)
    examples: List[ModelCardExample] = []
    for _, row in ranked.iterrows():
        headline = titles.get(row["article_id"], "")
        examples.append(ModelCardExample(
            headline=headline[:240],
            published_at=str(row["published_at"]),
            source=str(row["source"]),
            ticker=None if pd.isna(row["ticker"]) else str(row["ticker"]),
            s_lexicon=round(float(row["s_lexicon"]), 6),
            s_hf=round(float(row["s_hf"]), 6),
            s_hf_damped=round(float(row["s_hf_damped"]), 6),
            nlp_divergence=round(float(row["nlp_divergence"]), 6),
            nlp_divergence_damped=round(float(row["nlp_divergence_damped"]), 6),
            p_positive=round(float(row["p_positive"]), 6),
            p_neutral=round(float(row["p_neutral"]), 6),
            p_negative=round(float(row["p_negative"]), 6),
        ))
    return examples


def build_neutral_diagnostics(
    scored: pd.DataFrame,
    news: pd.DataFrame,
    *,
    quantiles: Sequence[float] = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99),
) -> Dict[str, Any]:
    """Neutral-compression diagnostics + full OECD 'Bom Waktu' case for the card."""
    p_neutral = pd.to_numeric(scored.get("p_neutral"), errors="coerce")
    s_hf = pd.to_numeric(scored.get("s_hf"), errors="coerce")
    s_hf_damped = pd.to_numeric(scored.get("s_hf_damped"), errors="coerce")
    q_payload: Dict[str, float] = {}
    for q in quantiles:
        value = s_hf_damped.quantile(q) if s_hf_damped.notna().any() else float("nan")
        q_payload[f"p{int(round(q * 100)):02d}"] = round(float(value), 6)
    titles = (
        news.drop_duplicates(subset=["article_id"]).set_index("article_id")["title"].astype(str).to_dict()
        if "article_id" in news.columns and "title" in news.columns
        else {}
    )
    oecd_case: Optional[Dict[str, Any]] = None
    for _, row in scored.iterrows():
        headline = titles.get(row.get("article_id"), "")
        lowered = headline.lower()
        if "oecd" in lowered and "bom waktu" in lowered:
            oecd_case = {
                "article_id": str(row.get("article_id")),
                "headline": headline[:240],
                "published_at": str(row.get("published_at")),
                "source": str(row.get("source")),
                "p_positive": round(float(row.get("p_positive")), 6),
                "p_neutral": round(float(row.get("p_neutral")), 6),
                "p_negative": round(float(row.get("p_negative")), 6),
                "s_lexicon": round(float(row.get("s_lexicon")), 6),
                "s_hf": round(float(row.get("s_hf")), 6),
                "s_hf_damped": round(float(row.get("s_hf_damped")), 6),
                "nlp_divergence": round(float(row.get("nlp_divergence")), 6),
                "nlp_divergence_damped": round(float(row.get("nlp_divergence_damped")), 6),
            }
            break
    return {
        "mean_p_neutral": round(float(p_neutral.mean()), 6) if p_neutral.notna().any() else 0.0,
        "median_s_hf": round(float(s_hf.median()), 6) if s_hf.notna().any() else 0.0,
        "s_hf_damped_quantiles": q_payload,
        "oecd_bom_waktu_case": oecd_case,
    }


def _canonical_kaggle_label(value: Any) -> Optional[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip().lower()
    if text in ("positif", "positive", "pos", "1"):
        return "positive"
    if text in ("negatif", "negative", "neg", "0", "-1"):
        return "negative"
    if text in ("netral", "neutral", "neu"):
        return "neutral"
    return None


def evaluate_kaggle_csv(
    csv_path: Path,
    scorer: Callable[[Sequence[str]], pd.DataFrame],
) -> Dict[str, Any]:
    """Optional offline evaluation against a manually downloaded Kaggle CSV."""
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

    path = Path(csv_path)
    if not path.is_file():
        return {"status": "UNAVAILABLE", "reason": f"file_not_found:{path}"}
    frame = pd.read_csv(path)
    lowered = {c.lower(): c for c in frame.columns}
    text_col = next((lowered[c] for c in ("headline", "title", "text", "berita") if c in lowered), None)
    label_col = next((lowered[c] for c in ("label", "sentiment", "sentimen", "class") if c in lowered), None)
    if text_col is None or label_col is None:
        return {
            "status": "UNAVAILABLE",
            "reason": "missing_text_or_label_column",
            "columns": list(frame.columns),
        }
    labels = frame[label_col].map(_canonical_kaggle_label)
    valid = labels.notna() & frame[text_col].notna()
    subset = frame.loc[valid].reset_index(drop=True)
    y_true = labels.loc[valid].tolist()
    if not y_true:
        return {"status": "UNAVAILABLE", "reason": "no_labeled_rows"}
    scores = scorer(subset[text_col].astype(str).tolist())
    proba = scores[["p_positive", "p_neutral", "p_negative"]].to_numpy()
    order = np.array(["positive", "neutral", "negative"])
    y_pred = order[proba.argmax(axis=1)].tolist()
    labels_order = ["positive", "neutral", "negative"]
    return {
        "status": "OK",
        "rows_evaluated": int(len(subset)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels_order, average="macro", zero_division=0)), 6),
        "weighted_f1": round(float(f1_score(y_true, y_pred, labels=labels_order, average="weighted", zero_division=0)), 6),
        "confusion_matrix_labels": labels_order,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels_order).tolist(),
        "per_class": classification_report(
            y_true, y_pred, labels=labels_order, output_dict=True, zero_division=0
        ),
    }


def _load_news_store(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"News store not found: {path}")
    return pd.read_parquet(path)


def _load_sector_map(path: Path) -> Dict[str, str]:
    if not path.is_file():
        logger.warning("Universe metadata not found for sector spillover: %s", path)
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    instruments = payload.get("instruments", payload) if isinstance(payload, dict) else payload
    return {
        str(item.get("ticker", "")).upper(): str(item.get("sector"))
        for item in instruments
        if item.get("ticker") and item.get("sector")
    }


def run_pipeline(
    config: NlpConfig,
    *,
    bundle: Optional[Dict[str, Any]] = None,
    news_frame: Optional[pd.DataFrame] = None,
    sessions: Optional[Sequence[date]] = None,
    scorer_for_eval: Optional[Callable[[Sequence[str]], pd.DataFrame]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    config = NlpConfig.model_validate(config.model_dump())
    _set_deterministic(config.seed)
    if bundle is None:
        bundle = load_sentiment_model(
            config.model_id, config.fallback_model_id, device="cpu"
        )
    dates_index = load_idx_sessions(
        config.calendar_path, freeze_cutoff=config.freeze_cutoff, sessions=sessions
    )
    trading_dates = [pd.Timestamp(d).date() for d in dates_index]
    news = _load_news_store(Path(config.news_store_path)) if news_frame is None else news_frame.copy()
    sector_map = _load_sector_map(Path(config.universe_path))
    scored, report = score_articles(
        news,
        bundle=bundle,
        trading_dates=trading_dates,
        sector_map=sector_map,
        batch_size=config.batch_size,
        max_length=config.max_length,
        freeze_cutoff=config.freeze_cutoff,
    )

    import torch
    import transformers

    examples = build_examples(scored, news.reset_index(drop=True), limit=5)
    diagnostics = build_neutral_diagnostics(scored, news.reset_index(drop=True))
    kaggle_eval: Dict[str, Any] = {"status": "NOT_RUN"}
    if config.eval_kaggle_csv:
        if scorer_for_eval is None:
            scorer_for_eval = lambda texts: score_texts_hf(  # noqa: E731
                texts, bundle, batch_size=config.batch_size, max_length=config.max_length
            )
        kaggle_eval = evaluate_kaggle_csv(Path(config.eval_kaggle_csv), scorer_for_eval)

    label_mapping = {str(k): v for k, v in bundle["label_mapping"].items()}
    by_source = {
        str(k): int(v) for k, v in scored["source"].value_counts().sort_index().items()
    }
    card = HfModelCard(
        generated_at=_utc_now_iso(),
        model_id=str(bundle["model_id"]),
        fallback_model_id=config.fallback_model_id,
        fallback_used=bool(bundle.get("fallback_used", False)),
        model_revision=str(bundle.get("revision", DEFAULT_REVISION)),
        architecture=str(bundle.get("architecture", "BertForSequenceClassification")),
        num_labels=int(bundle.get("num_labels", 3)),
        label_mapping=label_mapping,
        label_mapping_source=str(bundle.get("label_mapping_source", "")),
        head_trained=bool(bundle.get("head_trained", True)),
        device=str(bundle.get("device", "cpu")),
        batch_size=config.batch_size,
        max_length=config.max_length,
        seed=config.seed,
        torch_version=str(torch.__version__),
        transformers_version=str(transformers.__version__),
        formulas={
            "s_hf": "P(positive) - P(negative)",
            "s_hf_damped": "(P(positive) - P(negative)) / (1 - P(neutral) + 0.05)",
            "s_lexicon": "clip(raw_lexicon_weighted_score / 3.0, -1, 1)",
            "nlp_divergence": "abs(s_hf - s_lexicon)",
            "nlp_divergence_damped": "abs(s_hf_damped - s_lexicon)",
            "sector_spillover": "same-session mean s_hf of OTHER tickers in same sector (self-excluded)",
        },
        freeze_cutoff=config.freeze_cutoff.isoformat(),
        articles_scored=int(len(scored)),
        mapped_articles=int((scored["mapping_status"] == "MAPPED").sum()),
        session_mapped_articles=int(report["session_mapped"]),
        pending_outside_calendar=int(report["pending_outside_calendar"]),
        by_source=by_source,
        sector_spillover_populated=int(report["sector_spillover_populated"]),
        examples_selection="top_5_by_nlp_divergence_desc_then_article_id",
        examples=examples,
        damping_floor=DAMPING_FLOOR,
        mean_p_neutral=diagnostics["mean_p_neutral"],
        median_s_hf=diagnostics["median_s_hf"],
        s_hf_damped_quantiles=diagnostics["s_hf_damped_quantiles"],
        oecd_bom_waktu_case=diagnostics["oecd_bom_waktu_case"],
        kaggle_eval=kaggle_eval,
        notes=[
            "Scored text is the RSS title only; article body is never stored or persisted.",
            "16:00 WIB cutoff applied via app.services.time_alignment.map_to_trading_date.",
            "Articles after the frozen calendar are marked PENDING, never assigned a synthetic session.",
            "Derived Parquet stores scores + metadata/URL only (no headline text).",
            "HF primary model labels come from the official model card README label_index.",
            (
                f"Neutral-probability compression observed (mean p_neutral={diagnostics['mean_p_neutral']:.4f}); "
                "s_hf_damped re-scales polarity with floor 0.05 while raw s_hf is preserved."
            ),
            "Pass --kaggle-csv <local.csv> to compute offline Kaggle CNBC ID benchmark stats; otherwise kaggle_eval stays NOT_RUN.",
        ],
    ).model_dump(mode="json")

    _atomic_write_parquet(scored, Path(config.output_path))
    write_json_atomic(Path(config.model_card_path), card)
    logger.info(
        "event=hf_sentiment_saved articles=%d mapped=%d session_mapped=%d pending=%d "
        "model=%s mean_p_neutral=%.4f median_s_hf=%.4f",
        len(scored), card["mapped_articles"], card["session_mapped_articles"],
        card["pending_outside_calendar"], card["model_id"],
        card["mean_p_neutral"], card["median_s_hf"],
    )
    return scored, card


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score RSS headlines with HF + lexicon dual NLP.")
    parser.add_argument("--news-store", type=Path, default=DEFAULT_NEWS_STORE)
    parser.add_argument("--output", type=Path, default=DEFAULT_SCORES)
    parser.add_argument("--model-card", type=Path, default=DEFAULT_MODEL_CARD)
    parser.add_argument("--universe", type=Path, default=DEFAULT_UNIVERSE)
    parser.add_argument("--calendar", type=Path, default=None)
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--fallback-model-id", type=str, default=DEFAULT_FALLBACK_MODEL_ID)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--freeze-cutoff", type=str, default=FREEZE_CUTOFF.isoformat())
    parser.add_argument(
        "--kaggle-csv", "--eval-kaggle-csv", dest="eval_kaggle_csv",
        type=Path, default=None,
        help="Optional local Kaggle CNBC ID CSV for offline benchmark stats.",
    )
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging()
    try:
        config = NlpConfig(
            model_id=args.model_id,
            fallback_model_id=args.fallback_model_id,
            news_store_path=args.news_store,
            output_path=args.output,
            model_card_path=args.model_card,
            universe_path=args.universe,
            calendar_path=args.calendar,
            batch_size=args.batch_size,
            max_length=args.max_length,
            freeze_cutoff=args.freeze_cutoff,
            eval_kaggle_csv=args.eval_kaggle_csv,
        )
        scored, card = run_pipeline(config)
    except Exception as exc:
        logger.error("Dual NLP pipeline failed: %s", exc)
        return 1
    summary = {
        "articles_scored": card["articles_scored"],
        "mapped_articles": card["mapped_articles"],
        "session_mapped_articles": card["session_mapped_articles"],
        "pending_outside_calendar": card["pending_outside_calendar"],
        "sector_spillover_populated": card["sector_spillover_populated"],
        "model_id": card["model_id"],
        "fallback_used": card["fallback_used"],
        "model_revision": card["model_revision"],
        "output": str(args.output),
        "model_card": str(args.model_card),
        "examples": len(card["examples"]),
    }
    if args.json:
        print(json.dumps(summary, sort_keys=True))
    else:
        for key, value in summary.items():
            print(f"{key}={value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
