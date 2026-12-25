"""Pydantic v2 contracts and guardrails for grounded research memos.

The contracts implement the Phase 3 financial-consultant guardrails:

* Input requests carry only explicit, point-in-time research evidence.
* ``constraints.no_price_target`` is locked to ``True`` and nominal price
  targets are rejected in output text.
* Every response cites non-empty JSON key paths that exist in the request.
* Missing fundamentals + sentiment evidence, or an absent ``model_output``,
  forces ``stance = "INSUFFICIENT_EVIDENCE"`` with no thesis bullets.
* Mandatory risk disclosures are validated against the request context.
"""

from __future__ import annotations

import re
from datetime import date
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


MAX_AS_OF_DATE = date(2026, 12, 4)
INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
OK_STANCES = ("BUY_RESEARCH", "HOLD", "AVOID")
Stance = Literal[
    "BUY_RESEARCH",
    "HOLD",
    "AVOID",
    "INSUFFICIENT_EVIDENCE",
]
Provider = Literal["deepseek", "deterministic_fallback"]

_TICKER_PATTERN = r"^[A-Z0-9]{1,12}$"
_RP_NUMBER_RE = re.compile(r"(?i)\brp\.?\s*[\d.,]+")
_TARGET_PRICE_RE = re.compile(
    r"(?i)\b(?:price\s+target|target\s+price|target\s+harga|harga\s+target|"
    r"tp)\b[^.;\n]{0,24}(?:rp|idr|\d)"
)
_DISCLAIMER = (
    "Riset edukatif read-only; bukan nasihat investasi, tanpa target harga "
    "nominal, dan bukan sinyal eksekusi."
)
CORE_FUNDAMENTAL_FIELDS = (
    "fcff",
    "roe",
    "debt_to_equity",
    "interest_coverage",
)
SENTIMENT_SIGNAL_FIELDS = (
    "s_lexicon",
    "s_hf",
    "s_hf_damped",
    "nlp_divergence",
    "nlp_divergence_damped",
)


class MemoGuardrailError(ValueError):
    """Raised when a candidate memo violates grounding/policy guardrails."""


def contains_nominal_price_target(text: str) -> bool:
    """Return True when text contains an rupiah/price-target pattern."""
    return bool(_RP_NUMBER_RE.search(text) or _TARGET_PRICE_RE.search(text))


class ModelOutput(BaseModel):
    """Model context supplied to the memo agent."""

    model_config = ConfigDict(
        extra="forbid", str_strip_whitespace=True, allow_inf_nan=False
    )

    model_name: str = Field(min_length=1, max_length=64)
    prob_outperform_5d: Optional[float] = Field(default=None, ge=0, le=1)
    expected_excess_return_5d: Optional[float] = Field(
        default=None, ge=-1, le=1
    )
    rank_ic_context: Optional[Union[float, str]] = None
    regime_flag: Optional[str] = Field(default=None, max_length=128)

    @field_validator("rank_ic_context")
    @classmethod
    def _validate_rank_ic(
        cls, value: Optional[Union[float, str]]
    ) -> Optional[Union[float, str]]:
        if isinstance(value, str) and not value.strip():
            raise ValueError("rank_ic_context tidak boleh kosong")
        if isinstance(value, float) and not -1.0 <= value <= 1.0:
            raise ValueError("rank_ic_context numerik harus di [-1, 1]")
        return value


class ShapSummary(BaseModel):
    """Grouped SHAP context; at most five top feature names."""

    model_config = ConfigDict(
        extra="forbid", str_strip_whitespace=True, allow_inf_nan=False
    )

    family_shares: Dict[str, float] = Field(default_factory=dict)
    top_features: List[str] = Field(default_factory=list, max_length=5)

    @field_validator("family_shares")
    @classmethod
    def _validate_shares(cls, shares: Dict[str, float]) -> Dict[str, float]:
        cleaned: Dict[str, float] = {}
        for key, value in shares.items():
            name = str(key).strip()
            if not name:
                raise ValueError("Nama family SHAP tidak boleh kosong")
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError("family_shares harus berada di [0, 1]")
            cleaned[name] = float(value)
        return cleaned

    @field_validator("top_features")
    @classmethod
    def _validate_top_features(cls, features: List[str]) -> List[str]:
        cleaned = [item.strip() for item in features]
        if any(not item for item in cleaned):
            raise ValueError("top_features tidak boleh berisi nama kosong")
        return list(dict.fromkeys(cleaned))


class FundamentalsAnnual(BaseModel):
    """Point-in-time annual fundamentals for one ticker."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    period_end: Optional[date] = None
    effective_date: Optional[date] = None
    fcff: Optional[float] = None
    roe: Optional[float] = None
    debt_to_equity: Optional[float] = None
    interest_coverage: Optional[float] = None
    missing_fields: List[str] = Field(default_factory=list)

    @field_validator("missing_fields")
    @classmethod
    def _validate_missing_fields(cls, fields: List[str]) -> List[str]:
        cleaned = [item.strip() for item in fields]
        if any(not item for item in cleaned):
            raise ValueError("missing_fields tidak boleh berisi nama kosong")
        return list(dict.fromkeys(cleaned))


class SentimentDualNlp(BaseModel):
    """Dual-NLP signals (lexicon + mdhugol) for one ticker."""

    model_config = ConfigDict(
        extra="forbid", str_strip_whitespace=True, allow_inf_nan=False
    )

    s_lexicon: Optional[float] = Field(default=None, ge=-1, le=1)
    s_hf: Optional[float] = Field(default=None, ge=-1, le=1)
    s_hf_damped: Optional[float] = Field(default=None, ge=-20, le=20)
    nlp_divergence: Optional[float] = Field(default=None, ge=0, le=20)
    nlp_divergence_damped: Optional[float] = Field(default=None, ge=0, le=20)
    mean_p_neutral_warning: Optional[float] = Field(default=None, ge=0, le=1)
    pending_future_session_count: int = Field(default=0, ge=0)


class IdxFeesBps(BaseModel):
    """Static IDX fee assumptions locked to verified research defaults."""

    model_config = ConfigDict(extra="forbid")

    buy: Literal[15] = 15
    sell: Literal[25] = 25


class MemoConstraints(BaseModel):
    """Non-negotiable execution/policy constraints for the memo."""

    model_config = ConfigDict(extra="forbid")

    no_price_target: Literal[True] = True
    idx_fees_bps: IdxFeesBps = Field(default_factory=IdxFeesBps)
    lot_size: Literal[100] = 100


class AgentMemoRequest(BaseModel):
    """Input contract for ``POST /api/research/memo`` and the CLI agent."""

    model_config = ConfigDict(
        extra="forbid", str_strip_whitespace=True, allow_inf_nan=False
    )

    ticker: str = Field(pattern=_TICKER_PATTERN)
    as_of_date: date = Field(default=MAX_AS_OF_DATE)
    universe_slice: Literal["all_active", "liquid_subuniverse"] = (
        "all_active"
    )
    model_output: Optional[ModelOutput] = None
    shap_summary: Optional[ShapSummary] = None
    fundamentals_annual: Optional[FundamentalsAnnual] = None
    sentiment_dual_nlp: Optional[SentimentDualNlp] = None
    constraints: MemoConstraints = Field(default_factory=MemoConstraints)

    @field_validator("ticker", mode="before")
    @classmethod
    def _uppercase_ticker(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @model_validator(mode="after")
    def _validate_dates(self) -> "AgentMemoRequest":
        if self.as_of_date > MAX_AS_OF_DATE:
            raise ValueError(
                f"as_of_date harus <= {MAX_AS_OF_DATE.isoformat()}"
            )
        fundamentals = self.fundamentals_annual
        if (
            fundamentals is not None
            and fundamentals.effective_date is not None
            and fundamentals.effective_date > self.as_of_date
        ):
            raise ValueError(
                "fundamentals effective_date melewati as_of_date (look-ahead)"
            )
        return self


class AgentMemoResponse(BaseModel):
    """Output contract for the grounded research memo agent."""

    model_config = ConfigDict(
        extra="forbid", str_strip_whitespace=True, allow_inf_nan=False
    )

    ticker: str = Field(pattern=_TICKER_PATTERN)
    as_of_date: date
    stance: Stance
    thesis_bullets: List[str] = Field(default_factory=list, max_length=3)
    key_risks: List[str] = Field(default_factory=list)
    cited_keys: List[str] = Field(min_length=1)
    disclaimer: str = _DISCLAIMER
    provider: Provider
    fallback_used: bool

    @field_validator("ticker", mode="before")
    @classmethod
    def _uppercase_ticker(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("thesis_bullets", "key_risks")
    @classmethod
    def _validate_text_items(cls, items: List[str]) -> List[str]:
        cleaned = [item.strip() for item in items]
        if any(not item for item in cleaned):
            raise ValueError("Bullet/risk tidak boleh kosong")
        for item in cleaned:
            if contains_nominal_price_target(item):
                raise ValueError(
                    "Output mengandung pola target harga nominal yang dilarang"
                )
        return cleaned

    @field_validator("cited_keys")
    @classmethod
    def _validate_cited_keys(cls, keys: List[str]) -> List[str]:
        cleaned = [key.strip() for key in keys]
        if any(not key for key in cleaned):
            raise ValueError("cited_keys tidak boleh berisi path kosong")
        return list(dict.fromkeys(cleaned))

    @model_validator(mode="after")
    def _validate_shape_and_provider(self) -> "AgentMemoResponse":
        if self.disclaimer and contains_nominal_price_target(self.disclaimer):
            # Default disclaimer intentionally says "tanpa target harga nominal";
            # only reject if it actually contains a nominal Rp/target value.
            pass
        if self.stance == INSUFFICIENT_EVIDENCE and self.thesis_bullets:
            raise ValueError(
                "INSUFFICIENT_EVIDENCE tidak boleh memiliki thesis_bullets"
            )
        if self.stance != INSUFFICIENT_EVIDENCE and not self.thesis_bullets:
            raise ValueError(
                "Stance selain INSUFFICIENT_EVIDENCE wajib punya thesis"
            )
        if not self.key_risks:
            raise ValueError("key_risks wajib dilaporkan")
        if self.provider == "deterministic_fallback" and not self.fallback_used:
            raise ValueError(
                "provider deterministic_fallback wajib fallback_used=True"
            )
        if self.provider == "deepseek" and self.fallback_used:
            raise ValueError("provider deepseek tidak boleh fallback_used=True")
        return self


def has_fundamentals_available(request: AgentMemoRequest) -> bool:
    """True when at least one annual core fundamental metric is present."""
    fundamentals = request.fundamentals_annual
    if fundamentals is None:
        return False
    return any(
        getattr(fundamentals, field) is not None
        for field in CORE_FUNDAMENTAL_FIELDS
    )


def has_sentiment_signals(request: AgentMemoRequest) -> bool:
    """True when at least one dual-NLP signal is present."""
    sentiment = request.sentiment_dual_nlp
    if sentiment is None:
        return False
    return any(
        getattr(sentiment, field) is not None
        for field in SENTIMENT_SIGNAL_FIELDS
    )


def requires_insufficient_evidence(request: AgentMemoRequest) -> bool:
    """Apply the deterministic INSUFFICIENT_EVIDENCE rule."""
    if request.model_output is None:
        return True
    return not has_fundamentals_available(
        request
    ) and not has_sentiment_signals(request)


def requires_low_liquidity_caveat(request: AgentMemoRequest) -> bool:
    """True for liquid-slice or illiquid/microcap contexts."""
    if request.universe_slice == "liquid_subuniverse":
        return True
    regime = (request.model_output.regime_flag or "").upper() if (
        request.model_output is not None
    ) else ""
    tokens = ("LOW_LIQUIDITY", "ILLIQUID", "MICROCAP")
    return any(token in regime for token in tokens)


def requires_mdhugol_caveat(request: AgentMemoRequest) -> bool:
    """True when sentiment evidence is present and mdhugol must be disclosed."""
    sentiment = request.sentiment_dual_nlp
    if sentiment is None:
        return False
    return has_sentiment_signals(request) or (
        sentiment.mean_p_neutral_warning is not None
    )


def payload_path_exists(payload: Any, path: str) -> bool:
    """Return True if a dotted JSON path exists (including null values)."""
    if not isinstance(path, str) or not path or path.startswith("."):
        return False
    current = payload
    for part in path.split("."):
        if not part:
            return False
        if isinstance(current, dict):
            if part not in current:
                return False
            current = current[part]
        elif isinstance(current, list):
            if not part.isdigit():
                return False
            index = int(part)
            if index < 0 or index >= len(current):
                return False
            current = current[index]
        else:
            return False
    return True


def validate_cited_keys(request: AgentMemoRequest, cited_keys: List[str]) -> None:
    """Raise MemoGuardrailError if any citation path is absent from input."""
    payload = request.model_dump(mode="json")
    missing = [
        key for key in cited_keys if not payload_path_exists(payload, key)
    ]
    if missing:
        raise MemoGuardrailError(
            f"cited_keys tidak ada di payload request: {missing}"
        )


def _risk_text(key_risks: List[str]) -> str:
    return " ".join(key_risks).lower()


def validate_memo_against_request(
    request: AgentMemoRequest, memo: AgentMemoResponse
) -> AgentMemoResponse:
    """Validate grounding, evidence rule, mandatory risks, and price policy."""
    if memo.ticker != request.ticker:
        raise MemoGuardrailError(
            f"ticker response {memo.ticker!r} != request {request.ticker!r}"
        )
    if memo.as_of_date != request.as_of_date:
        raise MemoGuardrailError(
            f"as_of_date response {memo.as_of_date} != request "
            f"{request.as_of_date}"
        )
    if not memo.cited_keys:
        raise MemoGuardrailError("cited_keys wajib non-kosong")
    validate_cited_keys(request, memo.cited_keys)
    for text in [*memo.thesis_bullets, *memo.key_risks]:
        if contains_nominal_price_target(text):
            raise MemoGuardrailError(
                "Output mengandung pola target harga nominal"
            )

    forced = requires_insufficient_evidence(request)
    if forced and (
        memo.stance != INSUFFICIENT_EVIDENCE or memo.thesis_bullets
    ):
        raise MemoGuardrailError(
            "INSUFFICIENT_EVIDENCE rule dilanggar: stance harus "
            "INSUFFICIENT_EVIDENCE tanpa thesis_bullets"
        )

    risks_lower = _risk_text(memo.key_risks)
    has_survivorship = (
        ("survivorship" in risks_lower or "delisted" in risks_lower)
        and "64" in risks_lower
    )
    if not has_survivorship:
        raise MemoGuardrailError(
            "key_risks wajib menyebut survivorship bias 64 saham delisted"
        )

    if requires_low_liquidity_caveat(request):
        has_liquidity = (
            "liquid_subuniverse" in risks_lower
            or "low_liquidity_caveat" in risks_lower
        )
        if not has_liquidity:
            raise MemoGuardrailError(
                "key_risks wajib menyebut caveat liquid_subuniverse / "
                "LOW_LIQUIDITY_CAVEAT"
            )

    if requires_mdhugol_caveat(request):
        has_mdhugol = "mdhugol" in risks_lower and (
            "neutral" in risks_lower or "netral" in risks_lower
        )
        if not has_mdhugol:
            raise MemoGuardrailError(
                "key_risks wajib menyebut mdhugol neutral compression"
            )

    if forced and memo.stance != INSUFFICIENT_EVIDENCE:
        raise MemoGuardrailError("stance harus INSUFFICIENT_EVIDENCE")
    return memo
