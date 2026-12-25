"""Pydantic v2 input/output contracts for the grounded research memo agent.

The memo contract is deliberately strict:

* ``no_price_target`` is always ``True``; nominal price targets are rejected.
* Every claim must cite at least one key from the supplied ``evidence`` map.
* If evidence is missing or no grounded claim can be produced, the response
  status must be ``INSUFFICIENT_EVIDENCE`` with an empty ``claims`` list.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
OK_STATUS = "OK"

_TICKER_PATTERN = r"^[A-Z0-9]{1,12}$"
_PRICE_TARGET_RE = re.compile(
    r"(?i)\b(?:price\s+target|target\s+price|target\s+harga|harga\s+target)\b"
    r"|\btp\b\s*(?:rp|idr)?\s*\d"
)
_DISCLAIMER = (
    "Riset edukatif read-only; bukan nasihat investasi, tanpa target harga "
    "nominal, dan bukan sinyal eksekusi."
)


class MemoRequest(BaseModel):
    """Input contract for ``POST /api/research/memo`` and the CLI."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(
        default="Ringkas temuan riset utama dan batasannya.",
        min_length=1,
        max_length=1000,
    )
    ticker: Optional[str] = Field(default=None, pattern=_TICKER_PATTERN)
    dry_run: bool = Field(
        default=False,
        description="Paksa mode offline deterministik tanpa memanggil DeepSeek.",
    )

    @field_validator("ticker", mode="before")
    @classmethod
    def _uppercase_ticker(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().upper()
        return value


class MemoClaim(BaseModel):
    """One atomic claim grounded by at least one evidence key."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    text: str = Field(min_length=1, max_length=2000)
    cited_keys: List[str] = Field(min_length=1)

    @field_validator("cited_keys")
    @classmethod
    def _validate_cited_keys(cls, keys: List[str]) -> List[str]:
        cleaned = [key.strip() for key in keys]
        if any(not key for key in cleaned):
            raise ValueError("cited_keys tidak boleh berisi key kosong")
        return list(dict.fromkeys(cleaned))

    @field_validator("text")
    @classmethod
    def _reject_price_target(cls, text: str) -> str:
        if _PRICE_TARGET_RE.search(text):
            raise ValueError("Klaim mengandung target harga nominal yang dilarang")
        return text


class AgentMemo(BaseModel):
    """Output contract returned by the agent and the FastAPI route."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["OK", "INSUFFICIENT_EVIDENCE"] = OK_STATUS
    no_price_target: Literal[True] = True
    fallback_used: bool = False
    ticker: Optional[str] = Field(default=None, pattern=_TICKER_PATTERN)
    question: str = Field(min_length=1, max_length=1000)
    evidence: Dict[str, Any] = Field(default_factory=dict)
    claims: List[MemoClaim] = Field(default_factory=list)
    caveats: List[str] = Field(default_factory=list)
    disclaimer: str = _DISCLAIMER

    @model_validator(mode="after")
    def _enforce_grounding_rule(self) -> "AgentMemo":
        evidence_keys = set(self.evidence)

        for index, claim in enumerate(self.claims):
            unknown = [key for key in claim.cited_keys if key not in evidence_keys]
            if unknown:
                raise ValueError(
                    f"Claim {index} cites keys absent from evidence: {unknown}"
                )

        if self.status == INSUFFICIENT_EVIDENCE:
            if self.claims:
                raise ValueError(
                    "INSUFFICIENT_EVIDENCE requires an empty claims list"
                )
            return self

        if not evidence_keys:
            raise ValueError("status OK requires non-empty evidence")
        if not self.claims:
            raise ValueError("status OK requires at least one grounded claim")
        return self
