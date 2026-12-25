"""Fundamental, capital-flow and macro readiness (TASK 122 §5, §7).

The goal is to make gaps measurable, not to manufacture coverage.

- Fundamentals: report which of the required line items are readable from any
  installed dataset. An empty dataset yields explicit ``UNAVAILABLE`` per field.
- Capital flow: keep actual transaction data separate from derived market
  activity and from any price/volume proxy. A proxy is labelled ``PROXY`` and is
  never described as investor money flow.
- Macro: report availability, frequency and provenance from the existing macro
  repository, and mark automated providers that are disabled.

All functions are pure over local data; the caller supplies frames so tests do
not need network or a specific data directory.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

from app.core.logging import get_logger
from ml.readiness.status import (
    BASIS_DERIVED,
    BASIS_NONE,
    BASIS_OBSERVED,
    BASIS_PROXY,
    PARTIAL,
    PROXY,
    UNAVAILABLE,
    VERIFIED,
)

logger = get_logger(__name__)

# Required fundamental line items (canonical names used by ml.fundamentals).
REQUIRED_FUNDAMENTAL_ITEMS: List[str] = [
    "revenue",
    "gross_profit",
    "operating_income",
    "net_income",
    "total_assets",
    "total_liabilities",
    "total_equity",
    "operating_cash_flow",
    "free_cash_flow",
    "eps",
    "shares_outstanding",
]

# Items derivable rather than always reported directly.
DERIVABLE_ITEMS = {"free_cash_flow": "operating_cash_flow - absolute(capex)"}


def build_fundamental_readiness(
    statements: Optional[pd.DataFrame] = None,
    tickers: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Report per-line-item availability without fabricating values."""
    if statements is None:
        statements = pd.DataFrame()

    from ml.fundamentals.metrics import canonical_line_item

    if statements.empty:
        fields = {
            item: {
                "status": UNAVAILABLE,
                "observations": 0,
                "basis": BASIS_NONE,
                "reason": "No fundamental dataset installed.",
            }
            for item in REQUIRED_FUNDAMENTAL_ITEMS
        }
        return {
            "status": UNAVAILABLE,
            "tickers_with_data": 0,
            "tickers_requested": len(tickers or []),
            "rows": 0,
            "fields": fields,
            "reporting_metadata": {
                "preserves_period": False,
                "preserves_publication_date": False,
                "preserves_currency": False,
                "preserves_units": False,
                "preserves_restatement": False,
            },
            "notes": [
                "No verified fundamental dataset is installed; values are not "
                "treated as zero.",
                "IDX issuer reports returned HTTP 403 from this environment.",
            ],
        }

    work = statements.copy()
    if "line_item" in work.columns:
        work["_canonical"] = work["line_item"].map(canonical_line_item)

    fields: Dict[str, Dict[str, Any]] = {}
    for item in REQUIRED_FUNDAMENTAL_ITEMS:
        if item == "total_liabilities" and "total_liabilities" not in set(
            work.get("_canonical", pd.Series(dtype=str))
        ):
            observations = 0
            reason = (
                "Total liabilities is not reported directly; derive it only "
                "when total assets and equity are both present."
            )
            fields[item] = {
                "status": UNAVAILABLE,
                "observations": observations,
                "basis": BASIS_DERIVED if item in DERIVABLE_ITEMS else BASIS_NONE,
                "reason": reason,
            }
            continue
        mask = work.get("_canonical") == item if "_canonical" in work else pd.Series(False, index=work.index)
        subset = work[mask] if "_canonical" in work else work.iloc[0:0]
        if "value" in subset.columns:
            observations = int(subset["value"].notna().sum())
        else:
            observations = int(len(subset))
        if observations:
            fields[item] = {
                "status": VERIFIED,
                "observations": observations,
                "basis": BASIS_DERIVED if item in DERIVABLE_ITEMS else BASIS_OBSERVED,
                "reason": None,
            }
        else:
            fields[item] = {
                "status": UNAVAILABLE,
                "observations": 0,
                "basis": BASIS_DERIVED if item in DERIVABLE_ITEMS else BASIS_NONE,
                "reason": "Line item not present in the installed dataset.",
            }

    available = [name for name, info in fields.items() if info["status"] == VERIFIED]
    metadata_present = {
        "preserves_period": bool({"period_start", "period_end"}.issubset(statements.columns)),
        "preserves_publication_date": "published_at" in statements.columns,
        "preserves_currency": "currency" in statements.columns,
        "preserves_units": "unit_scale" in statements.columns,
        "preserves_restatement": "restatement_of" in statements.columns,
    }
    return {
        "status": VERIFIED if len(available) == len(REQUIRED_FUNDAMENTAL_ITEMS) else PARTIAL,
        "tickers_with_data": int(statements["ticker"].nunique()) if "ticker" in statements.columns else 0,
        "tickers_requested": len(tickers or []),
        "rows": int(len(statements)),
        "fields": fields,
        "reporting_metadata": metadata_present,
        "notes": [
            "Missing values remain NULL; they are never written as zero.",
            "Free cash flow is derived only when CFO and capex are both present.",
        ],
    }


# ---------------------------------------------------------------------------
# Capital flow
# ---------------------------------------------------------------------------

def build_capital_flow_readiness(
    observations: Optional[pd.DataFrame] = None,
    price_panel: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Separate actual flow data from derived/proxy market activity."""
    actual: Dict[str, Any]
    observations = observations if observations is not None else pd.DataFrame()

    if observations.empty:
        actual = {
            "status": UNAVAILABLE,
            "basis": BASIS_NONE,
            "rows": 0,
            "reason": (
                "No licensed or manually verified investor/broker flow is "
                "installed. Provider access is not established."
            ),
        }
        foreign = {
            "status": UNAVAILABLE,
            "basis": BASIS_NONE,
            "reason": "Verified foreign net buy/sell data is not available.",
        }
    else:
        classes = (
            sorted(observations["investor_class"].dropna().astype(str).unique())
            if "investor_class" in observations.columns else []
        )
        has_foreign = "foreign" in classes
        actual = {
            "status": VERIFIED,
            "basis": BASIS_OBSERVED,
            "rows": int(len(observations)),
            "investor_classes": classes,
            "tickers": int(observations["ticker"].dropna().nunique())
            if "ticker" in observations.columns else 0,
            "dates": int(observations["date"].nunique())
            if "date" in observations.columns else 0,
            "sources": sorted(observations["source_id"].dropna().astype(str).unique())
            if "source_id" in observations.columns else [],
        }
        foreign = {
            "status": VERIFIED if has_foreign else UNAVAILABLE,
            "basis": BASIS_OBSERVED if has_foreign else BASIS_NONE,
            "reason": None if has_foreign else "No foreign-class rows present.",
        }

    derived = {
        "status": UNAVAILABLE,
        "basis": BASIS_NONE,
        "reason": "No derived market-activity table is computed in this build.",
    }
    if price_panel is not None and not price_panel.empty:
        derived = {
            "status": PROXY,
            "basis": BASIS_PROXY,
            "label": "price_volume_activity",
            "reason": (
                "Turnover/volume activity from prices is a DERIVED proxy. It is "
                "NOT investor money flow and must not be labelled net foreign "
                "buy/sell."
            ),
            "rows": int(len(price_panel)),
        }

    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "actual_transaction_data": actual,
        "verified_foreign_flow": foreign,
        "derived_market_activity": derived,
        "proxy_signals": {
            "status": PROXY if derived["status"] == PROXY else UNAVAILABLE,
            "label": "estimated/proxy only" if derived["status"] == PROXY else None,
            "rule": (
                "Price/volume-derived metrics are never described as actual "
                "investor or broker money flows."
            ),
        },
        "notes": [
            "Exchange transactions have both buyers and sellers; net flow is an "
            "aggregation, not proof of investor identity or motive.",
            "Broker codes identify intermediaries, not beneficial owners.",
        ],
    }


# ---------------------------------------------------------------------------
# Macro
# ---------------------------------------------------------------------------

def build_macro_readiness(
    observations: Optional[pd.DataFrame] = None,
    provider_status: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Report indicator availability, frequency and provenance."""
    from ml.macro.schemas import MACRO_CATALOG

    observations = observations if observations is not None else pd.DataFrame()

    indicators: List[Dict[str, Any]] = []
    for item in MACRO_CATALOG:
        code = item["code"]
        subset = (
            observations[observations["indicator"].astype(str).str.upper() == code]
            if not observations.empty and "indicator" in observations.columns
            else observations.iloc[0:0]
        )
        if subset is None or subset.empty:
            indicators.append({
                "indicator": code,
                "label": item["label"],
                "status": UNAVAILABLE,
                "basis": BASIS_NONE,
                "unit": item["unit"],
                "currency": item["currency"],
                "rows": 0,
            })
            continue
        first = second = None
        if "date" in subset.columns:
            dates = pd.to_datetime(subset["date"], errors="coerce").dropna()
            if not dates.empty:
                first = dates.min().date().isoformat()
                second = dates.max().date().isoformat()
        indicators.append({
            "indicator": code,
            "label": item["label"],
            "status": VERIFIED,
            "basis": BASIS_OBSERVED,
            "unit": item["unit"],
            "currency": item["currency"],
            "rows": int(len(subset)),
            "first_date": first,
            "last_date": second,
        })

    available = [item["indicator"] for item in indicators if item["status"] == VERIFIED]
    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": VERIFIED if available else UNAVAILABLE,
        "available_indicators": available,
        "indicators": indicators,
        "providers": provider_status or [],
        "notes": [
            "World Bank annual series are context only, not a daily signal.",
            "Bank Indonesia, BPS and FRED were not reachable without a "
            "credential/connection this sprint.",
            "No FX conversion or commodity proxy is invented.",
        ],
    }


def render_markdown(payload: Dict[str, Any]) -> str:
    fundamentals = payload["fundamentals"]
    flow = payload["capital_flow"]
    macro = payload["macro"]
    lines = [
        "# FinSentiMind — Fundamental, Flow and Macro Readiness",
        "",
        f"**Generated:** {payload['generated_at']}",
        "",
        "## Fundamentals",
        "",
        f"- **Status:** {fundamentals['status']}",
        f"- **Rows:** {fundamentals['rows']}",
        "",
        "| Line item | Status | Basis | Observations |",
        "|---|---|---|---:|",
    ]
    for name, info in fundamentals["fields"].items():
        lines.append(
            f"| {name} | {info['status']} | {info['basis']} | "
            f"{info['observations']} |"
        )

    lines.extend([
        "",
        "## Capital flow",
        "",
        f"- **Actual transaction data:** {flow['actual_transaction_data']['status']}",
        f"- **Verified foreign flow:** {flow['verified_foreign_flow']['status']}",
        f"- **Derived market activity:** {flow['derived_market_activity']['status']}",
        "",
        "> Price/volume-derived metrics are labelled PROXY, never actual "
        "investor money flow.",
        "",
        "## Macro",
        "",
        f"- **Status:** {macro['status']}",
        "",
        "| Indicator | Status | Unit | Rows |",
        "|---|---|---|---:|",
    ])
    for item in macro["indicators"]:
        lines.append(
            f"| {item['indicator']} | {item['status']} | {item['unit']} | "
            f"{item['rows']} |"
        )
    lines.append("")
    return "\n".join(lines)
