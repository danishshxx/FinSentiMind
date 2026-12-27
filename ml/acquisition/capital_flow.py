"""Capital-flow source-quality classification (TASK 123 §8).

This module adds no provider. It makes the distinction between four tiers
auditable and impossible to blur:

1. actual broker transactions        -> ``ACTUAL_BROKER``
2. verified foreign net buy/sell     -> ``ACTUAL_FOREIGN``
3. exchange-reported investor flows  -> ``EXCHANGE_REPORTED``
4. derived price/volume proxies      -> ``DERIVED_PROXY``

Only tiers 1-3 may ever be described as investor money flow. A derived proxy is
labelled as such and its ``describes_money_flow`` flag is always ``False``.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Optional

import pandas as pd

TIER_ACTUAL_BROKER = "ACTUAL_BROKER"
TIER_ACTUAL_FOREIGN = "ACTUAL_FOREIGN"
TIER_EXCHANGE_REPORTED = "EXCHANGE_REPORTED"
TIER_DERIVED_PROXY = "DERIVED_PROXY"
TIER_UNAVAILABLE = "UNAVAILABLE"

ALL_TIERS = (
    TIER_ACTUAL_BROKER,
    TIER_ACTUAL_FOREIGN,
    TIER_EXCHANGE_REPORTED,
    TIER_DERIVED_PROXY,
    TIER_UNAVAILABLE,
)

# Tiers that genuinely describe investor money flow.
MONEY_FLOW_TIERS = {TIER_ACTUAL_BROKER, TIER_ACTUAL_FOREIGN, TIER_EXCHANGE_REPORTED}


def describe_tier(tier: str) -> Dict[str, Any]:
    if tier not in ALL_TIERS:
        raise ValueError(f"unknown capital-flow tier: {tier!r}")
    return {
        "tier": tier,
        "describes_money_flow": tier in MONEY_FLOW_TIERS,
        "label": {
            TIER_ACTUAL_BROKER: "actual broker transaction data",
            TIER_ACTUAL_FOREIGN: "verified foreign investor net buy/sell",
            TIER_EXCHANGE_REPORTED: "exchange-reported investor flows",
            TIER_DERIVED_PROXY: "derived price/volume activity proxy",
            TIER_UNAVAILABLE: "no verified source available",
        }[tier],
    }


def classify_observation_source(source_id: Optional[str]) -> str:
    """Map a stored ``source_id`` to a provenance tier."""
    if not source_id:
        return TIER_UNAVAILABLE
    value = str(source_id).lower()
    if "foreign" in value:
        return TIER_ACTUAL_FOREIGN
    if "broker" in value:
        return TIER_ACTUAL_BROKER
    if "idx" in value or "exchange" in value:
        return TIER_EXCHANGE_REPORTED
    if "manual" in value or "verified" in value:
        # A verified owner import is treated as actual until it declares a proxy.
        return TIER_ACTUAL_BROKER
    return TIER_UNAVAILABLE


def build_capital_flow_quality(
    observations: Optional[pd.DataFrame] = None,
    price_panel: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Report the capital-flow source quality without inventing data."""
    observations = observations if observations is not None else pd.DataFrame()

    if observations.empty:
        actual = {
            "tier": TIER_UNAVAILABLE,
            "describes_money_flow": False,
            "reason": (
                "No licensed broker/foreign-flow source is reachable and no "
                "verified manual import is installed."
            ),
            "rows": 0,
        }
    else:
        tier = classify_observation_source(
            observations["source_id"].iloc[0] if "source_id" in observations.columns else None
        )
        actual = {
            **describe_tier(tier),
            "rows": int(len(observations)),
            "tickers": int(observations["ticker"].dropna().nunique())
            if "ticker" in observations.columns else 0,
        }

    proxy: Dict[str, Any] = {
        "tier": TIER_DERIVED_PROXY,
        "describes_money_flow": False,
        "available": price_panel is not None and not price_panel.empty,
        "label": describe_tier(TIER_DERIVED_PROXY)["label"],
        "rule": (
            "Price/volume-derived activity is a proxy. It is never labelled net "
            "foreign buy/sell or investor money flow."
        ),
    }

    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "actual_flow": actual,
        "derived_proxy": proxy,
        "tiers": [describe_tier(tier) for tier in ALL_TIERS],
        "notes": [
            "Exchange transactions have both buyers and sellers; net flow is an "
            "aggregation, not proof of investor identity or motive.",
            "Broker codes identify intermediaries, not beneficial owners.",
        ],
    }
