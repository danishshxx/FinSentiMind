"""Controlled universe expansion (TASK 124 Milestone B).

Selects which official instruments to acquire EOD history for, in bounded tiers,
and separates two historical layers:

- **Canonical** (verified-calendar): only sessions inside the authoritative IDX
  calendar window. These rows may enter a published generation.
- **Extended archive**: provider history before the verified calendar starts.
  Stored with explicit provenance and ``calendar_status=PROVIDER_OBSERVED_UNVERIFIED``;
  never treated as a verified exchange session and never published as one.

Survivorship bias is disclosed: the current official list is what exists *now*,
so delisted names are underrepresented and early returns favour survivors.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from app.core.aliases import IDX30_TICKERS, LQ45_TICKERS
from app.core.logging import get_logger
from ml.preprocessing.idx_calendar import load_calendar_source

logger = get_logger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_SNAPSHOT = (
    _PROJECT_ROOT / "ml" / "readiness" / "reference" / "idx_universe_official.json"
)

# Verified calendar start from IDX-2024-2026-v2.
VERIFIED_CALENDAR_START = date(2024, 10, 7)
# Provider history start that yfinance actually returns in this environment.
EXTENDED_HISTORY_START = date(2021, 1, 4)

TIER_CORE = "idx30"
TIER_LQ45 = "lq45"
TIER_ACTIVE_LISTED = "active_listed"


@dataclass
class ExpansionPlan:
    universe: List[str]
    tier: str
    excluded_no_sector: List[str] = field(default_factory=list)
    excluded_unknown_board: List[str] = field(default_factory=list)
    verified_calendar_start: str = ""
    extended_history_start: str = ""
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": 1,
            "tier": self.tier,
            "universe_size": len(self.universe),
            "universe": self.universe,
            "excluded_no_sector": len(self.excluded_no_sector),
            "verified_calendar_start": self.verified_calendar_start,
            "extended_history_start": self.extended_history_start,
            "notes": self.notes,
        }


def load_official(snapshot: Path = OFFICIAL_SNAPSHOT) -> List[Dict[str, Any]]:
    if not Path(snapshot).is_file():
        raise FileNotFoundError(
            f"Official universe snapshot missing: {snapshot}. "
            "Run `python -m ml.acquisition.official_universe` first."
        )
    payload = json.loads(Path(snapshot).read_text(encoding="utf-8"))
    return payload.get("instruments", [])


def build_expansion_plan(
    tier: str = TIER_ACTIVE_LISTED,
    *,
    snapshot: Path = OFFICIAL_SNAPSHOT,
    max_instruments: Optional[int] = None,
) -> ExpansionPlan:
    """Choose the acquisition universe for a tier without fabricating listings.

    - ``idx30``         : the 30 core names (unchanged baseline).
    - ``lq45``          : the documented 45 names.
    - ``active_listed`` : every official instrument that has a sector in the
      idx.id profile (i.e. an active exchange listing). KSEI-only codes are
      excluded because KSEI registration is not proof of current listing.
    """
    source = load_calendar_source()
    verified_start = source.effective_from.isoformat()

    if tier == TIER_CORE:
        universe = sorted(set(IDX30_TICKERS))
        return ExpansionPlan(
            universe=universe, tier=tier,
            verified_calendar_start=verified_start,
            extended_history_start=EXTENDED_HISTORY_START.isoformat(),
            notes=["Core IDX30 baseline universe."],
        )
    if tier == TIER_LQ45:
        universe = sorted(set(LQ45_TICKERS))
        return ExpansionPlan(
            universe=universe, tier=tier,
            verified_calendar_start=verified_start,
            extended_history_start=EXTENDED_HISTORY_START.isoformat(),
            notes=["Documented LQ45 universe."],
        )

    instruments = load_official(snapshot)
    # Only genuine equities enter the acquisition universe. Classification is
    # explicit; an instrument without a valid IDX equity sector is excluded.
    from ml.acquisition.instrument_audit import audit_universe

    audit = audit_universe(instruments)
    universe = list(audit["equity_universe"])
    no_sector = [item["ticker"] for item in audit["rejected"]
                 if item["instrument_type"] == "unknown"]
    if max_instruments is not None:
        universe = universe[:max_instruments]

    return ExpansionPlan(
        universe=universe,
        tier=TIER_ACTIVE_LISTED,
        excluded_no_sector=no_sector,
        verified_calendar_start=verified_start,
        extended_history_start=EXTENDED_HISTORY_START.isoformat(),
        notes=[
            f"{audit['equity_count']} verified equities (valid IDX sector, no "
            "non-equity marker).",
            f"{audit['rejected_count']} instrument(s) excluded "
            "(KSEI-only / non-equity / unexpected sector).",
            "Survivorship bias: the current list underrepresents delisted names.",
        ],
    )


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    from app.core.logging import setup_logging

    parser = argparse.ArgumentParser(description="Plan a controlled universe expansion.")
    parser.add_argument("--tier", choices=[TIER_CORE, TIER_LQ45, TIER_ACTIVE_LISTED],
                        default=TIER_ACTIVE_LISTED)
    parser.add_argument("--max", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    setup_logging()
    plan = build_expansion_plan(args.tier, max_instruments=args.max)
    payload = plan.to_dict()
    if args.output:
        from ml.preprocessing.dataset_store import write_json_atomic
        write_json_atomic(Path(args.output), payload)
    print(json.dumps({
        "tier": plan.tier,
        "universe_size": len(plan.universe),
        "verified_calendar_start": plan.verified_calendar_start,
        "extended_history_start": plan.extended_history_start,
        "sample": plan.universe[:10],
    }, indent=2))
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
