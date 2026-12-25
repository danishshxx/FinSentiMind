"""Build a full-universe instrument master from the official IDX reference.

The reference produced by TASK 124 (``ml/readiness/reference/
idx_universe_official.json``) contains every listed instrument with its
official company name, sector and listing date where available. This module
converts it into the schema consumed by :class:`ml.metadata.master.InstrumentMaster`
so the API can describe every ticker in a multi-hundred-ticker generation.

Missing values stay ``None`` and are marked with the ``unavailable`` provenance
source. Nothing is invented.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core.logging import get_logger

logger = get_logger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REFERENCE = (
    _PROJECT_ROOT / "ml" / "readiness" / "reference" / "idx_universe_official.json"
)
DEFAULT_OUTPUT = (
    _PROJECT_ROOT / "ml" / "metadata" / "idx_universe_instruments.json"
)

SCHEMA_VERSION = 1
METADATA_VERSION = "idx-universe-2026-11-29-v1"
SOURCE_IDS = (
    "idx.id_company_profile",
    "ksei_registered_shares",
    "unavailable",
)


def _sources_payload() -> List[Dict[str, Any]]:
    return [
        {
            "id": "idx.id_company_profile",
            "name": "IDX official listed-company profiles",
            "location": "https://www.idx.co.id",
        },
        {
            "id": "ksei_registered_shares",
            "name": "KSEI registered shares",
            "location": "https://www.ksei.co.id",
        },
        {
            "id": "unavailable",
            "name": "Field not available from a verified source",
        },
    ]


def _instrument(item: Dict[str, Any], updated_at: str) -> Dict[str, Any]:
    ticker = str(item.get("ticker", "")).strip().upper()
    company_name = item.get("name") or None
    sector = item.get("sector") or None
    subsector = item.get("sub_sector") or None
    listing_date = item.get("listing_date") or None
    # A KSEI-only record has no IDX profile; keep the metadata honest.
    has_idx_profile = "idx.id_company_profile" in (item.get("sources") or [])

    provenance: Dict[str, str] = {"ticker": "idx.id_company_profile"}
    provenance["exchange"] = "idx.id_company_profile"
    provenance["listing_status"] = "ksei_registered_shares"

    if company_name:
        provenance["company_name"] = (
            "idx.id_company_profile" if has_idx_profile else "ksei_registered_shares"
        )
    else:
        provenance["company_name"] = "unavailable"

    if sector:
        provenance["sector"] = "idx.id_company_profile"
    else:
        provenance["sector"] = "unavailable"

    if subsector:
        provenance["subsector"] = "idx.id_company_profile"
    else:
        provenance["subsector"] = "unavailable"

    if listing_date:
        provenance["listing_date"] = "idx.id_company_profile"
    else:
        provenance["listing_date"] = "unavailable"

    return {
        "ticker": ticker,
        "exchange": "IDX",
        "company_name": company_name,
        "sector": sector,
        "subsector": subsector,
        "listing_status": "active",
        "listing_date": listing_date,
        "previous_tickers": list(item.get("previous_tickers") or []),
        "successor_ticker": item.get("successor_ticker") or None,
        "provenance": provenance,
        "notes": None,
    }


def build_universe_master(
    reference_path: Path = DEFAULT_REFERENCE,
    updated_at: Optional[str] = None,
    version: str = METADATA_VERSION,
) -> Dict[str, Any]:
    payload = json.loads(Path(reference_path).read_text(encoding="utf-8"))
    items = payload.get("instruments") or []
    if not items:
        raise ValueError(f"Reference has no instruments: {reference_path}")

    updated_at = updated_at or str(
        payload.get("generated_at") or datetime.now(timezone.utc).isoformat()
    )
    instruments = [_instrument(item, updated_at) for item in items]
    # Deterministic order regardless of reference ordering.
    instruments.sort(key=lambda row: row["ticker"])

    seeded = [row for row in instruments if row["ticker"]]
    duplicates = len(seeded) - len({row["ticker"] for row in seeded})
    if duplicates:
        raise ValueError(f"Reference contains {duplicates} duplicate ticker(s)")

    return {
        "schema_version": SCHEMA_VERSION,
        "metadata_version": version,
        "effective_from": "2024-10-07",
        "updated_at": updated_at,
        "sources": _sources_payload(),
        "revisions": [
            {
                "version": version,
                "updated_at": updated_at,
                "note": (
                    "Full-universe master derived from the TASK 124 official "
                    "IDX/KSEI reference. Missing fields stay unavailable."
                ),
            }
        ],
        "instruments": instruments,
    }


def save_universe_master(
    master: Dict[str, Any], output: Path = DEFAULT_OUTPUT
) -> Path:
    from ml.metadata.master import InstrumentMaster

    # Fail fast on schema violations before writing anything.
    InstrumentMaster.from_dict(master).validate()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(master, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    logger.info("Saved full-universe master (%d instruments) to %s",
                len(master["instruments"]), output)
    return output


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the full-universe instrument master from the official reference."
    )
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    master = build_universe_master(reference_path=args.reference)
    path = save_universe_master(master, args.output)
    print(json.dumps({
        "instruments": len(master["instruments"]),
        "metadata_version": master["metadata_version"],
        "output": str(path),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
