"""World Bank Open Data macro ingestion (TASK 123 §7).

World Bank is the only macro provider reachable without a credential in this
environment. Its series are **annual** and revised, so they are recorded as slow
context — never as a daily signal.

Publication timing is explicit: the API exposes a ``lastupdated`` date for the
whole response, which is recorded separately from each observation year. An
observation year is never mistaken for a publication date.
"""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from app.core.logging import get_logger
from ml.preprocessing.dataset_store import write_json_atomic

logger = get_logger(__name__)

WORLD_BANK_URL = "https://api.worldbank.org/v2/country/IDN/indicator/{indicator}"
DEFAULT_OUTPUT = Path("ml/data/acquisition/macro_observations.parquet")

# World Bank indicator -> macro code matching ml.macro.schemas.
INDICATOR_MAP: Dict[str, Dict[str, str]] = {
    "NY.GDP.MKTP.KD.ZG": {
        "code": "IDN_GDP_GROWTH",
        "label": "Indonesia GDP growth (annual %)",
        "unit": "percent",
        "currency": "IDR",
        "frequency": "annual",
    },
    "FP.CPI.TOTL.ZG": {
        "code": "IDN_INFLATION",
        "label": "Indonesia inflation, consumer prices (annual %)",
        "unit": "percent",
        "currency": "IDR",
        "frequency": "annual",
    },
    "NY.GDP.MKTP.CD": {
        "code": "IDN_GDP_USD",
        "label": "Indonesia GDP (current US$)",
        "unit": "USD",
        "currency": "USD",
        "frequency": "annual",
    },
}


@dataclass
class MacroIngestResult:
    observations: pd.DataFrame
    report: Dict[str, Any]


def _fetch_indicator(
    indicator: str, timeout: float, urlopen
) -> Dict[str, Any]:
    url = WORLD_BANK_URL.format(indicator=indicator) + "?format=json&per_page=200"
    request = urllib.request.Request(
        url, headers={"User-Agent": "FinSentiMind-acquisition/1.0 (research)"}
    )
    with urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if not isinstance(payload, list) or len(payload) < 2:
        raise ValueError(f"unexpected World Bank payload for {indicator}")
    return {"metadata": payload[0], "rows": payload[1]}


def ingest_world_bank(
    *,
    indicators: Optional[List[str]] = None,
    timeout: float = 30.0,
    urlopen=None,
) -> MacroIngestResult:
    """Fetch annual indicators and normalize to the macro observation schema."""
    import urllib.request as _urllib

    urlopen = urlopen or _urllib.urlopen
    wanted = indicators or list(INDICATOR_MAP)
    retrieved_at = datetime.now(timezone.utc).isoformat()

    rows: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    for indicator in wanted:
        meta = INDICATOR_MAP.get(indicator)
        if meta is None:
            errors.append({"indicator": indicator, "error": "unsupported_indicator"})
            continue
        try:
            payload = _fetch_indicator(indicator, timeout, urlopen)
        except Exception as exc:
            errors.append({"indicator": indicator, "error": f"{type(exc).__name__}: {exc}"})
            continue
        last_updated = payload["metadata"].get("lastupdated")
        for item in payload["rows"]:
            if item.get("value") is None:
                continue
            try:
                year = int(item["date"])
            except (KeyError, ValueError, TypeError):
                continue
            rows.append({
                "indicator": meta["code"],
                "source_indicator": indicator,
                "observation_year": year,
                "date": f"{year}-12-31",
                "value": float(item["value"]),
                "unit": meta["unit"],
                "currency": meta["currency"],
                "frequency": meta["frequency"],
                "published_at": last_updated,
                "available_at": last_updated,
                "source_id": "world_bank",
                "source_document": indicator,
                "retrieval_timestamp": retrieved_at,
                "revision": 0,
            })

    frame = pd.DataFrame(rows)
    report = {
        "schema_version": 1,
        "generated_at": retrieved_at,
        "provider": "world_bank_open_data",
        "frequency": "annual",
        "indicators": wanted,
        "observations": int(len(frame)),
        "errors": errors,
        "notes": [
            "Annual series: context only, not a daily trading signal.",
            "publication date comes from the API lastupdated field, separately "
            "from the observation year.",
            "Values are revised by the provider; retrieval timestamp is recorded.",
        ],
    }
    return MacroIngestResult(observations=frame, report=report)


def save_macro(frame: pd.DataFrame, report: Dict[str, Any], output: Path = DEFAULT_OUTPUT) -> Path:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not frame.empty:
        frame.to_parquet(output, index=False)
    write_json_atomic(output.with_suffix(".report.json"), report)
    return output


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    from app.core.logging import setup_logging

    parser = argparse.ArgumentParser(description="Ingest World Bank macro series.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args(argv)

    setup_logging()
    result = ingest_world_bank(timeout=args.timeout)
    save_macro(result.observations, result.report, args.output)
    print(json.dumps({
        "observations": int(len(result.observations)),
        "errors": result.report["errors"],
        "output": str(args.output),
    }, indent=2))
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
