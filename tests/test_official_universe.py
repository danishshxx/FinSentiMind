"""Official IDX/KSEI universe acquisition tests (TASK 124 Milestone A). Offline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ml.acquisition.official_universe import (
    OfficialInstrument,
    OfficialUniverseError,
    parse_idx_profiles,
    parse_ksei_shares,
    reconcile,
    _literal,
    _split_top_level,
    _resolve,
)


# ---------------------------------------------------------------------------
# Fixtures that mimic the real page structure
# ---------------------------------------------------------------------------

def _nuxt_payload(records: list[dict], arg_map: dict[str, str]) -> str:
    """Build a minimal Nuxt payload: fn(a,b,...){...}(args...).

    ``arg_map`` preserves insertion order so the argv tuple aligns 1:1 with the
    function parameter names.
    """
    body_records = []
    for rec in records:
        body_records.append(
            '{{Alamat:"x",KodeEmiten:"{t}",NamaEmiten:"{n}",'
            'PapanPencatatan:{b},Sektor:{s},SubSektor:{ss},'
            'TanggalPencatatan:"{d}",Status:c}}'.format(
                t=rec["ticker"], n=rec["name"], b=rec["board_ref"],
                s=rec["sector_ref"], ss=rec["sub_ref"], d=rec["date"],
            )
        )
    array = "[" + ",".join(body_records) + "]"
    names = list(arg_map.keys())

    def to_arg(value: str) -> str:
        if value.isdigit():
            return value
        if value in ("null", "true", "false"):
            return value
        return f'"{value}"'

    args = ",".join(to_arg(v) for v in arg_map.values())
    return (
        f"(function({','.join(names)}){{"
        f'return {{data:{array},other:1}}'
        f"}})({args})"
    )


def _wrap_nuxt(payload: str) -> str:
    return f"<html><script>window.__NUXT__={payload};</script></html>"


def test_parse_idx_profiles_extracts_official_fields():
    arg_map = {"a": "x", "b": "y", "c": "0", "h": "Utama", "y": "Energi",
               "z": "Minyak, Gas & Batu Bara"}
    payload = _nuxt_payload([
        {"ticker": "AADI", "name": "PT Adaro Andalan Indonesia Tbk",
         "board_ref": "h", "sector_ref": "y", "sub_ref": "z",
         "date": "2024-12-05T00:00:00"},
        {"ticker": "AALI", "name": "Astra Agro Lestari Tbk",
         "board_ref": "h", "sector_ref": "y", "sub_ref": "z",
         "date": "1997-12-09T00:00:00"},
    ], arg_map)
    instruments = parse_idx_profiles(_wrap_nuxt(payload))
    assert len(instruments) == 2
    by_ticker = {i.ticker: i for i in instruments}
    assert by_ticker["AADI"].name == "PT Adaro Andalan Indonesia Tbk"
    assert by_ticker["AADI"].listing_date == "2024-12-05"
    assert by_ticker["AADI"].sector == "Energi"
    assert by_ticker["AADI"].sub_sector == "Minyak, Gas & Batu Bara"
    assert by_ticker["AADI"].board == "Utama"


def test_parse_idx_profiles_requires_payload():
    with pytest.raises(OfficialUniverseError):
        parse_idx_profiles("<html>no payload</html>")


def test_parse_idx_profiles_rejects_empty():
    payload = _nuxt_payload([], {"h": "Utama"})
    with pytest.raises(OfficialUniverseError):
        parse_idx_profiles(_wrap_nuxt(payload))


def test_parse_ksei_shares_extracts_registrar():
    html = """
    <html><body><table>
    <tr><th>No.</th><th>Kode</th><th>Deskripsi</th><th>Biro Administrasi Efek</th><th>Nominal</th></tr>
    <tr><td>1</td><td>AADI</td><td>ADARO ANDALAN INDONESIA Tbk</td><td>DAEN1 - DATINDO, PT</td><td>3,125</td></tr>
    <tr><td>2</td><td>AALI</td><td>ASTRA AGRO LESTARI Tbk</td><td>RISR1 - RAYA, PT</td><td>500</td></tr>
    </table></body></html>
    """
    instruments = parse_ksei_shares(html)
    by_ticker = {i.ticker: i for i in instruments}
    assert set(by_ticker) == {"AADI", "AALI"}
    assert by_ticker["AADI"].share_registrar == "DAEN1 - DATINDO, PT"


def test_parse_ksei_shares_rejects_empty_table():
    with pytest.raises(OfficialUniverseError):
        parse_ksei_shares("<html><table></table></html>")


def test_reconcile_merges_and_reports_discrepancies():
    idx = [
        OfficialInstrument("AADI", name="Adaro", listing_date="2024-12-05",
                           sector="Energi", sub_sector="Minyak", board="Utama",
                           sources=["idx.id_company_profile"]),
        OfficialInstrument("AMAN", name="Aman", listing_date="2025-01-01",
                           sector="Keuangan", board="Utama",
                           sources=["idx.id_company_profile"]),
    ]
    ksei = [
        OfficialInstrument("AADI", name="ADARO Tbk",
                           share_registrar="DAEN1",
                           sources=["ksei_registered_shares"]),
        OfficialInstrument("DELX", name="Delisted Co", share_registrar="RISR1",
                           sources=["ksei_registered_shares"]),
    ]
    report = reconcile(idx, ksei, tracked_tickers=["AADI", "MISSING"])
    counts = report["counts"]
    assert counts["official_identified"] == 3  # AADI, AMAN, DELX
    assert counts["idx_profile_listed"] == 2
    assert counts["ksei_registered"] == 2
    assert counts["in_both"] == 1
    assert counts["idx_only"] == 1
    assert counts["ksei_only"] == 1
    assert "AMAN" in report["idx_only_tickers"]
    assert "DELX" in report["ksei_only_tickers"]
    # idx.id wins the name when both present
    aadi = next(i for i in report["instruments"] if i["ticker"] == "AADI")
    assert aadi["name"] == "Adaro"
    assert aadi["share_registrar"] == "DAEN1"
    assert set(aadi["sources"]) == {"idx.id_company_profile",
                                    "ksei_registered_shares"}
    # tracked reconciliation
    assert report["counts"]["tracked_in_idx"] == 1
    assert report["tracked_missing_from_idx"] == ["MISSING"]


def test_reconcile_ksei_only_has_no_listing_date():
    idx = []
    ksei = [OfficialInstrument("DELX", name="Delisted", sources=["ksei"])]
    report = reconcile(idx, ksei)
    item = report["instruments"][0]
    # A KSEI-only code must never be given a fabricated listing date/sector.
    assert item["listing_date"] is None
    assert item["sector"] is None


def test_literal_parsing_and_resolution():
    assert _literal('"Energi"') == "Energi"
    assert _literal("0") == 0
    assert _literal("!0") is True
    assert _literal("null") is None
    assert _resolve("h", {"h": "Utama"}) == "Utama"
    assert _resolve("z", {"z": "y", "y": "Energi"}) == "Energi"


def test_split_top_level_handles_nested_and_strings():
    parts = _split_top_level('"a,b",0,[1,2],{"x":1}')
    assert parts == ['"a,b"', "0", "[1,2]", '{"x":1}']


def test_tracked_snapshot_is_present_and_attributed():
    path = Path("ml/readiness/reference/idx_universe_official.json")
    assert path.is_file(), "official universe snapshot must be committed"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["counts"]["idx_profile_listed"] >= 900
    assert payload["counts"]["ksei_registered"] >= 900
    assert payload["sources"]["idx_profile"]["url"].startswith("https://www.idx.id/")
    assert len(payload["instruments"]) == payload["counts"]["official_identified"]
    aadi = next(i for i in payload["instruments"] if i["ticker"] == "AADI")
    assert aadi["listing_date"] == "2024-12-05"
    assert aadi["sector"] == "Energi"
