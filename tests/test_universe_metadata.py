"""Tests for the full-universe instrument master and universe-wide aliases."""

from __future__ import annotations

from app.core import aliases
from ml.metadata.master import InstrumentMaster
from ml.metadata.universe_master import DEFAULT_REFERENCE, build_universe_master


def test_universe_master_is_schema_valid_and_honest():
    master = build_universe_master(reference_path=DEFAULT_REFERENCE)
    parsed = InstrumentMaster.from_dict(master)
    parsed.validate()

    assert len(parsed.instruments) == 981
    assert parsed.metadata_version.startswith("idx-universe-")
    assert {item.exchange for item in parsed.instruments} == {"IDX"}

    bbca = parsed.get("BBCA")
    assert bbca is not None
    assert bbca.company_name == "PT Bank Central Asia Tbk."
    assert bbca.sector == "Keuangan"
    assert bbca.metadata_status == "complete"

    # KSEI-only instruments must keep missing fields unavailable, not invented.
    atpk = parsed.get("ATPK")
    assert atpk is not None
    assert atpk.sector is None
    assert atpk.listing_date is None
    assert "sector" in atpk.missing_fields


def test_alias_universe_covers_the_full_master():
    assert len(aliases.NEWS_UNIVERSE_TICKERS) >= 900
    assert "BRAU" in aliases.NEWS_UNIVERSE_TICKERS
    assert any(
        alias.lower() == "berau coal energy"
        for alias in aliases.TICKER_ALIASES["BRAU"]
    )


def test_tagging_prefers_uppercase_tickers_over_lowercase_words():
    # "laba" and "naik" are valid tickers; lowercase prose must not match them.
    assert aliases.tag_tickers_in_text("BBCA laba melonjak") == ["BBCA"]
    assert (
        aliases.tag_tickers_in_text(
            "Berau Coal Energy mencetak laba, BBCA ikut naik"
        )
        == ["BBCA", "BRAU"]
    )
