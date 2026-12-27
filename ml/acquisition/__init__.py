"""Local-only data acquisition (TASK 123).

This package builds FinSentiMind datasets from free public providers without any
external database write and without any paid credential:

- ``eod``          yfinance EOD OHLCV with explicit adjustment settings
- ``instruments``  auditable IDX instrument master with explicit classification
- ``prices``       local ``prices_clean`` build (calendar quarantine, conflicts)
- ``news``         local RSS ingestion, alias mapping and sentiment
- ``macro``        World Bank Open Data ingestion
- ``capital_flow`` source-quality classification (actual vs proxy)
- ``generation``   staging build, validation gates and atomic publication

Nothing here writes to Supabase. Providers that are unreachable are reported,
never replaced with fabricated values.
"""

from ml.acquisition.eod import (
    EODConfig,
    EODProviderError,
    acquire_eod,
)

__all__ = ["EODConfig", "EODProviderError", "acquire_eod"]
