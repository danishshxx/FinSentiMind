# FinSentiMind — Local Data Acquisition & Activation (TASK 123)

Status: **local EOD acquisition is implemented, tested, and published as the
active generation. No Supabase write, no paid credential, no deployment.**

This document explains how to re-acquire and republish the dataset from free
public providers, and what is honestly available versus unavailable.

## 1. Why a separate acquisition path

The TASK 107 refresh workflow ingests prices through **Supabase**
(`harga_saham`) and writes back to it. TASK 123 forbids Supabase writes, and in
this environment Supabase is **unreachable** (DNS `getaddrinfo failed`). A
local-only path was therefore built under `ml/acquisition/` that never touches
Supabase.

| Concern | Module |
|---|---|
| EOD acquisition (yfinance) | `ml/acquisition/eod.py` |
| Instrument master + classification | `ml/acquisition/instruments.py` |
| Clean price build (closure quarantine, conflicts) | `ml/acquisition/prices.py` |
| News acquisition + sentiment | `ml/acquisition/news.py` |
| Macro (World Bank) | `ml/acquisition/macro.py` |
| Capital-flow source quality | `ml/acquisition/capital_flow.py` |
| Build + gates + publication | `ml/acquisition/generation.py` |

## 2. Acquisition policy

- **One Python command** runs the whole pipeline into staging and publishes only
  after every gate passes.
- Prices are **unadjusted** (`auto_adjust=False`); adjusted close is kept in a
  separate `adj_close` column and never mixed into OHLC.
- Incremental updates use a **bounded overlap window** (default 5 days).
- A conflicting overlapping bar is **preserved as the original** by default; the
  difference is recorded in the acquisition report. Use `--accept-corrections`
  only with an audit decision.
- Zero-volume bars on verified sessions are **legitimate observations**, counted
  separately from missing bars.
- Sessions are validated against the authoritative IDX calendar
  (`IDX-2024-2026-v2`), never against the provider's own symbol list.

## 3. Runbook

```bat
venv\Scripts\python -m ml.acquisition.generation ^
  --run-id task123_idx30_20261129 ^
  --rate-limit 0.6 --start 2024-10-07
```

Useful flags:

| Flag | Effect |
|---|---|
| `--no-publish` | Build and validate into staging, do not switch `active.json` |
| `--no-news` | Skip RSS acquisition |
| `--no-macro` | Skip World Bank ingestion |
| `--accept-corrections` | Overwrite conflicting prior bars (audited) |
| `--freshness-days` | Freshness threshold for validation (default 7) |

Verify the active generation and rollback:

```bat
venv\Scripts\python -c "from ml.preprocessing.dataset_store import resolve_active_dataset; a=resolve_active_dataset(r'ml/data', verify_hashes=True); print(a.run_id, a.active_dir)"

venv\Scripts\python -m ml.preprocessing.refresh_pipeline --rollback idx30_calendar_v2_20261116
```

Nothing is ever deleted: previous generations, failed staging directories and
historical Parquet files are preserved.

## 4. Gates before publication

1. Instrument master validates (schema, types, no mislabelled equity).
2. EOD acquisition returns at least one usable ticker.
3. Clean prices are non-empty; no mixed price basis.
4. Quality gate reports zero ERROR.
5. Base dataset builds and passes TASK 106 validation (zero FAIL).
6. Generation acceptance audit passes (calendar version, no closure/weekend
   rows, row/ticker reconciliation, null semantics).
7. `provenance.json` records the calendar version, data date and checksums.

Any failure keeps `active.json` untouched, preserves staging, writes a report
and returns a non-zero exit code.

## 5. Actual result (2026-11-29 run)

| Field | Value |
|---|---|
| Active generation | `task123_idx30_v2_20261129` |
| Data as of | **2026-11-27** |
| Rows | 15,318 |
| Tickers | 30 (IDX30) |
| Sessions | 512 |
| Price range | 2024-10-07 → 2026-11-27 |
| Provider | yfinance (30/30 ok, 0 failed) |
| Adjusted prices | false (unadjusted) |
| Validation | 37 PASS / 1 WARN / 0 FAIL |
| Generation audit | PASS |

Previous generation `idx30_calendar_v2_20261116` ended 2026-11-13 (16 days
stale). The EOD dataset now reads as **VERIFIED**, age 2 days.

## 6. Coverage by dataset

| Dataset | Status | Note |
|---|---|---|
| EOD OHLCV | VERIFIED | yfinance, unadjusted, latest 2026-11-27 |
| Price fields | VERIFIED | OHLCV + return_1d complete |
| Universe | PARTIAL | 45 documented vs ~941 public reference; official list 403 |
| Corporate actions | PARTIAL | Provider dividends/splits only |
| Fundamentals | UNAVAILABLE | IDX issuer reports return HTTP 403 |
| News | PARTIAL | 370 RSS articles, 10 alias-mapped |
| Sentiment | PARTIAL | 8 matched rows (carried forward from verified prior run) |
| Capital flow | UNAVAILABLE | No licensed/verified source |
| Capital flow proxy | PROXY | Price/volume activity, never called money flow |
| Macro | UNAVAILABLE / VERIFIED | World Bank annual series available as context |

## 7. Fundamentals and macro facts

- **Fundamentals**: IDX financial reports return HTTP 403 from this environment.
  No dataset is installed and the module stays `UNAVAILABLE`. Values are never
  fabricated and missing items are never written as zero.
- **Macro**: World Bank Open Data is the only credential-free provider reachable
  (190 annual observations across GDP growth, CPI and GDP in USD). Annual data is
  **context only**, not a daily signal. Bank Indonesia, BPS and FRED were not
  reachable without a key/connection this sprint.

## 8. News and sentiment

- RSS feeds are fetched locally; articles are deduplicated by content hash.
- An article receives a ticker only when an alias matches in its title;
  unmatched articles are retained as `UNMATCHED_NO_TICKER` with a reason.
- Sentiment is scored only for mapped articles; unmapped articles never receive a
  fabricated neutral score.
- Articles scraped after the last verified session cannot map backwards
  (no-look-ahead). The 8 verified prior sentiment observations are carried
  forward only when their `(ticker, trading_date)` still exists as a price
  session; the source generation is recorded in the build metrics.

## 9. Known limitations

- Official IDX universe and financial-statement endpoints remain HTTP 403.
- yfinance is best-effort and revises history; it is not a point-in-time archive.
- News mapping is conservative, so sentiment coverage stays low.
- Capital flow actual data remains unavailable; only a labelled proxy exists.
- Macro is annual context only.
