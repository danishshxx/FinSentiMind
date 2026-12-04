# FinSentiMind — Data Source Readiness & Acquisition Foundation (TASK 122)

Status: **audit + measurement foundation. No provider refresh was run, no
generation was published, no Supabase write occurred.**

This document records what free, public, end-of-day sources FinSentiMind can
actually use, what each dataset can honestly claim, and where the gaps are. It
is an engineering inventory, not a legal opinion.

## 1. Status vocabulary

Every dataset gets exactly one status. Only these five are valid:

| Status | Meaning |
|---|---|
| `VERIFIED` | Read from a named source and checked in this sprint |
| `PARTIAL` | Some real coverage exists, but it is incomplete |
| `PROXY` | A derived/estimated signal — never actual investor money flow |
| `UNAVAILABLE` | No verified source; never fabricated |
| `STALE` | Real data exists but is older than the freshness threshold |

Observations, derivations (`derived`) and proxies (`proxy`) are reported in
separate blocks so a proxy can never be misread as an observed fact.

## 2. Source landscape (measured 2026-11-28)

Probes were run once from this environment. Results are facts, not assumptions.

| Category | Best free source | Status | Note |
|---|---|---|---|
| EOD OHLCV | yfinance `.JK` | VERIFIED | 45 tickers, 22,593 rows through 2026-11-16 |
| EOD OHLCV (fallback) | Supabase `harga_saham` (read-only) | VERIFIED | 15,018 canonical rows |
| IDX instrument universe | IDX `GetSecuritiesStock` | UNAVAILABLE | HTTP 403 (re-confirmed) |
| Universe reference | Indonesian Wikipedia listing table | PARTIAL | ~941 instruments, CC BY-SA |
| Corporate actions | yfinance dividends/splits | PARTIAL | Provider-reported only |
| Corporate actions (official) | IDX disclosures | UNAVAILABLE | HTTP 403 |
| Financial statements | IDX `GetFinancialReport` | UNAVAILABLE | HTTP 403 |
| Company fundamentals | Manual verified import | UNAVAILABLE | Nothing installed |
| News | CNBC/Kontan search, CNBC/Antara RSS | VERIFIED | HTTP 200 |
| Sentiment | Existing model pipeline | PARTIAL | 8 matched rows / 15,018 (0.05%) |
| Capital flow | IDX summaries / brokers | UNAVAILABLE | No licensed provider |
| Macro | World Bank Open Data | VERIFIED | Annual; context only |
| Macro (official) | Bank Indonesia, BPS, FRED | UNAVAILABLE | Reset / key required / disconnected |
| Cross-asset | yfinance proxies | UNAVAILABLE | Disabled pending licence review |

Full field-level detail lives in `python -m ml.readiness.catalog` →
`ml/reports/readiness/source_matrix.md`.

## 3. Universe coverage

The official IDX securities list is **still blocked (HTTP 403)** from this
environment — this is a current observation, not a historical assumption.

Coverage is therefore measured against a community-maintained public listing
table (Indonesian Wikipedia, CC BY-SA). That table is explicitly **not an
exchange decree** and is used only to measure coverage.

Measured result:

| Metric | Value |
|---|---|
| Reference instruments | 941 |
| Documented instruments (IDXL45) | 45 |
| Covered in reference | 44 (4.68%) |
| Inventory `complete` | **false** |
| Documented ticker absent from reference | `AADI` |

The 4.68% is honest: the project documents 45 liquid names, not the ~941-name
exchange. Full exchange completeness is explicitly unresolved.

Committed snapshot: `ml/readiness/reference/idx_universe_reference.json`
(ticker-only, attributed, small). Regenerate the full table with
`python -m ml.readiness.universe_reference`.

## 4. EOD provider reliability

Yahoo Finance is treated as a **best-effort** provider, never an authoritative
exchange feed. `ml.readiness.eod_diagnostics` detects, without ever rewriting:

- duplicate `(ticker, trading_date)` keys;
- missing sessions against the verified exchange calendar;
- OHLCV invariant violations;
- provider-reported dividends/splits;
- volume spikes versus a trailing median (never clipped).

Known limitations carried forward from earlier tasks:

- Not point-in-time; history can be revised between runs.
- One audited GOTO volume anomaly (see `docs/DATA_QUALITY_AUDIT.md`); values are
  investigated, not overwritten.

## 5. Fundamental, flow and macro readiness

**Fundamentals / statements.** No dataset is installed. Every required line item
(revenue, gross profit, operating income, net income, total assets, total
liabilities, equity, operating cash flow, free cash flow, EPS, shares
outstanding) is reported `UNAVAILABLE` with zero observations — never zero.
Free cash flow is only derived when CFO and capex are both present.

**Capital flow.** Actual transaction data and verified foreign flow are
`UNAVAILABLE`. Price/volume-derived activity is labelled `PROXY` and is never
described as investor money flow. A proxy block states this rule explicitly.

**Macro.** World Bank annual series are reachable and `VERIFIED` for context,
but too low-frequency to be a daily signal. Bank Indonesia, BPS and FRED were
not usable this sprint (connection reset, API key required, disconnected CSV).
No FX rate or commodity proxy is invented.

## 6. News and sentiment coverage

Measured from local artifacts:

| Metric | Value |
|---|---|
| Articles in latest audit | 38 (26 mapped, 12 pending, 0 quarantined) |
| Mapping success | 68.4% |
| Tickers with articles | 7 |
| Canonical rows with news | 8 / 15,018 (0.05%) |

Published-vs-scraped lag is reported separately. Asia/Jakarta timezone and the
no-look-ahead mapping rule are preserved by the existing alignment pipeline.
NULL sentiment means "no matched article" — never neutral, never zero-filled.

## 7. Data Health integration

`GET /api/data/health` is unchanged (backward compatible).

New: `GET /api/data/readiness` (and `MarketDataRepository.data_readiness()`)
returns per-dataset status plus `observations`, `derived` and `proxies` blocks,
dataset status counts, field completeness, universe coverage, fundamental
coverage, sentiment coverage, capital-flow availability and macro availability.

Current output on the local active generation:

```text
eod_ohlcv          STALE          (latest 2026-11-13; as-of 2026-11-28)
price_fields       VERIFIED
idx_universe       PARTIAL        (45 documented vs 941 reference)
corporate_actions  PARTIAL        (provider-reported only)
fundamentals       UNAVAILABLE
financial_statements UNAVAILABLE
news               PARTIAL        (26/38 mapped)
sentiment          PARTIAL        (0.05% of rows)
capital_flow       UNAVAILABLE
capital_flow_proxy PROXY
macro              UNAVAILABLE
cross_asset        UNAVAILABLE
```

## 8. Commands

```powershell
# Source coverage matrix
python -m ml.readiness.catalog

# Universe reference + coverage (network; writes a local report)
python -m ml.readiness.universe_reference

# News / sentiment coverage
python -m ml.readiness.news_coverage

# Full readiness report (offline; reads local artifacts)
python -m ml.readiness.report
```

## 9. Boundaries preserved in this task

- No full provider refresh was executed.
- No Supabase write, no new generation, no `active.json` change.
- No historical Parquet, staging directory or `.env` was touched.
- No paid dependency, credential or public deployment was introduced.
- `FastAPI` + vanilla JavaScript architecture preserved; APIs additive only.

## 10. What remains honestly missing

- Official IDX securities list (HTTP 403) → full universe completeness.
- Automated IDX financial statements (HTTP 403) → fundamentals at scale.
- Licensed capital-flow / foreign-flow provider.
- A reachable official macro API without a per-user credential.
- Dense news coverage; sentiment remains sparse and is reported as PARTIAL.
- A fresh EOD refresh to move `eod_ohlcv` from STALE back to VERIFIED (owner
  approval required; intentionally not run here).

## 11. TASK 123 outcome (2026-11-29)

The local acquisition path was implemented and executed. Key deltas:

| Field | Before | After |
|---|---|---|
| Latest EOD date | 2026-11-13 | **2026-11-27** |
| `eod_ohlcv` status | STALE | **VERIFIED** |
| Rows | 15,018 | 15,318 |
| Sessions | 502 | 512 |
| Generation | `idx30_calendar_v2_20261116` | `task123_idx30_v2_20261129` |

News was acquired locally from RSS (370 articles, 10 alias-mapped). Macro
(World Bank annual) is now available as context. Fundamentals and capital-flow
actuals remain UNAVAILABLE. See `docs/DATA_ACQUISITION_ACTIVATION.md`.
