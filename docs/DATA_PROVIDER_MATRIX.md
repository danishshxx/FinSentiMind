# FinSentiMind — Data Provider Matrix

Status values mean: **VERIFIED** (accessed and checked in this sprint),
**DOCUMENTED** (present in code, not re-exercised), **UNAVAILABLE** (no licensed
or retrievable source), **BLOCKED** (source refused access).

| Provider | Data | Access | Status | Evidence / notes |
|---|---|---|---|---|
| Supabase `harga_saham` | EOD OHLCV | Read-only SELECT | VERIFIED (read) | 15,155 raw rows audited; 30 tickers. No writes performed. |
| Supabase `berita_saham` | News | Read-only SELECT | DOCUMENTED | Used by existing sentiment pipeline. Not mutated. |
| yfinance `.JK` | EOD OHLCV + adj close + actions | Free, unauthenticated | VERIFIED | 45/45 documented tickers returned 22,593 rows through 2026-11-16. |
| IDX official securities list | Full instrument universe | Official endpoint | BLOCKED | `GetSecuritiesStock` returned HTTP 403 / gateway timeout. Inventory completeness recorded as false. |
| IDX official holiday calendar | Exchange closures | Official decrees | VERIFIED (documented) | `IDX-2024-2026-v2` with per-closure provenance. 2024 announcement identifier not archived. |
| RSS news | News | Public feeds | DOCUMENTED | Existing adapters; not re-run in this sprint. |
| Telegram / Stockbit news | News | Project adapters | DOCUMENTED | Respect source terms; no login or paywall bypass. |
| Fundamentals | Statements, actions, dividends | Manual verified import | UNAVAILABLE | No local dataset installed. `ml/fundamentals` is manual-import only. |
| Capital flow | Market + portfolio cash flow | Manual verified import | UNAVAILABLE | No provider licensed; broker identity is never inferable from public aggregates. |
| Macro | USD/IDR, indices, gold | yfinance adapters | DISABLED | Enabled only with `FINSENTIMIND_ENABLE_MACRO_YFINANCE=1` after licensing review. |
| Macro commodities | Coal, nickel, CPO | none | UNAVAILABLE | No speculative symbol mapping is invented. |
| ML research | Model metrics | Local pipeline | VERIFIED (run) | Re-run on the corrected generation; status `NOT_VALIDATED`. |

## Licence and usage boundaries

- Personal research use only. No public redistribution of market data.
- No paid subscription, API-key purchase, or scraping behind authentication.
- yfinance is used at free, public rate limits with batching, retries and delay
  between batches.
- Provider limitations are surfaced as `UNAVAILABLE`, never fabricated.

## Known data gaps

- Full IDX instrument enumeration is blocked by the exchange endpoint.
- Fundamentals, capital flow, and macro history are not installed.
- Sentiment coverage is sparse (8 of 15,018 rows in the active generation).
- yfinance may revise historical rows; re-ingestion is idempotent but not a
  point-in-time archive.

## TASK 122 re-probe (2026-11-28)

Sources were re-probed from the local environment. Results are current facts:

| Source | Result this sprint |
|---|---|
| IDX `GetSecuritiesStock` / `GetStockSummary` / `GetCompanyProfiles` | HTTP 403 |
| IDX `FinancialReport/GetFinancialReport` | HTTP 403 |
| yfinance `.JK` (`BBCA.JK`) | reachable; 9 sessions returned |
| World Bank Open Data (GDP, CPI) | HTTP 200 (lastupdated 2026-11-11) |
| CNBC / Antara RSS, CNBC / Kontan search | HTTP 200 |
| Indonesian Wikipedia listed-companies table | HTTP 200 (~941 instruments) |
| Bank Indonesia JISDOR | connection reset |
| BPS WebAPI | 404 without a registered key |
| FRED API / CSV | HTTP 400 (no key) / RemoteDisconnected |

The community reference is used only to *measure* universe coverage and is
explicitly not authoritative. See `docs/DATA_SOURCE_READINESS.md` and
`python -m ml.readiness.catalog` for the full field-level matrix.

## TASK 123 local acquisition (2026-11-29)

Supabase was **unreachable** (DNS `getaddrinfo failed`) this sprint, so EOD data
was acquired entirely locally from yfinance. No write to Supabase was performed.

| Source | Result this sprint | Status |
|---|---|---|
| yfinance `.JK` (30 IDX30 tickers) | 30/30 ok, unadjusted, through 2026-11-27 | VERIFIED |
| CNBC / Antara RSS | 370 articles fetched, 10 alias-mapped | PARTIAL |
| World Bank Open Data | 190 annual observations (GDP, CPI) | VERIFIED (context) |
| IDX securities / financial reports | HTTP 403 | UNAVAILABLE |
| Bank Indonesia / BPS / FRED | reset / key required / disconnected | UNAVAILABLE |
| Capital-flow providers | no licensed source | UNAVAILABLE (proxy only) |

The active generation `task123_idx30_v2_20261129` holds 15,318 rows / 30
tickers / 512 sessions through 2026-11-27. See
`docs/DATA_ACQUISITION_ACTIVATION.md`.
