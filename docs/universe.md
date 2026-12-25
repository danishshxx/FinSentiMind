# FinSentiMind — Ticker Universe

## Current Snapshot

| Field | Value |
|---|---|
| **Index** | IDX30 |
| **Snapshot date** | 2026-08-03 |
| **Ticker count** | 30 |
| **Rebalance cadence** | Quarterly (Feb, May, Aug, Nov) |
| **Purpose** | Phase 1 static universe for dataset building |

## Constituents

| Ticker | Sector | Primary Aliases |
|---|---|---|
| AADI | Energy | AADI |
| ADMR | Energy | ADMR, Alamtri Minerals |
| ADRO | Energy | ADRO, Adaro, Alamtri Resources |
| AMRT | Consumer | AMRT, Alfamart |
| ANTM | Mining | ANTM, Aneka Tambang, Antam |
| ASII | Industrials | ASII, Astra International |
| BBCA | Banking | BBCA, BCA, Bank Central Asia |
| BBNI | Banking | BBNI, BNI, Bank Negara Indonesia |
| BBRI | Banking | BBRI, BRI, Bank Rakyat Indonesia |
| BMRI | Banking | BMRI, Bank Mandiri |
| BRPT | Materials | BRPT, Barito Pacific |
| BUMI | Energy | BUMI, Bumi Resources |
| CPIN | Consumer | CPIN, Charoen Pokphand |
| DEWA | Energy | DEWA |
| EMTK | Media | EMTK, Elang Mahkota |
| GOTO | Tech | GOTO, GoTo, Gojek Tokopedia |
| ICBP | Consumer | ICBP, Indofood CBP |
| INCO | Mining | INCO, Vale Indonesia |
| INDF | Consumer | INDF, Indofood Sukses Makmur |
| INKP | Materials | INKP, Indah Kiat |
| JPFA | Consumer | JPFA, Japfa Comfeed |
| KLBF | Healthcare | KLBF, Kalbe Farma |
| MBMA | Mining | MBMA, Merdeka Battery |
| MDKA | Mining | MDKA, Merdeka Copper Gold |
| MEDC | Energy | MEDC, Medco Energi |
| PGAS | Energy | PGAS, Perusahaan Gas Negara, PGN |
| PGEO | Energy | PGEO, Pertamina Geothermal |
| TLKM | Telco | TLKM, Telkom Indonesia, Telkomsel |
| UNTR | Industrials | UNTR, United Tractors |
| UNVR | Consumer | UNVR, Unilever Indonesia |

## Policy

- **Frozen for Phase 1.** No mid-experiment universe changes.
- Any change creates a new snapshot (e.g., `universe_2026-11-05.md`) and a
  corresponding `UNIVERSE_SNAPSHOT_DATE` bump in code.
- Snapshot metadata is embedded in every dataset artifact (Phase 1+).

## Source

IDX official index constituents — https://www.idx.co.id/en/market-data/indices/stock-index/

## Future Expansion

| Phase | Universe | Rationale |
|---|---|---|
| Phase 1 (now) | IDX30 (30) | Correctness first |
| Phase 3+ | LQ45 (45) | Broader coverage after pipeline stable |
| Phase 4+ | All-IDX liquid | Full scale |

## Notes

- The `WATCH_TICKERS` constant in `app/core/aliases.py` is the single source
  of truth for code.
- `IDX30_TICKERS` and `LQ45_TICKERS` are defined there; `WATCH_TICKERS`
  points to the active universe.
- Tickers with weak/unstable aliases (e.g., BUMI) should be flagged during
  news-matching quality review (Phase 3).

## Data-platform expansion (2026-11-16)

The data platform now maintains an auditable inventory and coverage matrix in
`ml/universe/`:

- Documented scope: **IDXL45_DOCUMENTED** (IDX30 + 15 LQ45 names = 45 tickers).
- Official all-IDX securities endpoint: **HTTP 403**; the inventory records
  `complete: false` and never claims full exchange coverage.
- yfinance EOD ingestion returned 45/45 tickers and 22,593 rows through
  2026-11-16. Coverage is measured per instrument from its first available date.
- The active dataset generation remains scoped to **IDX30**. A broader universe
  is available as local staging, not as a published generation.

Commands:

```bat
venv\Scripts\python -m ml.universe.inventory --output ml\data\universe\instrument_inventory.json
venv\Scripts\python -m ml.universe.refresh --end 2026-11-16
```

## Coverage measurement (TASK 122, 2026-11-28)

The official IDX securities endpoint is still blocked (HTTP 403). Universe
coverage is therefore measured against a public reference and reported honestly:

| Metric | Value |
|---|---|
| Reference (Indonesian Wikipedia, CC BY-SA) | 941 instruments |
| Documented scope (IDXL45) | 45 |
| Covered in reference | 44 (4.68%) |
| Documented ticker absent from reference | `AADI` |
| Inventory `complete` | false |

The reference is a measurement aid, **not an exchange decree**. Coverage
against the full exchange remains unresolved by design until the official list
is retrievable.

```bat
venv\Scripts\python -m ml.readiness.universe_reference
```

See `docs/DATA_SOURCE_READINESS.md` for the full readiness report.

## Instrument master (TASK 123)

`ml/acquisition/instruments.py` builds a tracked instrument master
(`ml/data/universe/instrument_master.json`) with explicit classification:

- `instrument_type` is `equity` / `etf` / `warrant` / `bond` / `right` / `reit`
  / `unknown`, derived only from name/board evidence. A validator rejects an
  ETF/warrant/bond/right/REIT name that is labelled `equity`.
- Every record carries `instrument_id`, ticker, listing status, source
  provenance, verification status and `last_verified_at`.
- Completeness stays `false`: the official IDX securities endpoint is HTTP 403.

Result on the 45 tracked names: 40 `equity`, 5 `unknown` (reference name lacked
the `Tbk.` marker), 44 metadata-verified, 1 (`AADI`) documented without
reference metadata. No metadata is invented.

```bat
venv\Scripts\python -m ml.acquisition.instruments
```