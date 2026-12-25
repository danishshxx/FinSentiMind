# Architecture Audit and Migration Plan

**Status:** audit only — no source file has been moved or modified.
**Scope:** `api-project-saham` (FinSentiMind)
**Date:** 2026-11-18

---

## 1. What this document is

An evidence-based assessment of whether FinSentiMind should move to a feature-based
architecture, and if so, how to do it without breaking a working application.

It is deliberately not a recommendation to reorganize anything. The conclusion below is
that most of this codebase should be left exactly as it is.

---

## 2. Current structure (measured)

```
app/
  main.py                 composition root (91 lines)
  api/routes.py           20 routes, 255 lines — the whole HTTP surface
  core/                   config, logging, security middleware, aliases
  models/schemas.py       pydantic models
  services/
    market_data.py        803 lines  — repository + dataset source + errors
    research_suite.py     172 lines  — orchestration facade
    sentiment_service.py  188 lines
    time_alignment.py     167 lines
  scraper/sources/        cnbc, kontan, stockbit, telegram, yahoo
  jobs/                   scheduled refresh runners
  database/supabase_client.py
frontend/app.js           dependency-free SPA
ml/                       capital_flow, fundamentals, macro, portfolio,
                          risk, research, workspace, market, features, data
```

Measured facts used in this audit:

| Fact | Evidence |
|---|---|
| All HTTP routes live in one module | `app/api/routes.py`, 20 `@router.*` decorators |
| No upward dependency into the API layer | only `app/main.py` imports `app.api.routes` |
| Service layer is imported by exactly two modules | `app/main.py`, `app/api/routes.py` |
| `ml/` is **already** split by domain capability | `ml/capital_flow`, `ml/fundamentals`, `ml/macro`, `ml/portfolio`, `ml/risk`, `ml/workspace` |
| Largest single module | `app/services/market_data.py`, 803 lines |
| Test suite | 40 test files; `README.md` claims 501 passed |

### Test baseline actually verified in this audit

The full suite could not be completed during this audit: `pytest --collect-only` alone
exceeded 5 minutes because importing the ML modules (`torch`, `transformers`) dominates
collection time, so a full run is slow on this machine. Do not claim the 501 figure as
verified — it is the README's claim, not a measurement.

What was measured:

| Command | Result |
|---|---|
| `pytest tests/test_api_mvp.py -q` | **21 passed** in 34.12s |
| `pytest tests/test_market_data.py tests/test_portfolio.py tests/test_fundamentals.py -q` | **31 passed** in 5.59s |

Before starting Phase 1, run the full suite once with a generous timeout and record the
real number here:

```powershell
.\venv\Scripts\python.exe -m pytest -q
```

That recorded number — not 501 — is the gate every migration phase must preserve.

---

## 3. What is already good — do not touch

These parts already follow feature-based thinking and should **not** be restructured:

- **`ml/` is domain-organized.** `capital_flow`, `fundamentals`, `macro`, `portfolio`,
  `risk`, `workspace` are business capabilities, each with its own `analysis.py` and
  `repository.py`. This is the target shape, already achieved.
- **`app/scraper/sources/`** is correct: one adapter per provider (`cnbc`, `kontan`,
  `stockbit`, `telegram`, `yahoo`). That is the adapter pattern done right.
- **Dependency direction is healthy.** `main → api → services → ml`. There is no cycle and
  nothing in `services/` imports the API layer.
- **Composition root is clean.** `create_app()` wires repository, suite, middleware and
  router in one place. Feature registration stays in one file.
- **`app/core/`** holds genuine shared infrastructure (config, logging, security).

Restructuring any of the above would be motion without benefit and would risk the test
suite for no behavioral gain.

---

## 4. Real problems, ranked

Only findings with concrete cost. Nothing speculative.

### P1 — `routes.py` is a single module covering seven distinct capabilities

20 routes mix market data, fundamentals, capital flow, portfolio, risk lab, macro and
research notes in one 255-line module with one shared tag (`market-data`).

**Cost:** OpenAPI docs group seven capabilities under one tag, so consumers cannot read the
API by domain. Adding a feature means editing a file two or three people touch at once.
Every route repeats the same `_validated_ticker` / `_TICKER_RE` / try-except-404 block,
which is duplicated validation logic (a DRY problem, not a boundary problem).

**Why it matters less than it looks:** the routes are thin. They validate and delegate.
There is no business logic in them, so the coupling is shallow and the risk of splitting is
low.

### P2 — `market_data.py` at 803 lines holds several responsibilities

It defines `DataUnavailableError`, `TickerNotFoundError`, `DatasetSource` and
`MarketDataRepository` in one module — errors, a data source abstraction, and a large
repository together.

**Cost:** the error types are imported all over the app, so the 803-line module becomes a
forced import for modules that only need an exception class. It also makes the repository
harder to test in isolation.

### P3 — `ResearchSuite` is a facade that knows every repository

`ResearchSuite.__init__` constructs `FundamentalRepository`, `CapitalFlowRepository`,
`MacroRepository`, `PortfolioRepository`, `ResearchNoteRepository`, and it exposes
`fundamentals.*` / `flows.*` paths through a single object that the router reaches into
(e.g. `get_suite(request).fundamental_analysis(...)`).

**Cost:** every new capability grows one class. It also means route code does not see
feature boundaries — it sees one god object.

### P4 — no explicit public interface per capability

There is no per-feature entry module. Consumers import from wherever they find the symbol.

---

## 5. Verdict

**PARTIAL.** Move `app/` toward feature packages; leave `app/ml/` alone.

Rationale: the domain layer is already correctly organized, so the only real architectural
debt sits in the HTTP and orchestration layers (`routes.py`, `market_data.py`,
`ResearchSuite`). Those are thin and low-risk to split. A whole-repo restructure would
destroy working structure for no gain.

---

## 6. Migration plan (phased, each phase independently shippable)

**Hard gate for every phase:** `python -m pytest -q` must stay at the recorded baseline
before the next phase starts. If a phase cannot keep the suite green, it is too large and
must be split.

**Invariants for all phases:** no URL path changes, no response shape changes, no behavior
changes, no renames of existing public symbols without a compatibility re-export, and no
duplicated business logic introduced.

### Phase 1 — Split `routes.py` by capability (lowest risk, highest clarity)

Create `app/features/<capability>/router.py` for:

| Feature | Routes moved |
|---|---|
| `market` | `/health`, `/meta`, `/market/overview`, `/stocks`, `/stocks/{ticker}`, `/stocks/{ticker}/ohlcv`, `/market/intelligence` |
| `data_quality` | `/data/health`, `/instruments`, `/instruments/{ticker}` |
| `research` | `/research/latest`, `/research/notes/{ticker}`, `/fundamentals/{ticker}`, `/capabilities` |
| `capital_flow` | `/capital-flow/market`, `/capital-flow/{ticker}` |
| `portfolio` | `/portfolio`, `/portfolio/{portfolio_id}` |
| `risk` | `/risk/lab` |
| `macro` | `/macro` |

Move the shared ticker validation into `app/shared/ticker.py` once, imported by every
router (this removes the duplication in P1). Register each router in `main.py`. Keep the
`/api` prefix and each path byte-identical. Assign a proper OpenAPI tag per feature.

**Exit criterion:** all 20 paths respond identically; baseline tests unchanged.

### Phase 2 — Split `market_data.py` (P2)

Extract the two error types into `app/features/market/errors.py` (keeping a re-export from
the old location so existing imports keep working). Leave `MarketDataRepository` where it is
for now; splitting a 600+ line repository is a separate risk surface and is not required
to fix the import coupling.

**Exit criterion:** no import breakage; full suite green.

### Phase 3 — Replace the `ResearchSuite` god object (P3)

Give each feature its own service entry (e.g. `app/features/portfolio/service.py`) that
takes only what it needs. Either retire `ResearchSuite` or keep it as a thin compatibility
shim delegating to the per-feature services.

**Exit criterion:** routers no longer reach through one facade; suite green.

### Phase 4 — Delete the compatibility shims

Once no consumer imports the old paths, remove the re-exports. This is the only phase that
deletes code, and it happens last, after the new paths are proven.

---

## 7. Explicit non-goals

- No big-bang restructure.
- No change to `ml/` — it is already correct.
- No change to `app/scraper/sources/` — adapters are already right.
- No API contract, URL, or response-shape changes.
- No behavior change of any kind.
- No new abstraction beyond the feature packages themselves.
- No rewrite of the 803-line repository in this plan.

---

## 8. How to proceed

Implement phases one at a time, each on its own branch, each verified against the recorded
test baseline before the next begins. Phase 1 alone delivers most of the navigational
benefit and should be attempted first and evaluated before committing to Phases 2–4.

Nothing in this document has been executed.
