# TASK 124 — Progress Log

Living document. Updated after each milestone so the sprint survives context
overflow. Continue from here and repository state; do not re-implement finished
work.

## Status board

| Milestone | State | Evidence |
|---|---|---|
| Preflight / baseline | DONE | branch `feat/task-124-data-coverage-completion` @ `43b3a17` |
| Test-count discrepancy | RESOLVED | 582 + 35 = 617; 27+8 new test functions; no removal |
| A — IDX universe recovery | DONE | official idx.id 942 + KSEI 979 → 981 reconciled |
| B — Historical EOD expansion | TODO | reuse `ml/acquisition/eod.py` |
| C — Fundamentals | TODO | BRI/BCA/ASII IR pages reachable |
| D — News/sentiment recovery | TODO | classify 360 unmatched |
| E — Macro/cross-asset | TODO | BI JISDOR reachable |
| F — Capital flow | TODO | preserve UNAVAILABLE + proxy |
| G — Portfolio activation | TODO | audit existing modules |
| H — Architecture hardening | TODO | import-cycle guard |
| I — Integrated publication | TODO | generation gates |
| J — Final testing + browser | TODO | full pytest + Chrome |

## Preflight findings (actual)

- Base `43b3a17` verified ancestor, remote synced, owner files preserved
  (`.gitignore` M, `docs/ARCHITECTURE_AUDIT_AND_MIGRATION.md` ??, `graphify-out/` ??).
- Test count: collects **617**, matches TASK 123. The brief's "43 added" is
  wrong; actual new functions = 35 (test_acquisition 27 + generation 8).
  `test_api_mvp.py` was modified (+2 lines, 22 tests unchanged). No regression.

## Milestone A evidence

Official sources reachable from this environment (verified 2026-11-29):

| Source | URL | Result |
|---|---|---|
| idx.id company profiles | `https://www.idx.id/id/perusahaan-tercatat/profil-perusahaan-tercatat/` | 942 emiten, name + listing date + sector + sub-sector + board |
| KSEI registered shares | `https://web.ksei.co.id/services/registered-securities/shares` | 979 share codes + registrar |
| IDX `*.co.id` endpoints | — | HTTP 403 (still blocked) |

Reconciled: **981 official instruments**, 940 in both, 2 idx-only
(AMAN, PRIM), 39 ksei-only (non-idx-listed/delisted/non-equity). AADI present
with real listing date 2024-12-05. MBMA absent from idx.id profiles (tracked,
documented). Board split: Pengembangan 551, Utama 290, Pemantauan Khusus 57,
Akselerasi 43, Ekonomi Baru 1, UNKNOWN 39. All 942 idx.id rows have sector +
listing date.

Module: `ml/acquisition/official_universe.py`
Tracked snapshot: `ml/readiness/reference/idx_universe_official.json`
Raw HTML cache (gitignored): `ml/data/universe/official/*.html`

Reproduce: `python -m ml.acquisition.official_universe --refresh`

## Next action

Milestone B: expand historical EOD beyond IDX30 using the verified official
universe, preserving the existing 30-ticker history. Then C (fundamentals),
D (news), E (macro), F/G/H, I (publish), J (test+browser).
