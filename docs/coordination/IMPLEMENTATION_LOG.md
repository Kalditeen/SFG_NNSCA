# Implementation Log

## 2026-11-27 - Gardner V18 pool symmetry

Status: `GARDNER_V18_POOL_SYMMETRY_COMPLETE`

Aligned the elementary activation sets used by the composition and product
pools in `src/sfg/nnsca_cascade.py`.

Modified/added files:

- `src/sfg/nnsca_cascade.py`
  - `ELEMENTARY_POOL` now contains `tan`.
  - `PRODUCT_POOL` now contains `cosh`, `sinh`, `exp`.
  - `composition_count_per_width` default changed from 51 to 57.
- `tests/test_gardner_nnsca_cascade_v14.py`
  - Added pool-symmetry and full candidate-count tests.
  - Updated composition-count references.
- `tests/test_solver_v16.py`
  - Replaced the missing `ch_common` dependency with an inline Maple V4 sample
    so the V16 focused tests can run in this migrated repository.
- `results/gardner_nnsca_cascade/20261127_010421/v18_report.md`

Run result:

- 189 generated, 189 processed, 0 NOT_RUN.
- 6 EXACT_VERIFIED, 183 VERIFICATION_FAILED, 0 NO_SOLUTION, 0 SOLVER_TIMEOUT.
- 18 exact branches; all reduce to single-node Jacobi solutions.
- No new genuinely non-degenerate two-layer exact branch was found.

Tests run:

- Full migrated test suite: `16 passed in 10.26s`.
- `py_compile` passed on changed files.
