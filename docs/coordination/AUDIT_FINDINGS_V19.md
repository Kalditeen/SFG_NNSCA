# Audit Findings: V19 Three-Node Interaction + CH/KdV Entries

Status: `GARDNER_V19_AUDIT_DONE`

审计线程只读复核。结果目录：

- `results/ch_nnsca/20261127_013510/`
- `results/kdv_nnsca/20261127_014153/`
- `results/gardner_nnsca_triple_interaction/20261127_025356/`

## Why only [2,3,1] produces exact solutions

1. CH/KdV deep candidates are nearly empty and uniform.
   `v19_pde_candidates` emits one candidate per activation per width, and
   fills every hidden neuron with that same activation
   (`(activation,) * hidden_total`). CH has a 4-activation pool and KdV a
   5-activation pool, so `[2,2,2,1]`, `[2,3,2,1]`, and `[2,3,2,1,1]` each get
   only 4 or 5 candidates, all of the "same activation in every layer" form
   (exp∘exp, tanh∘tanh, ...). This is not the cross-layer heterogeneous
   composition used in the NNSCA papers.

2. The deep candidates that did run produced only trivial branches.
   Spot checks from `candidate_results.json`:
   - CH `[2,2,2,1]` sech: 33 sympy branches, all `CONSTANT_TRIVIAL`.
   - CH `[2,3,2,1]` sech: 98 branches, all `CONSTANT_TRIVIAL`.
   - CH `[2,3,2,1,1]` sech: 127 branches, all `CONSTANT_TRIVIAL`.
   So the solver ran and returned definite "no nondegenerate branch" status;
   it is not that the deep structures were skipped.

3. The deepest structures partially time out in coefficient extraction.
   CH `[2,3,2,1,1]` tanh and JacobiCN both `CONSTRAINT_FAILED`
   (coefficient extraction timeout). Same for KdV `[2,3,2,1,1]` sech_pow2.
   Three-hidden-layer residual expansion is hitting the extract stage budget.

4. The CH "exact solution" is a single hidden layer in disguise.
   All 17 CH branches come from `candidate_0003 = [2,3,1]` exp. The 11
   `MULTILAYER_NONDEGENERATE` labels mean "several first-layer nodes active",
   not "deep network": every expression is `Σ c_i exp(±x) exp(w_i t) − 1`,
   i.e. a linear combination of exponentials, not composed layers.

5. KdV recovers its known sech^2 soliton correctly.
   `candidate_0005 = [2,3,1]` sech_pow2 gives the 1-soliton with the other two
   nodes zeroed (`SINGLE_NODE_DEGENERATE`). This confirms the parameterized
   residual entry and solver work against a paper-known solution.

6. Gardner triple-interaction run is truncated and single-layer by design.
   220 generated, `max_candidates=6`, 214 `NOT_RUN`, 6 processed all
   `VERIFICATION_FAILED`. The three-node interaction is a `[2,3,1]` structure
   with intra-layer products, so it cannot by itself yield deep solutions.

## Conclusion

The pipeline is not collapsing to `[2,3,1]`. CH/KdV were run with a very thin
"uniform activation" deep candidate set, the deep candidates that did run have
only trivial branches, and the deepest tanh/JacobiCN structures time out during
coefficient extraction. The observed exact solutions are genuinely single-layer
exp/sech solutions, which are the paper-known 1-soliton / exponential cases.

## Suggested V20 direction

- Reuse the V18 rich composition/product pools for CH and KdV instead of the
  uniform-activation set, so each two-layer width gets the Jacobi×elementary +
  Jacobi×Jacobi pairs rather than 4-5 uniform activations.
- Split or simplify the three-layer coefficient extraction so
  `[2,3,2,1,1]` stops timing out.
- Rename the `MULTILAYER_NONDEGENERATE` report label to distinguish
  "multiple active nodes" from "multiple hidden layers".
- Do not spend more budget on the triple-interaction run until the deep
  composition search is broadened; it is single-layer by construction.
