# Compositional Semantics and Cache Invariants

This derivation presents an independently reviewable semantic contract for InferGen. Language membership is determined by syntax, types, and effects, not by what the current compiler happens to accept. What follows is a mathematical derivation under explicit assumptions; it has not been mechanized in a proof assistant and does not constitute a formal proof of the existing Python implementation.

## Statuses and Evidence Standards

This document uses only three statuses. **Derived** means this document states the prerequisite assumptions and derivation steps. **Trusted assumption** means the obligation rests on the base operator specification, frontend, or execution environment and is not proved here. **Unverified or pending implementation** means no corresponding complete checker or post-freeze evidence exists yet. Finite testing cannot upgrade the latter two statuses into theorems.

The reasoning follows the "freeze the language first, then prove cache soundness" structure used in prior compositional tensor-language work (CTS), but does not invoke its theorems: that Coq formalization targets its own semantics rather than the ATen graphs considered here. External evaluation model architectures were not used to choose the syntax, rules, or challenges in this document.

## Implementation-Independent Language

We recommend freezing a functional, finite, typed indexed-tensor language first and specifying the mapping from PyTorch to this language separately. The language contains the constructs below; their meanings are fixed, even if a given implementation covers only a subset.

| Construct | Denotational Meaning and Static Requirements |
|---|---|
| `input`, `parameter`, `metadata` | Typed external values. Roles are tagged as appended, fixed, or explicitly replaced. Lengths, positions, document IDs, masks, and configuration are all value dependencies |
| `let`, tuple, projection | Finite acyclic dataflow. Subgraphs may share nodes; trees are not required |
| `map` | Applies a pure scalar expression over a finite output index domain. Broadcasting corresponds to an explicit index map |
| `read`, `reindex`, `gather` | Reads an existing tensor via an explicit map. Data-dependent valid integer indices are permitted; the index expression itself is a dependency |
| `reduce`, `contract` | Aggregates over a finite index domain with specified operation and order. Contraction combines multiplication with aggregation |
| `select`, `topk` | Conditional expression and deterministic selection specification. `topk` must declare sort order, exact tie-breaking rules, and invalid-input policy |
| `prefix`, `interval` | Specifies a finite prefix or interval computation together with its bounds and initial value. Existing scan expressions may be supplied as input, but users are never required to rewrite models into scans to be accepted |

Scalar expressions draw from a pre-frozen catalog of primitives that specifies, item by item, at least arithmetic, comparisons, casts, `exp/log/sqrt/sin/cos`, and required activations, including their mathematical definitions, domains, and special-value semantics. The catalog must not be defined as "whichever operators currently have rules in the registry". Adding a primitive after freeze is a language-version change and cannot be backfilled as supported under the prior version. An opaque operator has semantics in this language only after a trusted `forward` decomposition or a complete semantic specification is supplied; its fake/shape function is not a definition.

Index domains must be finite and have finite rank, with no restriction to rank 1 or 2. Lengths and ordinary integer indices are treated as overflow-free mathematical integers, while the execution layer separately checks concrete integer precision and address bounds. Decidable affine integer constraints are used for static checking. Non-affine or data-dependent indexing still has a well-defined denotational semantics: the checker may return unknown and conservatively widen demands, but must not remove the program from the language on that basis. Arbitrary Python side effects, unbound randomness, and undeclared mutable external state lie outside this pure functional language and must be recorded as language coverage debt.

This definition guarantees that every in-language program has a well-defined full-sequence computation, without guaranteeing that every program admits small state or low-cost incremental execution. Full-history recomputation serves as the semantic reference and is valid for conservative execution, but does not count as successful automatic incrementalization. The full-matrix denominator is fixed: out-of-language, capture failure, unimplemented rule, numerical failure, and resource-unverified entries each retain their original slot.

## Full-Sequence Semantics, Time, and Outputs

Let `p_t` denote an input prefix of length `t`, `e_t` the corresponding external environment, `V_v(p_t, e_t)` the full-sequence value of source-graph node `v`, and `D_v(p_t, e_t)` its global index domain. Coordinates carry axis, origin, and document identity; local row 0 of a slice cannot impersonate global position 0.

For output node `o`, the online output is defined as

`y_t = V_o(p_t, e_t)[last(t)]`.

Appending a chunk `z` of length `k` returns `y_(t+1), ..., y_(t+k)`. In general, this does not equal running `V_o(p_(t+k), e_(t+k))` once and slicing the last `k` rows. The latter may be used as a chunked oracle only after separately proving prefix consistency of the output, namely `V_o(p_u, e_u)[i] = V_o(p_t, e_t)[i]` for all valid `i < t <= u`. Internal nodes may depend on total length and become unstable while the online definition remains well-defined.

Fixed parameter versions belong to the environment. Whenever parameters, semantic buffers, or numerical policies change, the system must execute a contract-defined replacement transition or reject and `reset`; it must never keep referencing caches from the old environment. Whether a transparent implementation cache leaves results unaffected requires an independent proof and cannot be inferred from buffer names.

## Four Obligations of Local Rules

Each construct is equipped with four semantic obligations rather than a single "cacheable" tag. Below, `Q` is the requested set of output coordinates and `R_(v,u)(Q)` is node `v`'s read demand on upstream node `u`.

1. **Demand sufficiency.** If two sets of upstream values and environments agree on `R_(v,u)(Q)` and all read metadata, then node `v` produces the same result on `Q`. Demands may over-approximate, never omit. Address dependencies of `gather` and condition dependencies of `where` must be evaluated first before narrowing value-branch demands.
2. **Region evaluation soundness.** `EvalRegion_v(Q, ...) = V_v(...)[Q]`, preserving global coordinates, dtype, layout constraints, and the source operation's error semantics. An opaque kernel that declares only a dependency range without a valid region evaluator does not thereby gain sliced execution capability.
3. **Conservative stability.** `Stable_v(p, e, p', e')` is a subset of the intersection of the old and new index domains such that, for every coordinate in it, the old and new full-sequence values are equal. Under-reporting stable coordinates is permitted; over-reporting is forbidden. A rank-zero tensor has the singleton empty-tuple coordinate `{()}` and is not devoid of value dependencies.
4. **Summary representation and update.** Whenever a compressed state `s_v` is used, a relation `Summary_v(s_v, p, e)` must be defined together with initialization, readout, and update laws. State fitted from examples without these three laws is merely a candidate.

Demand rules are monotone with respect to set inclusion so dependency demands compose by merging. On a general DAG, demands propagate in reverse topological order and take unions at shared upstream nodes. Data-dependent reads may be evaluated in stages; address computations for dynamic demands must come from already evaluable predecessors, and a cache being certified must never serve as the sole justification for its own validity. Any unprovable condition must widen demands or report a missing rule.

The table below gives set definitions that translate directly into rules. `π_j(i)` denotes the coordinate read from the `j`-th argument, and `J(i)` denotes the reduction domain for output coordinate `i`. Every rule requires identical operator and metadata definitions.

| Expression | Backward Demand | Sufficient Condition for Stability |
|---|---|---|
| `v[i] = f(u_1[π_1(i)], ..., u_m[π_m(i)])` | Request `{π_j(i) : i ∈ Q}` from `u_j` | `π_j` agrees between old and new, and every read coordinate lies in `Stable_(u_j)` |
| `v[i] = u[π(i)]` | Request `π(Q)`, plus values and metadata needed to compute `π` | Addresses agree between old and new, and all read source coordinates are stable |
| `v[i] = Σ_(j ∈ J(i)) u[i, j]` | Request `{(i, j) : i ∈ Q, j ∈ J(i)}` | `J(i)` agrees between old and new and all read coordinates are stable; newly added terms cannot be ignored merely because existing terms are stable |
| `v[i] = u[g[i]]` | Request `g[Q]` first, then request the selected source coordinates | `g[Q]` is stable and all selected source coordinates are stable; address validity must be checked separately |
| `v[i] = select(c[i], a[i], b[i])` | Request `c[Q]` first, then request value branches per semantics | Condition is stable and selected values are stable; if the source operator is strict, domain and error behavior of both branches must still be preserved |
| `v = topk(u)` | Request the entire candidate domain by default | Candidate domain, all candidate values, and tie-breaking rules are stable; ordering changes due to numerical error are handled separately |

These rules establish sufficiency and are not required to find the maximal stable set. For instance, two distinct addresses that happen to hold equal values may still yield stability, but reuse need not rely on such coincidences. Any special rule inferring stability from value equality must carry generally applicable evidence before entering the language implementation.

## How Demand and Stability Compose

For a node `v` directly depending on `u`, suppose old and new coordinates in `Q` share the same index interpretation, local operator rule, reduction domain, and read metadata. If both old and new read sets fall inside proved-stable upstream coordinates with identical corresponding addresses, then demand sufficiency implies that results on `Q` are stable. This compares read maps and operator semantics, not merely set cardinalities.

Inducting in topological order over this step derives stable subsets for all intermediate nodes from the append-invariant portion of the inputs. An extent change that alters only the output domain of an `expand` can leave old-coordinate values unaffected. Conversely, if an extent enters a denominator, rotary angle, negative-index resolution, or reduction bound, it affects values or addresses and the same conclusion does not apply.

For a transition `p → p'`, let `G_v` be the subset of coordinates in the intersection of old and new index domains that satisfy the read and local-rule conditions above. For any candidate stable domain `A_v`:

`A_v ⊆ G_v ⇒ ∀i ∈ A_v, V_v(p, e)[i] = V_v(p', e')[i]`.

The checker may treat `A_v` as a stability certificate only after proving set inclusion. Implementations may conservatively return the empty set. Under rectangular approximations, stability regions must be under-approximated (inward) while demand regions must be over-approximated (outward); these two directions must never be inverted.

For a summation summary `s_t = Σ_(i < t) b_i`, the append update `s_(t+1) = s_t + b_t` additionally requires every prior `b_i` to remain unchanged across the transition. If `b_i = x_i / t`, unchanged input tokens are not enough. A language allowing replacement of prior values requires corresponding deletion/update semantics or full summary recomputation, and cannot apply the append law unconditionally.

## Global Cache Invariant

We use a relation `Inv(S, p, e)` rather than requiring all execution traces to share an identical state `S = Φ(p)`. A relation permits different chunking and eviction policies to retain different valid caches and permits multiple valid summary representations.

Every state entry must satisfy at least the following conditions:

- An exact cache records source node, global coordinate domain, environment version, and data, with stored values equal to current `V_v(p, e)` over that domain. Runtime version checks confirm that the proved environment has not changed; they do not replace semantic proof.
- A summary cache satisfies its corresponding `Summary_v` relation. The summary's frontier, aggregation domain, and numerical meaning must all be explicit rather than recording shape alone.
- Validity evidence has no invalidated prerequisites. Finiteness, range bounds, and sparse mask proofs established at an earlier length do not automatically carry over to a new length.
- Any value required by current or future demand can be reconstructed from retained values, summaries, or still-present raw inputs. Dropping the sole copy of a raw input requires proving that no valid future continuation will ever read it again, or that it is already covered by a sufficient summary.
- A successful `append` must establish the invariant for the new prefix and must not contaminate the state of any other request. The native backend uses an entire `append` call as its commit boundary; ordinary execution exceptions roll back tokens already processed within the chunk, positions, and state, and restore paged-pool block ownership. In-place writes to shared tensors require independent backup or copy-on-write; shallow dictionary copies are insufficient for recovery. Process exit and device failure lie outside this in-process transaction recovery scope.
- Rows left by a `replace` transition are not the same kind of object as rows produced by `append`. A row rewritten inside an unclosed block has never been produced by any shorter-prefix `forward`, so it does not belong to any servable prefix: `truncate` must discard the entire block, and demand reconstruction must not treat it as an existing committed value.
- A single `replace` transition may modify at most one canvas (block). Within the same canvas, the revision count `step` is monotonically non-decreasing, and `append` leaves it unaffected (**Consumer**: the `revise` case in `tests/diffusion_block_revise.py`, assertion 1: `open_block['revisions']` increments through 1, 2, and `append` resets it to zero). This bookkeeping serves only to record that a row has been replaced; servability is determined by block boundaries and committed prefixes, not by the value of `step`.

Correctness and cost of cache eviction are two separate questions. When all raw inputs are retained, evicting intermediate caches based on current demand can remain correct while incurring future recomputation. Claiming bounded cache and zero historical recomputation requires proving a future access window or sufficient summary; "not read at this step" must never be equated with "never read in the future".

## Compositional Derivation

**Single-step soundness, Derived.** Suppose `Inv(S, p, e)` holds, the environment and transition are valid (the transition set is `{append, replace}`; `replace` is not a third composition mode, but a second transition alongside `append`), every employed local rule satisfies the four obligations, the synthesized plan covers all output demands acyclically, and every sub-step terminates. Then executing the plan returns `V_o(p', e')[last]` and establishes `Inv(S', p', e')`.

The derivation proceeds in five steps:

1. Expanding backward from the new output demand, demand sufficiency guarantees no source value affecting the output is omitted.
2. For every reused exact cache, the old invariant supplies the old value, and conservative stability transfers it to the new prefix value. For every summary, the update law establishes the new relation.
3. Evaluating remaining nodes in topological order, the inductive hypothesis ensures all required predecessors equal their new full-sequence semantics, and region evaluation soundness implies the current node does as well.
4. The output node therefore equals the prescribed final row. New caches store only certified values, summary relations continue to hold, and eviction preserves reconstructibility, establishing the new invariant.
5. State is committed only after all steps above succeed. Failure paths restore prior state, preventing "failure returned while prefix advanced".

For a `replace` transition, step 2 splits into two parallel arguments: the local rule must specify a **change-set** (the exact set of global coordinates being overwritten); on `all coordinates − change-set`, stability still applies (values at those coordinates must remain invariant), while on `change-set`, the rule's declared recomputation semantics apply (the new value equals recomputing that coordinate from the updated input). Thus `replace` introduces no new composition law — it merely restricts the value-preservation domain to the complement of `change-set`, while steps 3-5 hold verbatim. **Consumers**: `change-set` coordinates and cost are asserted by the `change-set-reported` case in `tests/diffusion_block_revise.py` (an idle plan has no change-set, commit clears it, and a revision reports its rows, elements, and steps); complement preservation is enforced by `closed-block-is-final` in the same file together with the implementation check `ArithmeticError('revise() moved committed state')` it exercises.

**Temporal composition, Derived.** Starting from `Init` establishing `Inv(S_0, [], e_0)`, apply **induction over transition sequences** using single-step soundness: ordered lexicographically by transition count as the primary key and cumulative revision count `Σstep` as the secondary key (`append` does not advance `Σstep`, while each `replace` step advances at least one coordinate or declares a no-op), this rank increases strictly and is bounded above, so every valid block corresponds to finitely many steps (**Consumer**: the `revise` case in `tests/diffusion_block_revise.py` asserts monotonicity and reset-to-zero on `append`, i.e., the rank advances only under `replace`). Induction yields correct online outputs for any finite valid prefix. Empty input does not require the source model to support empty-tensor `forward`; it only requires the synthesized state to have a well-defined empty-prefix interpretation. `reset` must re-establish the same initial relation and advance the epoch.

**Chunked composition, Derived.** If `append(z)` implements token-by-token single-step semantics, its result follows directly from the induction above. If a batched implementation executes across multiple tokens in parallel, it must separately prove equivalence to the single-step fold; single-token tests do not imply this. Chunked execution may produce a different state representation as long as the same prefix invariant holds and every valid future continuation yields identical observations.

<!-- criteria: replacement transition contract
     One criterion per block; `assertion` points to the consuming assertion, `owner` indicates who still owes it; at least one must be present.

criterion replace/change-set
  assertion tests/diffusion_block_revise.py::change-set-reported
  note a revision reports the coordinate set it replaces; an idle plan has no change-set, and commit clears it

criterion replace/complement-stability
  assertion tests/diffusion_block_revise.py::closed-block-is-final
  note coordinates outside change-set remain unchanged: once a block is closed, no subsequent step can move it

criterion time/rank
  assertion tests/diffusion_block_revise.py::revise
  note append does not advance rank, replace advances it on every step, and append resets it to zero

criterion block/change-set-monotone
  assertion tests/diffusion_block_revise.py::change-set-reported
  note every intra-block step's change-set equals the open block, neither shrinking nor exceeding it

criterion block/step-uniform
  assertion tests/diffusion_block_revise.py::change-set-reported
  note an open block has a single revisions count and window width equal to grain => uniform across the entire block

criterion block/observers-at-boundary
  assertion tests/diffusion_block_revise.py::truncation-needs-a-boundary
  note observation points lie only at block boundaries: intra-block truncation must change the tail, while boundary truncation yields the same answer

criterion block/step-count-matches-module
  owner upstream-block-splitting (block-width reshape capture limitation)
  note matching the count against the module's own denoising step count requires comparing on capturable block-structured modules; block-width reshapes cannot currently be captured

criterion summary/invalidation
  assertion tests/diffusion_block_revise.py::summary-survives-a-revision
  note when change-set touches summarized rows, the summary must be recomputed; reusing the stale sum introduces error, whereas recomputing from the revised block yields 0.0 error

criterion summary/reuse-when-disjoint
  assertion tests/diffusion_block_revise.py::summary-survives-a-revision
  note reuse is valid when the intersection is empty: prefix sums over closed rows remain unchanged while the open block is revised, and the negative control must fail

criterion canvas/one-block-per-replace
  assertion tests/block_stepping.py::check-canvas-plan-refuses-append
  note a single replace modifies at most one canvas: append is rejected by name, and advancement proceeds only through revise
-->

**Intra-block folding (block-folding lemma), Unverified or pending implementation.** A diffusion-style step consists of "token-by-token `append` followed by `k` `replace` transitions on the same block", which is not a direct instance of token-by-token semantics. Folding it into the two results above requires: (a) the intra-block `change-set` expands monotonically across steps without exceeding the block; (b) upon block closure, `step` is uniform across the block, or per-coordinate differences are explicitly tracked; and (c) observation points occur only at block boundaries. When all three hold, the block path and the token-by-token + `replace` path produce identical observations on the same prefix; without (b), the claim degrades to "servable only at block boundaries" and arbitrary intermediate positions must not be claimed servable. **Per-clause consumers**: (c) is asserted by `tests/diffusion_block_revise.py::truncation-needs-a-boundary` (boundary truncation yields the same answer, whereas intra-block truncation must change the tail); (a) and (b) are asserted by `tests/diffusion_block_revise.py::change-set-reported`, which pins `change-set` to the **exact** dict `{'start': position, 'length': grain, 'end': position + grain, 'revisions': n}` — a single equality assertion simultaneously enforces "never exceeds the block" (window width equals block width and start equals open-block start) and "one count for the entire block" (`n` is the sole `revisions` counter on the open block, with no per-coordinate field). These two clauses therefore hold not through auxiliary assertions, but because `Program.change_set` is **derived directly from a single `open_block` record** (`change_set` in `infergen/compiler/program/` reads `open_block['start']` and `open_block['revisions']` directly), so any implementation splitting counts per row or shrinking the window fails that exact equality assertion. **Verification boundary**: `capture` and `revise` express prior-block means and three intra-block denoising steps using block masks, compared against the full-sequence output of the original reshape implementation and two open-block replacements respectively. Direct capture of full-block reshapes under dynamic lengths remains limited. Each `revise` counts as one replacement, while the internal number of denoising steps is decided by the module. The cases above verify only whole-block boundaries.

**Summary replacement, Derived.** At any subgraph boundary, if summary initialization, update, and readout relations hold for all valid inputs and all downstream consumers observe it exclusively through that readout interface, the summary may replace the original history representation. **Invalidation rule under `replace` transitions**: for any `replace` satisfying `change-set ∩ domain(Summary_v) ≠ ∅`, the summary must not continue using the append law and must be recomputed or invalidated and rebuilt; reuse is permitted only when the intersection is empty. This criterion is isomorphic to the `b_i = x_i / t` counterexample above: once old values are replaced, the append update law no longer preserves the aggregate. **Consumer**: `summary-survives-a-revision` in `tests/diffusion_block_revise.py` asserts that prefix sums over closed rows remain numerically unchanged across a revision, and uses a control group (where `change-set` touches summarized rows) to prove the sum is altered, establishing that recomputation is mandatory whenever the intersection is non-empty (archived `summary_invalidation` controls also confirmed error `9.86e-02` when reusing the stale sum vs. `0.0` upon recomputation). For finite-rank kernels, `K(q, k) = Σ_r a_r(q) b_r(k)` implies `Σ_i K(q, k_i) v_i = Σ_r a_r(q) Σ_i b_r(k_i) v_i`, assuming finite sums, valid domains, stable history terms, and exact algebra. This identity does not prove that the compiler can discover arbitrary factorizations, nor does it apply to unverified non-commutative reorderings.

## Numerical Boundaries

The identities above assume ideal arithmetic semantics. Floating-point conversions, non-finite values, integer overflow, reduction order, and backend kernel selection must be constrained by a separate execution contract. An undefined `log(0)` or `0/0` does not automatically become valid simply because its result is not selected in the end; validity must follow the strict or lazy evaluation semantics of the source operation.

Numerical acceptance distinguishes at least three layers:

| Layer | Claim Supported |
|---|---|
| Ideal semantic composition | Under the stated primitive and domain assumptions, the synthesized plan is equivalent to the source graph |
| Empirical backend measurement | Passes or fails comparison on a frozen device, dtype, kernel, numerical policy, length, input, and error threshold |
| Domain-wide floating-point guarantee | Requires an independent rounding-error bound or bit-level semantics proof; local `allclose` does not supply one |

For continuous local functions, given Lipschitz constants `L_(v,u)` on a valid domain and per-node execution error bounds `ε_v`, one can derive `E_v ≤ ε_v + Σ_u L_(v,u) E_u`. Constants, domains, and error bounds must each carry evidence. This inequality generally breaks across comparisons, `topk`, or data-dependent indexing. If each score has error at most `ε` and the reference gap between the `k`-th and `(k+1)`-th scores is strictly greater than `2ε`, invariance of the selected set follows from that bound. Without margin evidence, selections and subsequent full outputs must be checked directly rather than substituting small score errors.

FP64 summary accumulation is not a universal safety proof either. It can reduce certain accumulated errors while still diverging from full-sequence reduction in the source dtype. Source dtype, summary accumulator dtype, readout cast, and final error metric must each be recorded separately.

## Minimal Machine-Checkable Evidence

A checker requires a fixed rule catalog and verifies the premises cited by evidence node by node. It does not need to reinvent a numerical tensor backend.

| Evidence Artifact | Machine-Checkable Content | Still Trusted or Separately Proved |
|---|---|---|
| Language and types | Constructs, axes, dtypes, domains, effects, input roles, primitive catalog version | Frontend mapping preserves source `forward` meaning |
| Demand certificates | Index maps, set inclusions, dynamic address ordering, union across shared consumers | Correctness of each primitive's demand rule itself |
| Stability certificates | Old/new coordinate correspondence, environment equality, upstream stable-domain inclusion | Per-primitive stability lemmas |
| Summary certificates | Expression rewrite chains, preconditions, references to init/update/readout rules | Each algebraic identity and its execution domain |
| State certificates | Origin, domain, epoch, owner, and reconstruction path of every state item | Actual reads and writes obey the plan |
| Execution traces | Executed subdomains, historical recomputation, resident storage bytes, copy volume | Accounting completeness and actual backend cost |

The rule catalog is indexed by semantic ID, never by model name, layer number, or node names from a particular capture. A solver returning unknown means evidence is not established and cannot be substituted with finite examples. Trust boundaries for the frontend, rule library, evidence checker, code generator, and execution backend must each be disclosed separately.

## Gap Between Current Implementation and Contract

This section summarizes known boundaries between the current implementation and the semantic contract above; subsequent code changes require re-verification.

- `stable()` in `infergen/compiler/region/` returns old-value stability rectangles, and `ensure_cache_valid()` trims before reuse. This corresponds to inward stability approximation, but still requires per-rule lemmas and a compositional checker.
- `unchanged()` in `infergen/compiler/region/` handles scalar dependencies separately, reflecting that rank-zero stability cannot be inferred from an empty shape.
- `retire_projection_state()` in `infergen/compiler/region/` trims based on current requests while `append` retains the raw input prefix. This explains future reconstructibility, but does not prove zero future recomputation or bounded total state.
- `Program` in `infergen/compiler/program/` composes local, scan, summary, solve, and history stages and commits state at the end. Its `allow_unverified_numerics` flag and FP64 accumulator belong explicitly to research execution and cannot be upgraded into a general floating-point guarantee.
- `synthesize_forward()` in `infergen/planning/math_plan.py` currently requires CPU execution, single input, specific rank, leading time axis, and full decomposition as acceptance conditions. These are current implementation restrictions, not definitions of the input language.
- The capture phase establishes the source-model contract, and stepping entry points preserve metadata and state guards. Atomic failure and aliasing behavior have functional test coverage, while complete demand coverage still requires rule-by-rule verification.

Soundness derivations do not imply speedup. A separate cost contract must freeze the historical work to be eliminated, permitted state growth, copy volume, and full-evaluation counts, and verify them post-freeze.

## Retained Bytes and Per-Operand Truncation

Previous sections constrain what state means, not how large it is. Upgrading "compact cache" into a verifiable cost claim requires an invariant tying the plan to actual runtime residency.

**Per-operand demand upper bound, implemented and empirically measured.** During plan construction, probe evaluation reads frontier operands by rectangle, and `RowEvaluation.read_extent` records the row interval actually requested at that step. `demand` classifies these intervals across several probe lengths into four categories: `prefix` reads the entire committed prefix, `newest` reads only the row produced in the current step, `window` reads a fixed suffix of `w` rows, and `shared` belongs to storage owned by another frontier expression.

**Retention rule.** A specialized graph indexes all operands with the same coordinate set, so the common retained length `kept` dictated by a sliding window is a hard constraint; within that length, each operand narrows according to its own demand: `newest` keeps 1 row, `window` keeps `min(w, kept)` rows, and `prefix` keeps `kept` rows. When fed to the graph, narrowed operands are exposed as "newest row + zero-stride expand", leaving the graph's declared length unchanged. At runtime, execution trusts the compile-time read span and neither records nor intercepts read intervals step by step.

**Plan equals residency.** Both `Program.retention()` and `HistoryProgram.step()` read the same `retained_count` rule, so reported bytes equal actual resident bytes; empirical measurements of `8256 / 66176 / 2688 / 1280 B` across four cases match the sum of `retained_tensors()` item for item. `demand_bound_bytes` is listed separately only as a lower bound for an alternative layout (where each operand independently stores its reachable rows) and is excluded from the comparison metric. Previously treating it as actual residency underreported memory by roughly 1.5x because it ignored the shared-graph common-band constraint.

**Handling of position coordinates.** `int64` position coordinates are not necessarily retained state. `stable_coordinates` (`infergen/compiler/history/`) invokes `coordinate_value` on each candidate: constant coordinates are read in place and not retained, whereas coordinates that increment per token are stored as prefixes. On the current tree, the `8256 B` for `gpt2` at length 64 therefore comes entirely from a single `recurrence_state`: `64 B` for the newest row of `permute`, `4096 B` for the prefix of `transpose`, and `4096 B` for the prefix of `permute_2`, with no separate coordinate entry. Under the same accounting, the sliding-window case uses `1280 B` = `1152 B` for `matmul_1` (`128 B` for the newest row, `512 B` for the 4-row window of `transpose`, and `512 B` for the 4-row window of `permute_2`) + `128 B` for `cumsum` reused in place. Further compressing prefix positions would require switching to a `(base, step, count)` recurrent representation, valid only when adjacent token differences are constant and reads perform comparisons alone; this is unimplemented and cannot be guaranteed to hold for all graphs from current evidence.

Bounds on retained bytes are not asymptotic complexity bounds. `prefix` operands still grow linearly with prefix length, so standard full attention remains `O(length)` in state and `O(length)` in per-step reads; this section makes no `O(1)` claim.
