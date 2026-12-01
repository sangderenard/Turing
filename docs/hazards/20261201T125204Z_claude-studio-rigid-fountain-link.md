2026-12-01 A loop that rebinds a name to a tuple each iteration is not lowered (MEASURED, checkout branch claude/studio-rigid-fountain-link): the stop the Studio `convex_triangle_sat` source compile is on, reduced to 15 seconds. No compiler change in this entry.

Follows 20261201T123356Z_claude-studio-rigid-fountain-link.md on the same
branch. Nothing here was measured on untouched main.

## Reproduction (15 s)

`lower_ast_source_to_ssa`, program extraction contract, `points` declared a
float32 span of shape (8, 3), `python_bindings={'T': AbstractTensor}`,
`runtime_closure_only=True`, C-backend repository SSA reference:

    def root(points):
        zero = points[0,0] * 0.0
        best_depth = zero + 1.0e30
        best = (zero, zero, zero)
        for index in range(8):
            depth = points[index,0] + points[index,1]
            take = depth < best_depth
            best_depth = T.where(take, depth, best_depth)
            best = (T.where(take, points[index,0], best[0]),
                    T.where(take, points[index,1], best[1]),
                    T.where(take, points[index,2], best[2]))
        return best_depth, best

`SSALoweringIncompleteError: ... carried_tuple__root::root.sequence[2].body::
loop_carried (carried update value 33 has no producer inside the loop body;
alias_source=None; declared_region_outputs=())`. The same words as the real
program's value 213 (`best_normal` in `convex_triangle_sat`).

Returning `best_depth + best[0] + best[1] + best[2]` instead stops earlier:
`ValueError: region value 36 (Indexed in function 'root') has no settled
dtype ...` (the read of the loop's tuple result after the loop).

## The records, printed from the graph at hierarchy planning (38 nodes)

- Value 9: Tuple `(zero, zero, zero)`, member ledger (6, 6, 6). The value
  before the loop.
- Value 33: Tuple of the three `where` nodes, member ledger (22, 27, 32). Its
  children are `(34, 'carried_update')` and `(37, 'value')`.
- Value 34: the `For`. Its parents are `(17, 'carried_update')` for
  `best_depth` and `(33, 'carried_update')` for `best`;
  `loop_carried_updated_ids = (33, 17)`.
- Values 21, 26, 31: `best[0]`, `best[1]`, `best[2]` inside the body, each
  `Indexed` with base 9 (the tuple before the loop) and a constant index.
- Value 37: `LoopResult 'best'`, `aggregate_kind` tuple, value 33.

The loop's carried pair for `best` is (33, 9): the two tuples. A tuple display
is no instruction, so `precompile_to_ssa` (the check at
`carried update value ... has no producer`) finds nothing in the body's blocks
that defines 33. The three members that do have producers (22, 27, 32) are
not carried pairs.

## The same loop with three scalars passes that stage

    b0 = zero; b1 = zero; b2 = zero
    ... b0 = T.where(take, points[index,0], b0) ... (b1, b2 likewise)
    return best_depth, b0, b1, b2

Its graph: the `For` has four `carried_update` parents (the four `where`
nodes); each `where` reads its previous value as the shared initial, value 6,
at `arg:2`; four `LoopResult` ports feed the returned tuple's ledger. It
lowers (`LOWERED`). So the difference is only that the tuple form carries one
aggregate where the scalar form carries its members.

Existing member-wise precedents read while looking for the pass, none of
which covers a carried name: conditional aggregate results split by member
through `SOURCE_AGGREGATE_LAYOUT` arm layouts (fortran_c_shell.py, the
`ConditionalBlock` branch that builds `scalar_aliases`); aggregate formals
materialized as `name[k]` member inputs
(`_apply_callsite_aggregate_descriptors`); loop state effects with one
`LoopStatePort`/`LoopResult` per leaf (loop_composer.py, `aggregate_leaves`).
Ingestion keys carried bindings by name
(`loop_carried_bindings[name] = (initial, updated)`, topological_reducer.py
near the `carried_update` ledger reads), so a member-wise carry needs member
names and the lexical read records to agree with them. Which pass should own
that has not been decided and nothing was changed.

## A further stop behind it

The three-scalar form does not finish either. LLVM emission:
`LLVMEmissionShortfall(... operation='Phi', reason="phi 2305843010213693966
physical element float disagrees with incoming ((19, 'double'),)")`, four
times, one per carried value. The carried Phi is float32 and the `where` that
updates it is double. Not investigated. The real SAT source mixes the same
types (`unit` is described float64 against float32 vertices), so it is likely
to meet this once the tuple is carried; that is an inference, not a
measurement.

Also still open from the earlier entry: the closure slice's final-concordance
refusal (`Cast operand 0 is neither a formal nor defined by any instruction`).
