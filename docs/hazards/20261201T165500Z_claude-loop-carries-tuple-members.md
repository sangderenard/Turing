# 2026-12-01 — A TUPLE A RETAINED LOOP REBINDS IS CARRIED BY ITS MEMBERS; A DISPLAY OF CARRIED VALUES AFTER A LOOP RETURNS THE LOOP'S EXIT VALUES

Base a59ad7516e719bb8642236238546cd4fd3ea7fc8, Windows, system Python 3.11.
Reduced programs and observers: E:/SpeakToMe/temp/tup1201
(`probe.py <root> <case> [dtype]`, `native.py <root> <case> [dtype]`,
`observe.py`, `trap_fold.py`, `trap_ret.py`).

Follows `20261201T125204Z_claude-studio-rigid-fountain-link.md` (the
rigid-body lane's 15-second reproduction of the stop the Studio
`convex_triangle_sat` source compile is on).  That entry measured its
branch; this one measured untouched main first.

## The stop, remeasured on main a59ad751

    python -u E:\SpeakToMe\temp\tup1201\probe.py C:\dev\Powershell\turing tuple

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

- `tuple` (above): `SSALoweringIncompleteError ... loop_carried (carried
  update value 33 has no producer inside the loop body ...)`, 6 s.
- `tuple-sum` (`return best_depth + best[0] + best[1] + best[2]`):
  `ValueError: region value 36 (Indexed in function 'root') has no settled
  dtype`, 7 s.
- `scalars` (three names instead of the tuple): lowers.

## The chain, observed

1. Ingestion (`topological_reducer`, loop exit): `loop_carried_bindings =
   {'best_depth': (8, 17), 'best': (9, 33)}`.  9 and 33 are the two tuple
   displays.
2. Body reads: `best[0]`, `best[1]`, `best[2]` are `Indexed` nodes 21, 26,
   31 over base 9, the tuple before the loop.
3. Planner (`_fold_callsite_structural_values`, the projection alias at
   glsl_deployment_strategy.py ~36494): outside a loop this pass replaces a
   literal-index read of a tuple display by the member (`trap_fold.py
   noloop-read` shows the `callsite_fold_replace_alias` rewrite).  Inside the
   loop it stands down, correctly: base 9 is a loop-carried initial (the
   c35 rule, "a loop-carried initial is not an invariant").
4. Port materialization (`loop_composer`): one `LoopResult` port 37 for
   `best`, `LoopBlock.carried_aliases = ((33, 9), (17, 8))`.
5. SSA (`precompile_to_ssa.lower_loop`): a header Phi whose entry operand is
   Tuple 9 (dtype None, planner verdict `dispatch_metadata`); the three
   `where` regions take values 21/26/31 as float64 operands no instruction
   defines; the latch finds no producer for 33 and raises.

So nothing below ingestion models a carried tuple.  The compiler already
carries aggregates through control by member in two places, both in the
reducer: a tuple merged by a conditional gets one member Phi per position and
a layout (`post_conditional_aggregate_layout`), and a record field written in
a loop is carried as binding `name.field` (`capture_loop_field_entries`,
`concord_carried_field_read`, `carried_fields`).  A list rebound in a loop is
a different object (mutable storage): it is copied into its initial arena
(`resident_sequence_materialization`, corpus c246/c247).

## Repair 1 — the reducer carries the tuple's members

`src/common/tensors/topological_reducer.py`, in the pass that authored the
pair of displays, following the record-field precedent step for step:

- Loop entry (`loop_carried_tuple_names`): a name bound to a flat tuple
  before the loop is carried by member when the loop body rebinds it only by
  direct tuple displays of that length and reads it only as `name[literal]`.
  Any other use inside the loop (a whole read, another store or binder, a
  nested member aggregate, `break`/`continue`/`else`, a `while` test that
  reads it) leaves the name carried as before.
- Body read (`carried_tuple_member_read`): `name[k]` while the name still
  holds its entry tuple resolves to the entry member and commits the read as
  binding `name[k]` on the consumer edge, exactly as a `Name` read and a
  carried field read do.
- Loop exit: one carried binding `name[k]` per member the body changed
  (`loop_carried_bindings` gains `best[0]`, `best[1]`, `best[2]`; `best` is
  no longer in it).  After the loop the name holds an exit tuple: a `Phi`
  with `producer_kind: aggregate_phi`, the form the reducer already gives a
  tuple that control merges and no display spells.  Its member positions are
  reads of `name[k]`, so the loop's result ports continue them; its
  evaluation point is the loop statement's.
- Two members rebound to one value are refused by name (the exit tuple's
  leaf ledger is retargeted by value; on zero trips the second member would
  read the first one's entry value).

With this alone every member-read form lowers and runs (`tuple-sum`,
`tuple-members`, `tuple-unpack`).  The whole read after the loop still
failed, on a second, older defect.

## Repair 2 — the return surface follows the recorded continuation

Measured on untouched main, no tuple carried at all:

    python -u E:\SpeakToMe\temp\tup1201\native.py C:\dev\Powershell\turing scalars-nested float64

    ... b0 = T.where(take, points[index,0], b0)  (b1, b2 likewise)
    return best_depth, (b0, b1, b2)

`ConcordanceRefusal: ... value 19: loop_exit#4 Ret reads a value defined at
[('loop_body', 19)]` (three findings).  Port materialization moves the
display's `elts` edges and leaf ledger onto the result ports and records each
move on `loop_continuation_rewire_concordance` (consumer, role, ordinal) ->
(old, new, binding).  `recover_structural_source_outputs`
(fortran_c_shell.py, `aggregate_output_leaves`) publishes an aggregate
output's leaves from its `source_aggregate_layout`, which is immutable and
still names the body values.

A first attempt revised the layout row in `loop_composer`.  The audit refused
it ("immutable layout changed"), and it is right: the layout is the authored
order and identity of the members.  That attempt is not in this branch.  The
repair is at the reader: the value a member position holds is the layout's
member followed through every continuation recorded for that exact position
(`continued_member`).  Only an aggregate whose operands are all `elts` is
read this way.

## Receipts

Focused, on this branch:

    python -m pytest tests/test_loop_carries_tuple_members.py -p no:cacheprovider --basetemp=<dir> -q
    18 passed in 163.17s

Sixteen native cases (LLVM, float64 `points`, bit-equal to the authored
Python over numpy): eight programs, each with `range(8)` and with
`range(n)` for n = 0, 1, 5, 8 on three inputs.  Zero trips return the entry
members.  The programs: the reproduction (whole read), the tuple inside a
returned display (the `convex_triangle_sat` return shape), member reads,
unpacking, a swap whose members read each other's previous value, one member
rebound to itself, a read after the rebinding inside the body, and the
scalars-in-a-display program of repair 2.  Two structural cases: the loop's
carried bindings are `best_depth, best[0], best[1], best[2]`; a tuple also
read whole inside its loop is still refused.

On untouched main a59ad751 the same programs, by probe: `tuple`,
`tuple-sum`, `tuple-members` and `scalars-nested` are refused with the words
quoted above; `scalars` lowers.

Neighbouring tests, same command on both trees (twelve loop / tuple /
carried-state test files plus corpus programs c124, c125, c245-c247, c271,
c449, c654, c777, c792, c830, c840):

    this branch:        35 failed, 54 passed in 834.61s
    main a59ad751:      the same 35 failures, name for name

Those 35 fail on untouched main; none is new and none is repaired here.  The
corpus holds no program that rebinds a tuple inside a loop.

With `points` declared float32 the reproduction now reaches repository SSA
and stops at LLVM emission, four times, once per carried value:

    python -u E:\SpeakToMe\temp\tup1201\native.py <branch> tuple float32
    LLVMEmissionShortfall(function='carried_tuple_tuple__root', operation='Phi',
      reason="phi ... physical element float disagrees with incoming ((20, 'double'),)")

The three-scalar form on main stops there too (the rigid-body lane's entry).
It is the next stop for the Studio SAT source and is not repaired here.

## Limits, stated

- The loop must have the stated shape.  A tuple also read whole inside its
  loop (`previous = best`), rebound under a conditional, rebound to a call
  result, or holding nested tuples is still carried by name and still
  refused with the old words.
- An enclosing loop does not carry the tuple by member through an inner loop
  that rebinds it (the inner loop's exit tuple is the outer body's value; the
  outer loop carries the name).
- Not measured: the C and Fortran lanes on these programs; `while` loops.
- The further stop the rigid-body lane named behind this one is real and
  untouched: with `points` declared float32 the carried Phi is float32 and
  the `where` that updates it is described float64 (LLVM `Phi ... physical
  element float disagrees with incoming`).  The tests here declare float64.
