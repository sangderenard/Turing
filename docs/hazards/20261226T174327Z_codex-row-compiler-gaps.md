# 2026-12-26 Byte-word and row controls at ccb38a6e0

Each program used the sanctioned lower_ast_source_to_ssa entry. The source
of an installed row was never changed. The following are measurements on
the registered codex/row-compiler-gaps checkout after the returned-dict
write-order commit.

## O22 dynamic octet view

    python -B -u F:/scratch/compiler-row-gaps-codex-octets-proof.py

The unchanged test_forwarded_local_bytes.py owned native return test passed
its two variants. The unchanged test_dynamic_byte_tensor_view.py test
still fails at line 55 on value_aliases[8], with KeyError: 8.

The independent check got the data input from the function's parameter
record, verified its rank-1 int64 span proof, and verified that the export
aliases that input and introduces no cast. It used the published length and
capacity buffers. The native C product matched Python on four inputs,
including an empty value and every octet. The separate negative proof
exercise in the original test still needs a fixture that does not mutate
the read-only book cells.

## O5 to O10 and bytes collection stops

Run each saved case independently.

    python -B -u tools/python_rows/repros.py CASE

| Item | Case and result |
| --- | --- |
| O5 | Direct struct.pack("<q", value) and struct.pack("<d", value) each refused after 9 s at _class_surface_ssa_program. Both are external-reference-result with no recorded native result_dtype. |
| O5 and O16 | struct_pack_join_i64 and struct_pack_join_f64 each refused after 11 s at final concordance. The source returns one value and the loop-exit Ret returns none. |
| O6 | struct_iter_unpack_i64 and struct_iter_unpack_f64 refused at final concordance. The indexed sequence has an alias with no definition and no concorded element dtype. |
| O7 | frombuffer_f64 refused in hierarchical_plan.py:value. The reshape has no settled result dtype from the frombuffer operand. |
| O8 | A standalone ndarray.tobytes() refused in glsl_deployment_strategy.py:_decide_value_shape on the unsettled tobytes dtype. The composed frombuffer_tobytes probe stopped first at the reshape. |
| O9 | slice_comprehension refused at final concordance. An opaque reference formal has only a source execution receipt. |
| O10 | isinstance_bytes_or_list refused at final concordance in the specialized _lanes function. Its two union formals are unaccounted and a sequence alias has no definition. |
| O14 | bytes_length refused at final concordance. The entry Ret returns none although the source returns one value. |
| O15 | bytes_compcopy refused at final concordance on an int64 span formal with no accounted identity. |
| O16 | bytes_join refused at final concordance. The loop-exit Ret returns none. |
| O17 | bytes_byteslist refused at final concordance. The result alias has no definition and the entry Ret returns none. |
| O19 control | bytes_of_bytes_two_results refused in _immutable_bytes_result_source. The bytes snapshot needs independent storage. bytearray_store_then_bytes refused in hierarchical_plan.py:value because the IndexedStore has no settled result dtype. |

The direct tests used the same repro runner with one-call source fixtures
on the stated scalar or span port kinds. Each compiler invocation stayed
under two minutes. Lowering alone was recorded separately from a native run.

## Word arithmetic controls

    python -B -u F:/scratch/compiler-row-gaps-codex-unpack-proof.py

The unchanged bytes_word control built with LLVM. All five two-octet
inputs returned the same int as ordinary Python and int.from_bytes.
This proves the input bytes can reach the native shifts and masks.

    python -B -u F:/scratch/compiler-row-gaps-codex-word-proof.py --trace-proof

The preserved bytes_buildword control lowers and has a dynamic int64
column and a bytes output surface. It publishes no owned-sequence return.
The trace shows that _primitive_writes in source_owned_record_writes.py
returns at line 288. The exact append operand has no SOURCE_VALUE_CLASS
cell proving builtins.int. _current_source therefore returns no public
ownership proof. Fortran emission refuses the Ret because it would release
the output heap on return. There is no byte-for-byte native verdict for
that control. The returned heap requires a real writer proof before it
can be exposed to a row.

The identity registry's entries describe known Python operations. The
reducer publishes the identity and a direct operator when one exists.
The inspected consumers handle their recognized program identities at
specific stages. Registering a multi-step entry alone does not emit its
steps. The byte-word return therefore still needs lowering that publishes
the exact append value's source class and its existing owned result
receipt. No new word identities or 64-bit helper entries were committed.

## Authored row entry stops

The wrapper source calls the descriptor's authored callable and uses the
descriptor's port types. The full-module check passes the original module
text to the same compiler entry and selects its authored callable. Neither
executes Nodus or changes the row source.

    python -B -u tools/python_rows/submit_row.py PYABI [MODULES] [IMPORT_ROOTS]

| Item | First stop at ccb38a6e0 |
| --- | --- |
| O11, sheet_cycle wrapper | 77.3 s. `_refuse_divergent_collection_returns` at glsl_deployment_strategy.py:2583. `run_tape` returns different collections in return slot 0, values 103 and 144. The permitted edge copy applies to lists born in the function. |
| O18, print_packet | 26.0 s. No call record reaches `order` in `print_single_sheet`. Its input dtype is unsettled at `_decide_value_shape` in `_build_shell_hierarchy_plan`. |
| O19, slime stage | 18.6 s. `_immutable_bytes_result_source` refuses the snapshot because independent storage is required before the authored return. |
| O20, dt policy | 45.5 s. The 48 s watchdog sample saw `resolve_expression_value` and lexical identity reads. Lowering then refused the write to returned object field `metrics.hard_failure` at `step_with_dt_control_used` line 139, in `refuse_unstored_result_write`. |
| O21, full-module sheet_cycle | 40.8 s. `refuse_unstored_result_write` at topological_reducer.py:9564. The write to returned object field `motion.kind` in `sheet_motion_machine` (line 837) has no storage. |

The row attempts ended during lowering, before a native product existed.
The durations exclude Python and compiler imports, which took 2.6 to 3.4 s.

## Dataclass carryover

O1 through O3 remain partial. They use the instance-state route:
`_class_schema_from_ast` in graph_express2.py declares the class surface,
the reducer tracks storing calls, and `_inject_field_slot_access` in
precompile_to_ssa.py installs the slot loads and stores. The 151-case
test_row_dataclass_state.py run covers successful method stores, aliases,
loop tests, a bare-list holding object, and annotated factory field access.
The new test covers a dictionary returned directly by a function and then
mutated by its caller.

The inherited open cases include a method's own field read in both the
test and body of its mutating loop (`loop_test_field_reload`), mutation
through a bare collection-valued field without element storage, and
reading a collection field of a returned object (`returned_collection_read`).
The carried record has a reference field, but the native call must also
carry its collection rows for indexed access. These are inherited
limitations, with the new direct-return and freight attempts recorded
separately.

O4 passed all seven current class-construction refusal tests. The four
previously approved replacements were already on the starting branch
and were left as received. They cover the dataclass free-function store
and the three alias cases (plain, rebound and loop). The history,
individual tests and baseline results are in
20261225T015126Z_claude-row-compiler-gaps.md. The current test commands and
counts are in 20261226T140850Z_codex-row-compiler-gaps.md.

## Remaining row submission results

The first sheet-cutter run used `submit_all.sh sheet_cutter_cycle` with
the saved runner's in-process watchdog. The 49 s sample was in tensor
descriptor / identity-row posting. At 79 s the stack was in
`_planned_scalar_dtypes_from_graph`; at 110 s it was posting identity
source stamps. The watchdog finally stopped it at 123 s wall-clock
(114 processor seconds), while `write_identity_log` was grouping
concordance rows. This exceeded the 120 s wall limit by 3 s. The batch
was stopped during its next row and restarted with an external
113 s per-process cutoff.

    python -B -u F:/scratch/compiler-row-gaps-codex-finish-rows.py

| Row | Result with the external cutoff |
| --- | --- |
| `printer_cycle` | Cut off at 113.1 s. The last, 110 s sample was in integer range typing in `_planned_scalar_dtypes_from_graph` while folding callsite structures. |
| `three_phase_plant` | Cut off at 113.1 s. The 75 s sample was in `_ast_definition_bindings` resolving class-field references. The 45 s and 106 s samples were deep-copying structures. No native output was emitted. |
| `sampled_visibility` | Refused after 75.2 s of lowering at `_fold_callsite_structural_values:37214`. Loop exit state has no ingested control ownership. |
| `speaktome_bridge` | Cut off at 113.1 s. The 81 s and 111 s samples were finding escaped call argument edges and tracking mutated sequence IDs during shell specialization. The saved historical run took 185 s to reach the `_dispatch` divergent collection refusal. |
| `printer_wifi_frame`, paper bytes port | Refused after 15.3 s of lowering at final concordance, with three findings on the `request` transport. The int64 control results are from chip-rows-turing. |

## Conditional and returned-list controls

    python -B -u tools/python_rows/repros.py A_branch_const_then_int B_compare_and_assign divergent_list_returns

O12 and O13 both still refuse at `merge_native_type_tags:17766`, from
`lower_conditional`. The `conditional_carried_native_type_tag` Phi lacks
exact incoming type evidence. O12 reports result 15, incoming 12 and 13.
O13 reports result 25, incoming 22 and 23. Both stopped during lowering.

The original `divergent_list_returns` fixture stopped on a withdrawn
sequence descriptor at `_storage_structure:533`, in 18 s. This is a
different diagnostic from the real `run_tape` stop above.

    python -B -u F:/scratch/compiler-row-gaps-codex-divergence.py divergent_input_lists divergent_conditional_lists

The second case uses `pos = list(base)` followed by a conditional
comprehension assignment to `pos`, with an early return of `base`.
It reproduces the row's exact reason at
`_refuse_divergent_collection_returns:2583`: `run_tape` returns different
collections in slot 0 (9 and 18). The first case, which chooses between
two borrowed lists, stopped separately at final concordance with 12
findings. Neither produced a native result.

O11's `returned_list_copy` case refused after 19 s at
`_refuse_unsettled_host_scalars:6137`. Value 6 is an Indexed scalar in
`home` with `missing_source_value_class` and no planned scalar dtype.

A repeat of the bytes paper-radio submission confirmed that the three
findings are int64 values with only pending union-tag or parameter-arm
accounting: 2305843010213693952 at the wrapper result and
2305843010213693972/3973 in the specialized callable. No native row
built in these additional checks.

## Freight row at ccb38a6e0

    python -B -u row_freight.py actuators,bench,freight_access,machines

The saved full-module runner was started from the registered checkout,
with tools/python_rows on PYTHONPATH and a 113 s external cutoff. It
refused after 72.5 s of lowering at `_refuse_unsettled_host_scalars:6137`.
In `step`, GetAttr value 15 reads `ram.area_extend_m2`. Receiver Call
12 has no source class and the read has no planned scalar dtype. This is
the same first stop as the direct test on e211a08b3. The row's dictionary
access was never reached.

The O23 regression and saved h_store_after case are in the first receipt.
The native result disagreed with Python on all 16 inputs before the
repair and matched all 16 after it. This report leaves the remaining
compiler refusals open. The dyno cell was outside the approved retry
and was not built. No compiler process from these checks remains running.
