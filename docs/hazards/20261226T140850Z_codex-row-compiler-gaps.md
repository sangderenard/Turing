# 2026-12-26 Nodus Python row compiler baseline on e211a08b3

The SpeakToMe checkout started from Turing main at e211a08b3. Its history
includes c0485bdd0, class-field repair 17bd579fb, and unfinished returned
mapping repair f866a75b1. The baseline used the saved crossover probes and
system Python 3.11, with one compile at a time. Native scalar results were
compared with Python in value and type.

## Class-field declaration views

The original two-view and partition suites gave 13 passes and one failure.
The older partition fixture failed before posting the field declaration.
The partition deliberately retains the authored constructor (8c6ae0d99a).
Moving the fixture's annotation to a separate reset method preserves the
test of a declaration that is absent from one partition.

The new fixture and the two-view suite gave 14 passes and zero failures
with the following command.

    python -B -m pytest -p no:cacheprovider -q tests/test_two_partition_field_declaration_views.py tests/test_partition_field_declaration_view.py

The identity suite gave 14 passes and zero failures.

    python -B -m pytest -p no:cacheprovider -q --timeout=115 tests/test_class_record_identity.py

## Returned mappings

These are the baseline outcomes from the saved o1_probe.py CASE --build
through lower_ast_source_to_ssa and LLVM. A scratch adapter kept build
products on F: and compared the native KeyError path as well.

| Case | Outcome on e211a08b3 |
| --- | --- |
| g_dict_str_int, g_dict_str_ann, g_dict_int, g_dict_len, h_two_calls, g_list_ann | 16 inputs each, zero mismatches |
| d_local | 25 inputs, zero mismatches |
| h_missing | 16 inputs, zero exception-class mismatches. The native KeyError subtype does not carry the Python key as its exception payload. |
| h_store_after | 16 inputs, 16 mismatches. NativeKeyError code 84 where Python returns a number. |
| h_loop | Lowered in 98.8 s. At the 110 s watchdog the process was waiting for the LLVM build subprocess. No parity verdict. |
| h_formal | Final concordance refused the root result of an indexed operation, with only a source execution receipt. |
| h_two_returns | _refuse_divergent_collection_returns refused distinct collections returned in slot 0. |
| h_get | Region Mul has no settled dtype. |
| h_mixed | Final concordance refuses the unknown key column and value-column transport. |
| g_list_float, g_list_int | Call storage has no recorded dtype. |
| g_list_one | Physical concordance disagreement between span and scalar. |
| d_free, d_init_method, L_method_dict_result, M_factory_method_dict | Indexed result is consumed as a host scalar with missing_source_value_class. |
| d_free_both | The required-key lookup has an int64/float64 Phi disagreement. |

For h_store_after, _field_slot_ops anchored both IndexedStore versions and
all three reads to the call's exact resident. The final SSA nevertheless
emitted both keyed-store calls before the call to make the table. The
callee's initial fill then discarded the caller's writes. Moving these
stores through the existing lexical sequence mutation path put the callee
before both stores and the stores before all three lookups. The original
saved probe then matched Python on all 16 inputs.

## Freight row

    python -B -u row_freight.py actuators,bench,freight_access,machines

On e211a08b3 the authored row refused after 53.9 s at
glsl_deployment_strategy.py:_refuse_unsettled_host_scalars. In step the
GetAttr of ram.area_extend_m2 consumes a receiver whose Call has neither a
class resolution nor a planned scalar dtype. The row did not reach the
returned-dict reads. No dyno cell build was attempted.


The regression test for the straight-line write passed once on the
candidate, with zero failures and 150 deselected. The same case raised
NativeKeyError on the e211a08b3 compiler. A separate conditional-overwrite
probe refused on both revisions at final concordance: the final read had
only a source execution receipt. The test keeps the supported straight-line
case.

    python -B -m pytest -p no:cacheprovider -q --timeout=115 --tb=short tests/test_row_dataclass_state.py -k returned_dict_store_runs_after_its_call

The candidate's mapping audit lowered in 14.4 s and reported 28 rows across
two functions, zero findings and zero unsourced facts.

    python -B -u tools/audit_identity_concordance.py mapping

The compiler change stayed local through the saved 373-program comparison and the named test files. The compile slot was released to
chip-rows-turing for its e211a08b3 row builds and retries.


## Row builds reported by chip-rows-turing

The three established native products rebuilt with zero differing stack or
table turns on the compiler source at e211a08b3. The approved row 8 retry was
fabricator pickup. It stayed Python after a native KeyError and a refusal of a
runtime-sized output by the Fortran importer. Freight stayed Python. Its
normal row route reported an unresolved GetAttr class and dtype in step. The
call-out routes refused an entry return of none. These are the row lane's
results. Its compile slot is now back with compiler-row-gaps.


## Additional sequence checks after the compile slot returned

    python -B -m pytest -p no:cacheprovider -q --tb=short --timeout=115 tests/test_ir_sequence_tables.py
    python -B -m pytest -p no:cacheprovider -q --tb=short --timeout=115 tests/test_mapping_get_normalization.py

The files were run serially. IR sequence tables gave 45 passes and 11
failures. The failure names match the saved baseline at 618cfe89a exactly.
Mapping get normalization gave 3 passes and zero failures.

    python -B -m pytest -p no:cacheprovider -q --tb=short --timeout=115 tests/test_tuple_key_native_gap.py

The tuple-key file gave 3 passes and one failure. The failing test expected
native_tuple_key_arm_projection_missing and got a physical ABI disagreement
between the two-element and three-element tuple arms. The same exact failure
reproduced with the e211a08b3 compiler sources loaded from Git.

The original sequence-concordance run stopped at the 115 s test deadline
during test_record_frozenset_any_membership_keeps_reference_key_contract.
Its prior failures from the imported SSA owner audit and the resident-glyph
key refusal both reproduce on the unmodified e211a08b3 compiler.

The full identity log from the original h_mixed failure records an int64 key
on the callee descriptor and an exact bool/float alternative set in
sequence_column_type_abi for its value column. The root descriptor still
holds two unknown column dtypes and has no sequence_column_type_abi row.


A verbose rerun deselected the timed-out frozenset test. It measured 24
passes and 3 failures before test_authored_nested_mapping_value_sort_keeps_projected_target_dtype
also reached 115 s. The last stack was in _fold_callsite_structural_values
while it requested _planned_scalar_dtypes. The three failures also occurred
on e211a08b3. Eleven remaining cases in that file were unreached.

The corrected h_mixed probe supplied the ABI for its actual a and b
parameters. It still refused with the same four findings. Four nearby
controls matched Python on all 73 inputs across h_two_calls,
g_dict_str_int, g_dict_int, and d_local.


## Saved 373-program comparison

The local write-order candidate ran all 373 saved cases, one at a time,
using the corrected scratch observer and the saved o1_probe sources. It
gave 236 Python matches, 133 compile or emission refusals, and the same
four wrong cases with exactly the saved input and mismatch counts. There
were 4,139 native/Python comparisons and no timed-out or missing verdicts.
The only outcome change relative to the saved 763ae2e23 sweep was d_local,
from refusal to 25 matches. That case already passed on e211a08b3.

    python -B -u F:/scratch/compiler-row-gaps-codex-sweep.py

The per-case output is in F:/scratch/row-checks-ptrd0806.


With the existing LLVM O0 setting, h_loop lowered in 18.0 s and finished its
build and 16 native/Python comparisons in 28.6 s, with zero mismatches.

    python -B -u F:/scratch/compiler-row-gaps-codex-observe.py h_loop --build --o0

The two mixed mapping controls both refused. Returning the bool directly
from the returned dict gave the same four findings as h_mixed. A dict
created and read inside root also refused, with just
descriptor-member-unknown for the value column. The final descriptor names
a logical column address, but the tagged writer and reader use separate
payload and tag arenas. The local case therefore exposes the descriptor
invariant separately from the missing caller column contract in h_mixed.
No audit condition was weakened.


## Named compiler checks

Each file below ran separately with
python -B -m pytest -p no:cacheprovider -q --tb=short --timeout=115.

| Test file | Passed | Failed |
| --- | ---: | ---: |
| test_class_construction_refusals.py | 7 | 0 |
| test_python_row_scalar_ports.py | 6 | 0 |
| test_native_conditional_call_result.py | 1 | 0 |
| test_frame_aliased_result_concordance.py | 4 | 0 |
| test_stored_callable_defaults.py | 7 | 0 |
| test_record_field_rebinding.py | 10 | 0 |
| test_precompile_to_ssa.py | 136 | 9 |
| test_precompile_contract_rows.py | 7 | 1 |

Both failing name sets match the saved 618cfe89a baseline exactly.


These files ran separately with
python -B -m pytest -p no:cacheprovider -v --tb=short --timeout=115.
The failure and error names match the saved 618cfe89a lists.

| Test file | Passed | Failed | Errors |
| --- | ---: | ---: | ---: |
| test_loop_composer.py | 97 | 20 | 0 |
| test_native_authored_snapshot.py | 1 | 6 | 0 |
| test_record_return_site_identity.py | 1 | 9 | 8 |
| test_ssa_object_operations.py | 13 | 20 | 0 |
| test_ssa_optional_values.py | 14 | 3 | 0 |

The loop-composer run used the saved runner's one deselection,
test_declared_tuple_parameter_resolves_isinstance_schema_guard.

## Established bytes tests

    python -B -m pytest -p no:cacheprovider -q --tb=short --timeout=115 tests/test_forwarded_local_bytes.py::test_direct_bytes_forwarding_executes_owned_native_result
    python -B -m pytest -p no:cacheprovider -q --tb=short --timeout=115 tests/test_dynamic_byte_tensor_view.py::test_public_octets_same_dtype_uses_proved_dynamic_sequence_view

Forwarded bytes passed both variants. The dynamic octet test failed at
line 55 on the fixed SSA value number with KeyError: 8. The test file is
unchanged.


The complete dataclass file gave 151 passes and zero failures, including the
new returned-dict store regression.

    python -B -m pytest -p no:cacheprovider -v --tb=short --timeout=115 tests/test_row_dataclass_state.py

Across the 16 named files, 503 tests passed, 79 failed, 8 errored and one
was deselected. Every failure and error name in those 16 files matches the
saved 618cfe89a baseline. The tuple-key and interrupted sequence-concordance
checks above are additional to that group.
