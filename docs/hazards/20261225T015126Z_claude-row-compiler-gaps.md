2026-12-24 DATACLASS INSTANCES AS MUTABLE OBJECTS (MEASURED, Windows, branch claude/row-compiler-gaps on 618cfe89a).

A `@dataclass` whose field a call stores into was refused on the next read
(`record_stored_by_call`). One with `int`, `float` and `bool` fields is now
carried on the route an authored `__init__` already had. No second route was
added. Four changes, each at the pass that owned the record:

1. `_normalize_dataclass_constructor` (`ast_control_normalization.py`) writes
   out the `__init__` that `@dataclass` generates, for a class one of whose
   fields is stored through `self` or through a parameter annotated with the
   class. Without it the construction is a record literal, whose field IS the
   caller's value: `acc = Acc(a); add(acc, b); return acc.total * 100 + a`
   changed `a` (a=-3, b=4: 101, Python 97).
2. `_class_schema_from_ast`: a name the class's own `__init__` assigns is
   instance storage even when the class body also annotates it, so it has an
   `instance_attribute_slot`.
3. `abi_record_for_call`: a source-derived class with a constructor in its
   source is constructed by it, not claimed as a literal. Composite numerals
   stay literals.
4. Frame linking: a receiver formal that is also the column of its one used
   field no longer gives the caller's record handle that field's dtype and
   rank (final concordance refused 3 findings on it).

SILENT WRONG ANSWER REPAIRED, present before this branch for an authored
`__init__`: a field read between two storing calls, or in a loop with one, was
loaded after the later call (12 of 16 port combinations wrong in each of three
programs at 618cfe89a). `_inject_field_slot_access` now keeps the Load ahead of
the next call, in source order, that receives the record. Where that call is in
another block than the read's first use it refuses by name
(`field_reload_across_blocks`); no program has reached that refusal yet.

SILENT WRONG ANSWER STILL OPEN, also present before this branch: an authored
class stored into by a function whose parameter has NO annotation
(`def put(record, v): record.total = record.total + v`). The callee has no
class for `record`, its field read and store are never formed (`put` lowers to
a bare Ret), and the caller reads the construction's value: 12 of 16 wrong at
618cfe89a. Annotating the parameter gives the right answer. A dataclass stored
into that way is deliberately NOT rewritten, so it stays refused; the rewrite
sees one module at a time, so such a function in another module is not seen.

STILL REFUSED:
- A dataclass with bases, `__post_init__`, decorator arguments, a non-literal
  default, or a field of another type. A `float32` slot is refused by the call
  adapter (`physical-call-formal-unproven ... unsupported_physical_layout`, the
  formal still has its transient shape `(1,)`), for an authored class too.
- A dict with string keys: `s = {"delivered": x * .5, "t": dt * x};
  s["delivered"]` is refused in final concordance (lookup dtype float64 against
  integer domain int64), and the same dict returned by a function or a method
  is refused as `missing_source_value_class`. Neither involves a dataclass.

TESTS THAT ASSERT THE OLD REFUSAL, left unedited and now failing, in
`test_class_construction_refusals.py`:
`test_record_field_read_after_storing_call_uses_declared_slot[dataclass_free_function]`
and `test_alias_of_record_stored_by_call_is_refused[alias]`,
`[alias_then_rebound]`, `[alias_in_loop]`. All four programs now build and equal
Python on 16 of 16 port combinations.

NOT SETTLED: `test_provenance_writer_sources.py::test_nested_record_slot_storage_is_written_through_the_book`
failed once with an earlier, wider form of change 1 ("call result projection
has no exact lexical read scope", 352 s). Its class is no longer rewritten. The
program passes 105 s of lowering on 618cfe89a too, so it was stopped on both and
has no verdict on either.

RUN ON fc4352d62: `test_row_dataclass_state.py` (new) 11 passed,
173.64 s. `test_class_construction_refusals.py` 4 failed (above), 3 passed.
`test_record_field_rebinding.py` with `test_python_row_scalar_ports.py` 16
passed. `test_record_return_site_identity.py` 9 failed, 8 errors, 1 passed, and
the same 17 by name with the four compiler files taken from 618cfe89a: not from
this branch ("native union result aggregate/reference arm requires its exact
descriptor-backed frame", and `KeyError: 'qualified_names'`). No corpus, fuzz
or gate table was run.

CORRECTION, same day. The first commit of this work, fc4352d62, IS NOT SAFE ON
ITS OWN: take it only with the commit that adds this paragraph. Moving a
dataclass onto the `__init__` route exposed it to faults that route already
had, and the tests above held none of these shapes. Measured against 618cfe89a
and Python, 16 port combinations each (`Acc(total: int)`, `add` stores and
returns the field):

| program | 618cfe89a | fc4352d62 | now |
|---|---|---|---|
| `add(acc, 5)`, a constant argument | refused | 16 wrong | 0 wrong |
| `if a > b: add(acc, 5)` then read | refused | 6 wrong | 0 wrong |
| `acc` constructed in both arms, read | 0 wrong | 5 wrong | 0 wrong |
| the same, then `add(acc, 5)` | 0 wrong | refused | 0 wrong |
| `Box(Acc(a))`, `box.acc.total` | 0 wrong | refused | 0 wrong |

With an authored `__init__`, 618cfe89a itself was wrong on the constant
argument (16), the one-arm store (6) and the merged read (5). Four rules, each
at its writer in `fortran_c_shell.py`:

- One slot, one owner by VALUE: an authored argument and a linked member naming
  the same caller value no longer split the slot.
- A merge is a version of an object only when every value it merges is
  (`object_segments`); the read had taken the last arm's object.
- Merges of constructed objects are materialized before any call links.
- A record field holding an object built by its `__init__` links that record.

STILL SILENTLY WRONG, unchanged from 618cfe89a, dataclass and authored alike:
an object that keeps its own name after it is merged with another.
`p = Acc(a); q = Acc(b * 2); acc = p` or `q` by `a > b`; then `put(acc, 5)` and
read `p` and `q` (16 of 16 wrong), or `put(p, 5)` and read `acc` (6 of 16; the
dataclass form was 16). A merge selects the fields' values, not the object, so
a later store through one name does not reach the other. Also wrong for an
authored `Box.__init__` holding the object: `acc = box.acc; add(acc, b)` then
`box.acc.total` (12 of 16).

RUN ON THE CORRECTED CODE: `test_row_dataclass_state.py` 20 passed (362.46 s).
`test_class_construction_refusals.py` 4 failed (the four above), 3 passed.
`test_record_field_rebinding.py` 10 passed, `test_python_row_scalar_ports.py` 6
passed, `test_native_conditional_call_result.py` 1 passed. Failing here and, by
the same names, with the four compiler files taken from 618cfe89a:
`test_ssa_optional_values.py` 3 (14 passed), `test_ssa_object_operations.py` 20
(13 passed), `test_record_return_site_identity.py` 9 and 8 errors (1 passed).
`test_process_graph_function_linking.py` does not finish in 900 s.
Of its tests, the 57 whose names hold record, alias, phi or storage gave 47
failed and 10 passed, the same by name with the 618cfe89a files.

SECOND CORRECTION, 2026-12-25. f24338fb2, the commit above, ALSO turned
refused dataclass programs into silent wrong answers. Take it only with the
commit that adds this paragraph, and note the one that is still open below.
16 port combinations each, `make(v)` returning `Acc(v)`:

| program | 618cfe89a | f24338fb2 | now |
|---|---|---|---|
| read then `add(p, b)` in a loop, read after it | refused | 12 wrong | 0 |
| `p = make(a); n = p.total; p.total = n + b` | refused | 12 wrong | 0 |
| `p = make(a); add(p, b)` | refused | refused | 0 |
| `p.total = p.total + b; add(p, 5)` | refused | 12 wrong | 12 WRONG |

With an authored `__init__`, 618cfe89a was itself wrong on the first (12), the
second (12) and the fourth (16).

- Field reads and storing calls were ordered by graph id. An unrolled loop's
  copies have later ids than the code after the loop. The order is now the
  ingested activity graph's (`ActivitySchedule.position`).
- An object a called function returns is an object of its recorded class in the
  reducer: its reads follow the calls that store into it. Without that edge
  `add(p, 5)` was unused and removed.
- `_callsite_parameter_records`: a caller's view states a record's layout, not
  whether the callee stores into it.
- `_linked_caller_member(follow_results=True)`: a returned record proves slot
  ownership, as a returned sequence already did. An argument's link wins.

STILL SILENTLY WRONG, and wider than this branch: a direct write to a local
object followed by a call that receives it. The write is a value version and
never reaches the object's storage. `p = Acc(a); p.total = p.total + b; return
peek(p) * 100 + a` is 12 of 16 wrong at 618cfe89a too, dataclass and authored
alike, though `peek` only reads. This branch widened it to callees that store,
which 618cfe89a refused for a dataclass.

STILL REFUSED: a function that returns its own argument (`same(p)`), a factory
called inside a loop, a read before an `if` whose arm stores into a returned
object, and a returned object nested in another returned object.

RUN ON THIS CODE: `test_row_dataclass_state.py` 36 passed (733.51 s).
`test_record_field_rebinding.py` 10 passed (231.60 s; one of them failed on an
earlier form of `follow_results`, before an argument's link won).
On that earlier form, not repeated since: `test_class_construction_refusals.py`
the same 4 failed, 3 passed; `test_python_row_scalar_ports.py` 6 passed;
`test_native_conditional_call_result.py` 1 passed.
`test_ssa_optional_values.py` 3 failed, `test_ssa_object_operations.py` 20
failed, `test_record_return_site_identity.py` 9 failed and 8 errors: the counts
recorded above for the 618cfe89a files. The first 34 of those 68 tests were run
on both versions again and agree one by one. No corpus, fuzz or gate table.

THIRD STEP, 2026-12-25: the direct write that was still open above, and three
older object faults met while closing it. 16 port combinations each, wrong
answers out of 16, `p = Acc(a)` first; the last column is a class with an
authored `__init__` at 618cfe89a, which was silent on all of these.

| program | 54268cc06, dataclass | now | 618cfe89a, authored |
|---|---|---|---|
| `p.total = p.total + b; add(p, 5)` | 12 | 0 | 16 |
| `for i in range(3): p.total = p.total + b; add(p, 1)` | 12 | 0 | 16 |
| `rep(p, b)`, whose `range(3)` loop writes `acc.total` | not run | 0 | 15 |
| `n = add(p, b); add(p, 5); return p.total * 100 + n` | 16 | 0 | 16 |
| `for i in range(3): n = add(p, b); add(p, 1); s = s * 10 + n` | 16 | 0 | 16 |

- A write to a local object that a call receives is stored at its authored site
  (`ScalarFieldWriteBlock.local_object`; frame linking owns the storage and
  claims the placeholder; an unclaimed one is refused,
  `local_object_write_unstored`). It was a value version only, so even a callee
  that only reads missed it.
- A loop holding a field write into a shared object is not unrolled
  (`_stores_into_shared_object`), the rule an indexed store already had. The
  unrolled copies had no consumer and were deleted.
- A scalar field a callee returns is its value at the return. The link handed
  the caller the live storage, so a kept result changed with the next store.
- `_call_completion_position` and the order in `_sequence_effect_read_edges`
  put an unrolled copy at its iteration's slot (`_unrolled_line`). They used
  the authored end line, so every iteration's first call ran before any
  iteration's second. This concerned any two calls in an unrolled loop, not
  only calls on objects.

- A factory called inside an unrolled loop is no longer refused
  (`_call_reachability_cell`): a copy of a call reaches what its authored call
  reaches.

RUN ON THIS CODE: `test_row_dataclass_state.py` 58 passed (787.74 s);
`test_record_field_rebinding.py` 10, `test_python_row_scalar_ports
.py` 6, `test_native_conditional_call_result.py` 1 and
`test_frame_aliased_result_concordance.py` 4 passed.
`test_class_construction_refusals.py`: the same 4 failed, 3 passed.
RUN JUST BEFORE THE LAST TWO SMALL CHANGES (`_call_reachability_cell`, and an
object returned whole keeps its storage), failures the same by name on the
618cfe89a files: `test_loop_composer.py` 20,
`test_native_authored_snapshot.py` 6, `test_precompile_to_ssa.py` 9,
`test_ssa_optional_values.py` 3, `test_record_return_site_identity.py` 9 and 8
errors, `test_ssa_object_operations.py` 20. NOT RUN:
`test_loop_composer.py::test_declared_tuple_parameter_resolves_isinstance_
schema_guard`, stopped after ten minutes here and unfinished after 150 s on the
618cfe89a files.

FOURTH STEP, 2026-12-25: 909ec9241 HAD A NEW SILENT FAULT. A dataclass held in
another dataclass was refused at 618cfe89a when a call stored into it; at
909ec9241 it compiled and answered the construction's value. `p = Acc(a)`,
`box = Box(p)`, wrong answers out of 16:

| program | 618cfe89a | 909ec9241 | now |
|---|---|---|---|
| `add(box.acc, b); return box.acc.total` | refused | 12 | 0 |
| `box.acc.total = box.acc.total + b; add(box.acc, 1)` | refused | 16 | 0 |
| the same store in a `range(3)` loop that reads first | 12 | 12 | 0 |
| `touch(box, b)`, which writes `box.acc.total`; `return p.total` | refused | 12 | 0 |
| `look(box)`, which returns `box.acc.total` | 12 | 0 | 0 |

- A call marks the object a field operand names, and every object the passed
  one was built from (`stored_object_values`).
- A container's record literal names an object this frame built; it no longer
  declares that object's storage.
- A callee's write through a held object is stored in the slot its read is
  (`nested_object`); a write with no read there is refused,
  `nested_field_write_unstored`.
- The fields of a held object are collected under every read of it; reads are
  one storage named by the first, and only that one was searched.

REFUSED BY NAME, silent at 618cfe89a and since: a branch or a loop selects field
values, not the object. `merged_object_alias` (an object stored through one
name and used through another), `merged_object_write` (a field written through
the selected name) and `loop_carried_object` (a name a loop rebinds to an
object from outside it). They were 6 to 16 wrong of 16. Carrying them needs a
merge that selects storage. `p = step(p, b)` in a loop is not among them and is
right.
- `Box(acc)` as a record literal is not a call a later read waits for. It was,
  and the read then got no Load and was the live slot: in a loop 12 of 16 wrong.
  A read whose storing call has no site is now refused,
  `field_reload_without_call_site`.

RUN ON THIS CODE, one after another: `test_row_dataclass_state.py` 77 passed
(965.18 s); `test_record_field_rebinding.py` 10, `test_python_row_scalar_ports
.py` 6, `test_native_conditional_call_result.py` 1,
`test_frame_aliased_result_concordance.py` 4 passed;
`test_class_construction_refusals.py` the same 4 failed, 3 passed. Failures the
same by name as recorded for the 618cfe89a files: `test_precompile_to_ssa.py` 9,
`test_native_authored_snapshot.py` 6, `test_ssa_optional_values.py` 3,
`test_loop_composer.py` 20 (one test left out, as above),
`test_record_return_site_identity.py` 9 and 8 errors,
`test_ssa_object_operations.py` 20.

FIFTH STEP, 2026-12-25: EVERY COMMIT FROM fc4352d62 TO 76b49f39d HAS A SILENT
FAULT 618cfe89a DID NOT HAVE. `def wr(q: Acc, v): n = q.total; add(q, v);
return n` was right at 618cfe89a and 12 of 16 wrong at all five commits: a
parameter's field was read where it was used, after the store. No test read a
field before a storing call inside a callee.

| program | 618cfe89a | 76b49f39d | now |
|---|---|---|---|
| `n = q.total; add(q, v); return n` | 0 | 12 | 0 |
| `was = self.n; self.bump(v)`, then both used | refused | wrong | 0 |
| `n = q.total; q.total = v * 3`, then both used | wrong | wrong | 0 |
| `n = q.total; if v > 0: add(q, v)`, then both used | refused | 8 | refused |
| `two(q, q, b)`, one object as two parameters, one stored into | 12 | 12 | refused |

- A field read is a version. It gets its own Load when a call or write storing
  THAT field follows it and its value is used after, returned, or carried round
  a loop (`_field_read_versions`; `call_stored_fields` names the fields).
- The Load reads the parameter field's incoming slot, one row by function,
  parameter and field path (`record_field_incoming_slot`); writes store there.
- An object a parameter holds is a member of that parameter's record under its
  field path (`record_parameter_row_handle`), so `add(box.acc, v)` reaches it.
- A returned object crosses with the objects it holds, and a return already
  spelled as its posted layout is not expanded again.
- Refused by name: `object_given_twice`, `field_reload_across_blocks`.
- A held object that leaves the callee's sight may be stored into: passed on
  (`add(box.acc, v)`), named (`q = box.acc; q.total = v`), passed by keyword or
  returned (`held_object_may_store`). It was a plain field read, so
  `box = Box(Acc(a)); wr(box, b); return box.acc.total` answered `a`, 12 of 16
  wrong. Found by this step's own tests before it was committed.

RUN ON THIS CODE, one after another: 167 small programs, 16 cases each: 129
right, 38 refused by name, none wrong. `test_row_dataclass_state.py` 115 passed
(1627.01 s); `test_record_field_rebinding.py` 10,
`test_python_row_scalar_ports.py` 6, `test_native_conditional_call_result.py` 1,
`test_frame_aliased_result_concordance.py` 4 passed;
`test_class_construction_refusals.py` the same 4 failed, 3 passed. Failures the
same by name as for the 618cfe89a files: `test_precompile_to_ssa.py` 9,
`test_native_authored_snapshot.py` 6, `test_ssa_optional_values.py` 3,
`test_loop_composer.py` 20 (one test left out, as above),
`test_record_return_site_identity.py` 9 and 8 errors,
`test_ssa_object_operations.py` 20, `test_precompile_contract_rows.py` 1,
`test_ir_sequence_tables.py` 11.


SIXTH STEP, 2026-12-25. NO COMMIT BEFORE THIS ONE IS SAFE TO MERGE. The step
above, 56b347ec4, made a loop test that reads a stored field never end:

| program | 618cfe89a | fc4352d62 to 76b49f39d | 56b347ec4 | now |
|---|---|---|---|---|
| `def go(p: Acc): while p.total < 9: p.total = p.total + 2` | right | right | never ends | right |
| `p = Acc(a); while p.total < 9: add(p, 2)` | refused | never ends | never ends | right |

A few `while` forms with a class that writes its own `__init__`, and a call in
the loop, never ended at 618cfe89a either.

- Cause: the latch evaluates the test again and reused the first Load. Rule,
  the one a test's sequence lengths already had (`_latch_length_rereads`): the
  latch's test loads the field again (`_inject_field_slot_access`,
  `loop_test_reads`). The latch's blocks come from the declared loop scope, so
  a test of several blocks (`p.total < 9 and i < 3`) is covered.
- The reducer noted a loop body's storing calls after it had read the test
  (`loop_storing_receivers` is now in force while the test is read).
- STILL REFUSED: `while self.n < 9: self.n = self.n + 2` in a method, where the
  test's read is also used in the body (`loop_test_field_reload`). 618cfe89a
  refused it in final concordance.

Also in this step:
- A bare `list` or `dict` dataclass field is an opaque reference, the receipt a
  bare `tuple` field already had. The object can be built, passed and returned;
  reading or changing the collection through the field is refused.
- A factory whose object mixes numbers and held objects returns every leaf once
  (`_return_is_expanded`). It returned `[n, k, k]` for two fields.
- A write to a field of a returned object is stored (`stored_through_result`
  gives its class slots). It was dropped, at 618cfe89a too. Where the class has
  no slot, or the factory has no return annotation, it is refused
  (`returned_object_write`).
- Reading the list or dict of an object a call returned gave an empty one
  (`len(make(a).items)` was 0, 16 of 16 wrong). `list[int]` and
  `dict[int, int]` were already wrong at 618cfe89a; a bare `list` became so
  within this step. A returned object's collection rows do not cross the
  return, and the reader's formal, which nobody fills, carried the
  `compiler_frame_orphaned_descriptor` receipt, so the unaccounted-formal
  audit passed it. The read is now refused where it is made
  (`returned_collection_read`). To carry it, the return must carry the rows.
- STILL REFUSED: a returned object with exactly one number beside a list; a
  number field of a returned object that also holds an object, written to.

Four pinned refusals in `tests/test_class_construction_refusals.py` became
comparisons with Python, because those programs are now right:
`test_record_field_read_after_storing_call_uses_declared_slot
[dataclass_free_function]` and `test_alias_of_record_stored_by_call_is_refused`
`[alias]`, `[alias_then_rebound]`, `[alias_in_loop]`. The other refusals in the
file are unchanged.

WRONG ANSWERS KNOWN AND NOT REPAIRED, the same count at 618cfe89a:
- `a and not b` on uint8 and int64 inputs, 45 of 125. Cause not known; it may
  be how the probe passes the flag.
- A written class stored into through a parameter with no annotation, 12 of 16.

Checked on this code: 373 probe programs, 235 right on every input, 134
refused, 4 wrong (the ones above).

Test files on this code, against the same files at 618cfe89a: no new failure.
`test_row_dataclass_state.py` 150 passed; `test_class_construction_refusals.py`
7 passed; `test_record_field_rebinding.py` 10; `test_python_row_scalar_ports.py`
6; `test_native_conditional_call_result.py` 1;
`test_frame_aliased_result_concordance.py` 4;
`test_mapping_get_normalization.py` 3; `test_stored_callable_defaults.py` 7, all
passed. Failing as at 618cfe89a, name by name: `test_precompile_to_ssa.py` 9,
`test_loop_composer.py` 20 (one test left out, as above),
`test_native_authored_snapshot.py` 6, `test_record_return_site_identity.py` 9
and 8 errors, `test_ssa_object_operations.py` 20,
`test_ssa_optional_values.py` 3, `test_precompile_contract_rows.py` 1,
`test_ir_sequence_tables.py` 11.
