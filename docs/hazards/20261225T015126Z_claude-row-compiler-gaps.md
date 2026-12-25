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

RUN ON THE COMMITTED CODE: `test_row_dataclass_state.py` (new) 11 passed,
173.64 s. `test_class_construction_refusals.py` 4 failed (above), 3 passed.
`test_record_field_rebinding.py` with `test_python_row_scalar_ports.py` 16
passed. `test_record_return_site_identity.py` 9 failed, 8 errors, 1 passed, and
the same 17 by name with the four compiler files taken from 618cfe89a: not from
this branch ("native union result aggregate/reference arm requires its exact
descriptor-backed frame", and `KeyError: 'qualified_names'`). No corpus, fuzz
or gate table was run.
