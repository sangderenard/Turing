2026-12-28 CST. Trial 6732 reached SSA lowering for the original 67 mm
Fabricator chip and stopped at `_put(getattr(system.inputs, name), value)`
in `engine_state.py:692`. A reduced nested frozen record with a float,
bool, and optional float reproduced the failure. The loop's first zip
column is a closed literal tuple of field names. Its other column holds
runtime data, so loop retention left the name as a runtime selector.

The structural fold now reads the exact zip projection and its literal
name tuple. It emits a selection among direct reads of the receiver's
declared fields. The runtime zip still takes its shortest extent. Each
arm cites the field declaration, and the existing SSA union carries its
own tag and payload layout. A nested optional read has a presence
formal routed from the declaring record. A union consumer with no
single scalar subject formal gets its tag and payloads from the exact
scheduled call occurrence and that subject's union descriptor, without
leasing those values as caller scratch.

The LLVM regression runs the selector against a nested record with
distinct float, bool, and optional float declarations. It changes the
optional presence while holding the payload fixed, and checks a case
with an extra runtime reading past the name tuple. All three results
matched the corresponding Python outputs. The focused native regression
passed on the exact compiler source submitted to offline trial 6733.
The Engine Sim Python, original Fabricator request, and extraction
contract remained unchanged. Native engine emission and adoption are
pending.

The focused suite passed nine tests covering the field selector,
optional scalar casts, native dictionary pop, and existing unrolled
attribute reads. A separate experiment that adds the selected payload
inside the converter's float branch still failed in region dtype
settlement. The engine converter reads the selected argument's class
when choosing how to convert the incoming reading.

The broader optional-value and C corpus spot check passed 17 of 20
cases. The same three failures reproduced with trial 6732's exact
compiler source: C copysign and loop emission for the energy helper,
a diagnostic expectation for a tuple-or-None return, and missing
call-storage dtype for a bare optional field placed in a mapping.

Trial 6733 finished with exit 1 after 25 minutes 40 seconds. Stage 9
still refused `_put.current` at `engine_state.py:692`. The narrow gate's
holder had an explicit `inputs` annotation. A separate diagnostic on
the actual extraction showed that both `sim._drivetrain` and
`sim._drivetrain.fluid_system` resolved, while the `inputs` field was
absent from the ABI for `drivetrain_graph.FluidCircuitSystem`. The
failure checkpoint already contains the source field identity naming
`FluidCircuitInputs`, derived from the writes in `__init__` and `stage`.
The ABI completion now reads that exact identity when a field lacks an
annotation, and uses it only if its class has a unique declared record
layout. Explicit field ABI entries retain their authority.

The `from-writes` native fixture reproduces the original missing
`current` argument contract against exact trial 6733 sources. It passes
on the current sources, with numeric results matching Python for float,
bool, optional present and optional absent. The focused post-fix run
passed four cases, including dictionary pop. A separate record and call
ABI spot check passed five, skipped one, and hit two failures that also
occur on 6733: resident glyph mapping keys and missing lexical scope on
a call result projection. A direct arithmetic or cast of the selected
payload remains unsupported in the supplemental probe.

Trial 6734 uses the same authored source and extraction sheet hashes as
6733. In deployment selection, the actual `_fluid_inputs.write` shell
now expands its computed field selection before tensor specialization.
The old shell stayed at 35 nodes and 23 edges across the fold. The new
shell expands to 86 nodes and 99 edges. SSA and native emission remain
pending.

6734 advanced past the computed two-argument selector at
`engine_state.py:692`. SSA lowering stopped at the other `_put` caller in
`_sim_scalars.write`, `engine_state.py:515`. Its `getattr(sim, name, 0.0)`
has a fallback operand. The fixed-point rule for a runtime field-name
selection admits two arguments, so this call remains as a generic read
and supplies no native type or storage to `_put.current`. A reduced case
that adds only the `0.0` operand reproduces that refusal even with the
receiver and all the selected field declarations present. The field
selector, engine code and request in trial 6734 are preserved in the
launch receipt and patch. No engine binary was emitted.

The 6734 process exited with code 1 after 24 minutes 28 seconds. The
compressed checkpoint is `engine_core.20261228T010123.failed.log.xz`.
