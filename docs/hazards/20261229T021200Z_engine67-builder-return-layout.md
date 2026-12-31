# Builder return layouts and the 67 mm dyno fields

The small failure has an inactive constructor helper call a builder that
returns a dictionary containing rows. A nested append helper captures the
list and builds each row with keyword arguments. The compiler had the
builder's dictionary layout and the append effect, but no type proof at
the caller's builder result or the subsequent keyed reads. Runtime
reachability did not cover the initializer's source-only helper.

The reducer now records the exact callable identity independently of
runtime reachability. The aggregate reader follows that address to the
authored return and reads the existing layout, members and append effects.
A captured append uses the exact capture, the source formal order and
the corresponding call operands. A filtered generator uses the selected
row's member in its original scope. Evidence attaches to the read
without creating new storage for the row or marking its source call
executable. The read refuses unproved mutable aliases and ambiguous
matches in a collection whose append order is unproved.

The original reduced failure reaches SSA. The LLVM test exercises
literal rows, direct append and captured append with a heterogeneous
decoy. A second projection that inserts a new matching row refused
the old float proof. All 14 focused regressions passed. An isolated
consumer also compiled the unchanged Engine Sim
`_put` and the authored dyno field assignments with a reduced builder.
The actual catalogue 420 OHV sim supplied 22.842462105774917 kg,
0.33 kg m² and 0.13878894729605354 m. The native result matched Python
at baseline and when each field was perturbed independently. This
checks native consumption of those fields with the general reduced
builder proof. The input engine ran its own builder in Python.

The unchanged Fabricator request admitted `build_drivetrain_graph`
and its `_new_builder` to source analysis. The extraction contract
rejected `fluid_routing.annotate_fluid_routes` and `dyno_sizing.size_dyno`
as `provenance_not_declared`. A source-only audit with those two
declarations added to a temporary policy admitted the fluid annotator
and still left 58 of 63 layouts. The outer builder returns the result
of that mutating annotator. The ledger names the annotator's
`graph` formal as its return value and still has no proof carrying
the builder's `nodes` projection across that effectful call.
Admitting its body alone did not
establish which collection the caller observes after that call.

The original chip source and extraction sheet were unchanged. The
full Fabricator job was held. The three dyno fields, the intake
temperature and the pneumatic trip RPM remain unresolved in the
unchanged request. No Nodus instance was started.

- Native consumer log at `F:/scratch/engine67-compiler/engine-dyno-fields-native-consumer.log`.
- Original source audit at `F:/scratch/engine67-compiler/record-selection-6743-builder-return-audit.log`.
- Additional-declarations audit at `F:/scratch/engine67-compiler/record-selection-6744-builder-declarations-audit.log`.
