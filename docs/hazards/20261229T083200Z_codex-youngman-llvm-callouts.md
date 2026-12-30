# Placement-only constructor fields in the native source projection

Turing's tensor placement filter consumed all 11 uses of
`CompositeGeometry.device` while retaining its constructor assignment.
The record ABI then tried to allocate a scalar slot for that Python value.
The source normalization now projects the exact constructor assignment
out of native storage when its complete authored module proves every read
is a direct operand of the existing placement filter. The graph and
repository SSA retain the field, formal, write location, and placement
locations as source placement metadata. The backend selection policy is
unchanged.

Catalogue workers use the complete source to establish this proof. Missing
methods in a worker's source slice supply no evidence about field use.
Runtime reads, unresolved receivers, reflective access, and existing
ProgramABI declarations keep their storage. In the actual YoungMan graph,
`CompositeGeometry.device` is projected out and
`YoungManAlgorithm.device` still has its authored write. The Python
source and cache paths are unchanged.

The standard project workers for both constructors advanced from
`CompositeGeometry.device` to `CompositeGeometry.precision`, which still
refuses native record storage. No end-to-end native execution was admitted.
Receipts are under
`F:/scratch/codex-eigen-base-math/youngman-device-placement/`.
The unchanged Python constructor reproduced the previous triangle map
digest cold and warm. Cache activity was 11 reads and 11 writes cold,
11 reads and zero writes warm.

Six focused tests passed. A broader operator catalogue selection also ran
and failed the public API classification inventory test. The same
failure reproduced at base revision `7800a9f78`.
