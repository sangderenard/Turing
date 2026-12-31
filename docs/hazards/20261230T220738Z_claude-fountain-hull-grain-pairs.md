# 2026-12-30 22:07Z — fountain3d pose law: native faults 2–4 were one compiler fault, fixed by 36c3bfb3

Follows 20261230T214848Z. That entry listed four native-lane faults met by the vectorized pose law. Three of them came from one
compiler fault, which the compiler lane fixed in 36c3bfb3 (claude/youngman-compile-loop, "constant globals across LLVM parts
and views"), now merged into this branch. Under the owner's instruction "let's try to fix it all as we encounter it", the
rigid-body lane took X4 and X5 from the compiler lane's list and found that neither needs a compiler change of its own.

## The fault

A constant's data lives in its `@const.vec` global, which is private to the part that defines it. A view of that constant, or
a read of it in a later bounded part, was given a fresh runtime buffer slot instead, and nothing ever wrote that slot.

- **Fault 3 (X4: on eigen, `radius + rj - dist` came out as `-dist`).** Seen in the eigen product's IR:
  `broadcast_binary_double`'s shape vector `@const.vec.11755` was defined in part 11 and read in part 12 as an unwritten
  buffer. With a zero shape the kernel's inner extent is 0, so it wrote nothing, and the sum read as zeros. The develop lane
  writes the same loop inline, with no shape vector, so it never hit the fault. The radii themselves were correct when
  published.
- **Fault 4 (X5: NaN spin in the mixed-species law unless intermediates were published).** Publishing values moves the part
  boundaries, so different constants crossed them.
- **Faults 1 and 2** (a view of a literal reads zeros; literals over about 17 elements lose data) are the cases 36c3bfb3's own
  tests cover.

**Why the first eigen reruns misled.** `examples/meowdoku` puts its own repository root first on `sys.path`. A probe meant to
use another checkout's compiler silently used this branch's copy instead. A probe now checks `ssa_llvm_backend.__file__`.

## Compiled receipts, eigen lane (LawPiece's default), with 36c3bfb3, 96 steps each

| case | result |
|---|---|
| sphere dropped on a cube | lands and rests: finite, kinetic energy about 1e-12 |
| flush cube-on-cube stack | at rest: kinetic energy 4.6e-16, upper cube at y 0.015413 |
| two spinning cubes colliding in mid-air, gravity off | linear momentum kept to 8.9e-16, angular to 2.3e-13; kinetic energy constant after they part |

In the X4 debug program, eigen's overlap at the contact slot is 0.00121, identical to develop's. The mixed-species law is finite
after one step on both lanes. The workaround `MEOWDOKU_LAW=develop` is no longer needed.

## Open

- **The sphere resting on the cube keeps spinning at about -0.2 rad/s about z**, while its centre is still (|v| < 1e-4 m/s).
  Its contact point therefore slides at about 1.8 mm/s. Rolling resistance or friction should stop that. Not diagnosed yet;
  the settle spring's twist about the contact point is a suspect, not confirmed.
- The compiled regression test (codex, review d590bb8e, comments 2687 and 2689): a tangential pair below the grip cap, spring
  on against off; a nonzero impulse on each grain separately; momentum conserved in both runs. Not written yet.
- This branch now carries the whole of claude/youngman-compile-loop, not only 36c3bfb3. Submitting it for review submits that
  work too, which waits on the owner's say.
