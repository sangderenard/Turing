# 2026-12-01 — A LONG STRAIGHT-LINE PROGRAM REACHES THE BACKEND COMPILER IN BOUNDED PARTS

Base e5d70bda92ef4f5cc9bfb708c564e08462db341a, Windows, system Python 3.11,
zig 0.16.0 (`zig cc`, clang inside).  Work files: E:/SpeakToMe/temp/big1201
(`receipt.py`, the timed IR prefixes `p*.ll` / `n*.ll` and their
`-ftime-report` outputs).

Owner's decision (2026-12-01): vectorizing is not negotiable; run-time speed
outranks compile time; the splitting of emitted low-level code into bounded
pieces before the backend is a vital compiler component to complete.

## What was wrong, measured

The pose fountain law (`examples/meowdoku/fountain3d.py`, `make_law(..,
pose=True)`, 64 lanes) is lowered in under a minute to 20.8 MB of LLVM IR:
seven functions, one of them a single basic block of 260,808 instructions
holding 85,506 kernel calls (`binary_double` 39,148, `binary_scalar_double`
35,459, `unary_double` 8,947, `gather_values_double` 1,448, `where_double`
504).  The rigid-body lane's `zig cc -O3 -march=native` of it took 3 h 44 min
on one core (IR written 10:50:44, library 14:34:54 local).

Prefixes of that function through the same clang, `-O2 -march=znver4 -c`:

| kernel calls | as emitted | kernels marked `noinline` |
|---|---|---|
| 2,000 | 12.3 s | — |
| 4,000 | 29.6 s | — |
| 8,000 | 122.7 s | 1.4 s |
| 16,000 | not run | 3.2 s |

Quadratic by 8,000 calls.  `-ftime-report` at 8,000 calls: LoopVectorize
37.8 %, IndVarSimplify 23.8 %, LoopUnroll 5.8 %, Loop Strength Reduction
5.6 %, instruction selection 5.2 %.  The six kernels are small `internal`
functions called with a constant opcode and count, so the optimizer inlines
them into every call site; one block of calls becomes one function holding
85,506 loops and each loop pass pays for the whole function.  `-O1` on 8,000
calls is still 32.2 s (IndVarSimplify 75 %).  Keeping the kernels out of line
makes the compile linear but gives up the specialized, vectorized loop; that
route was refused by the owner.

## Why the planner's region bound did not divide it

`WorkContract.graph_region_node_limit` (256) is applied by the source
compiler's deployment planner (`strategize_shell_deployment`).  The fountain
law never reaches it.  Meowdoku traces a law
(`examples/meowdoku/entities.py`, `LawPiece._compile_native`): the law's
Python runs over `SSATensorProgram`, which records one function of one basic
block (`ssa_backend.SSATensorProgram.__init__`), and
`llvm_training_runtime.compile_native_graph_forward` hands that function to
`emit_ssa_function_to_llvm`, whose single-function lane writes the block as
one LLVM function over a caller-owned buffer table.  No planner, no region.

## The repair

At that lane, with the planner's own bound.

- `src/compiler/ssa_bounded_parts.py` (new): `bounded_parts(function,
  bound)` cuts a one-block function into parts of at most `bound`
  instructions of work.  A scalar constant is not work and never crosses a
  cut: the part that reads it restates it, so a kernel's opcode, count and
  literal operand stay literals and the kernel still specializes and
  vectorizes.  Every other value read across a cut is a formal of the reading
  part and a result of the defining part.
- `ssa_llvm_backend.emit_ssa_function_to_llvm`: a straight-line function
  whose work exceeds `graph_region_node_limit` is emitted as parts.  Each
  part goes through the same single-function lane as its own LLVM module,
  over ONE shared buffer table, extent table and alias table, so a value has
  one slot whichever part reads it and a cut carries no register.  The entry
  is `call @<name>__part_k(%buffers, %extents)` for each part in order.  The
  artifact lists the part modules on `linked_llvm` (the name the C lane
  already uses for LLVM modules linked into its product).
- `compile_artifact`: each linked module is one translation unit, compiled
  with exactly the entry's flags, several at a time, then linked; the part
  objects are named relative to the build directory and go through a response
  file once the list is long (a Windows command line holds about 32,000
  characters).
- `llvm_training_runtime`: the product key hashes every module; the WASM
  route compiles the part modules with the entry.

Not divided, stated: a function with more than one block; a module that
carries an attached identity book (the division would have to be posted on
that book and no page records it yet); a function with a watch or history
request; a cut that would make a narrow-float value a formal.

## Receipts

RECEIPTS_PLACEHOLDER

## Open, stated

- The module emitter's lane (source-compiled programs) writes each planned
  region as an `internal` function with one caller, which the backend
  compiler is free to inline back into the root.  Whether large
  source-compiled programs meet the same quadratic there was not measured.
- A module with an attached book is not divided (above).
- Every boundary value is a caller-owned buffer, as every intermediate
  already is in this lane; the table of a divided product also holds a slot
  for each scalar that crosses a cut.
