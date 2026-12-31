# 2026-12-31: Engine 67 recovery receipts

The eight December 29 reports came from
`172ed0b730d2a5c6e7c9bdf68d23b5fcb10b8f33`. They describe experiments
built on `81e21cacbdeaaa900ffd053d6d77ec2a5a346ef0`, the December 27 stash
also preserved by `claude/rescue-stash-engine67-1227`. The scratch checkout
included local compiler changes when the experiments ran. The comparison
default is `728d4831b8a9f0d111c38a6a5fd1f7cf4c9a9a8e`.

The four December 28 reports changed by the rescue already match the
default byte for byte. The eight December 29 reports were absent. Seven
are byte-for-byte copies. The row-filter report loses one trailing space
in its draft heading. These are historical measurements from the
receipts' stated sources.

| Recovered receipt | Reduced case | Default coverage and boundary |
| --- | --- | --- |
| [Constructor write evidence](20261229T013000Z_engine67-constructor-write-evidence.md) | A dataclass initializer helper writes a computed scalar from a nested field and a homogeneous `max`. A separate keyed-row variant uses a nested append closure. | `6d47546dc` supplies current native constructor-helper tests. The keyed-row variant has its own source probe and requires independent verification. |
| [Builder return layout](20261229T021200Z_engine67-builder-return-layout.md) | Exact nested append captures a list, writes keyword fields into rows, and returns the list through a dictionary. A generator selects one row by key. | The receipt records 14 passes and reduced consumer parity. Its unchanged-builder audit still stopped at the routing call with 58 of 63 layouts. |
| [Effectful return and guarded field](20261229T023200Z_engine67-effectful-return-and-guarded-field.md) | Return a mapping after a sibling write or append. Select a present optional field, including zero. | `ccb38a6e0` supplies a related returned-mapping store regression. The receipt records 59 of 63 layouts in the unchanged request and a discarded scratch rewrite that selected an incorrect fallback. |
| [Return-storage source pursuit](20261229T042200Z_engine67-return-storage-source-pursuit.md) | An inactive effect-only helper reads a borrowed map. A captured row writer gets input from a supplier. | The historical source audit found both missing call links. The real case stopped at the next map effect. Exact source and storage evidence still have to meet at the caller. |
| [Optional record selection](20261229T053200Z_engine67-optional-record-selection.md) | An optional record selector retrieves the live field through an authored getter and uses the selected arm's presence. | The historical receipt includes five native values from the real `AirStack`, negative cases, and baseline failures. The default's developer-owned selected-record tests cover related cases. |
| [Row filter effects](20261229T121124Z_engine67-row-filter-effects.md) | An intermediate `next` or loop reads a list between full-slice filtering and merging. A guarded row write changes one key. | The recovered experiment checked the exact origins of unaffected fields. The fitted builder next stopped at the owned return storage for `HeaderPlan.groups`. |
| [Header plan return](20261229T133640Z_engine67-header-plan-return.md) | A returned dataclass owns a fresh list of integers or records. A separate forwarding callback ignores one formal. | The recovered experiment passed bounded native cases. The scalar-list source is available for checking the recorded default through the compiler entry. |
| [Borrowed list row effects](20261229T150504Z_engine67-borrowed-list-row-effects.md) | An intervening helper writes a fourth key into a borrowed row, then the caller reads three original keys. | The local before and after receipts record zero versus three field producers. The original observer imports `SOURCE_AGGREGATE_VALUE_ORIGIN`, which the pinned default lacks. The fitted source audit still reported no class evidence for the three dyno fields. |

The original probe sources and logs named in the historical notes are
under `F:/scratch/engine67-compiler`. The recovered reports keep the
distinction between compilation-unit planning, SSA, native parity in a
bounded case, and the complete Fabricator request.

## Current default check

Runs used the clean compiler checkout at `728d4831b`, the existing Engine
67 Python interpreter, and the installed Nodus tensor library. Both
source probes used the checkout's current extraction contract and the
canonical `lower_ast_source_to_ssa` entry.

- The two tracked LLVM-native constructor-helper variants passed in
  77.59 seconds. Pytest exited successfully. Its atexit callback later
  printed a Windows access-denied warning when cleaning its shared
  temporary-directory link.
- For `record-list-return-repro.py` with no case flags, keep the original
  Python and stop the driver immediately after the compiler entry
  returns. The compiler refused `plan.groups` in `root` with
  `returned_collection_read`. The read reached
  `refuse_uncarried_collection_read` in the topological reducer. SSA and
  native output did not result. This reopens the scalar case in the
  header-plan receipt.
- `constructor-keyed-row-selection-repro.py` reached source-evidence
  settlement for 12 functions and 757 nodes. The reduced run hit the
  45-second cap before an SSA result. Its current outcome remains open.

The return-list refusal is the first currently reproduced gap to carry
forward. The historical rescue remains the reference for its experiments.
