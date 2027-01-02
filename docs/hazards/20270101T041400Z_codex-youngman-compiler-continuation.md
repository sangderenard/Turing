2027-01-01 Tuple class evidence is insufficient for a sorted whole row (MEASURED, YoungMan 2dfa64a70)
At _build_triangle_map ListComp 313 the selected tuple and its indexed
reads have SOURCE_VALUE_CLASS evidence, but the physical row layout does
not reach the list. The two indexed values become the members of another
tuple. The fixed-width reader in _build_shell_hierarchy_plan admits
literal column reads only. Do not invent a scalar width or discard that
guard. F:/scratch/codex-youngman-map-loop/sorted_row.py with a fresh tag
replays the existing pair_source.py through the public source entry.
It stops on the matching comprehension (53, line 19) in 35.9 seconds.
Open. Geometry independently ran on LLVM with all five results exact.
