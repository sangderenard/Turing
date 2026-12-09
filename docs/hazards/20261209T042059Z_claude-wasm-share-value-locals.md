2026-12-08 Scalar WASM: values never alive together share one local (MEASURED, claude/wasm-share-value-locals)

Program: `engine_toy/crt_scope_law.py` stage `crt_yoke_solve` (workspace branch
claude/oscilloscope-machine), via `compile_symbolic_program` and then
`emit_ssa_function_to_wasm(..., work_contract="deploy")`, run in Node 22.

The source function is 1 block and 106 instructions (109 values; peak 43 alive).
`apply_backend_identities` (`wasm_scalar_power_signal_cores`) expands its 17
powers into exact signal cores, giving 43 blocks and about 132,000 values. The
emitter declared one f64 local per value, 132,647 locals in all, so V8 refused
the module: "Compiling function #1 failed: local count too large".

Fix (`ssa_wasm_backend._shared_value_locals`, used only when the contract has
`register_reuse`; prove keeps one local per value):
- Read block liveness from the CFG. A Phi operand is live out of its edge's
  source; the edge copy is already parallel.
- Colour values in reverse postorder with the lowest free local. A result
  never takes the local of one of its own operands.
- Re-check the colouring with an independent backward scan.
- Not strict SSA, an entry block that is branched back to, or a failed check:
  return None, and the emitter keeps one local per value.
- The SSA is unchanged. The .wat names shared locals `$sN`, so text and binary
  agree.

Measured:
- `crt_yoke_solve` now compiles and runs, worst error 5.38e-15 against a
  60-digit mpmath chain on 32 rows.
- The optics and both plate stages also run. Their errors (1.5e-5, 4.2e-7,
  8.8e-7) are the lookup-table transcendentals of the `lut` solver, not this
  change.
- `crt_texel` traps in Node: "float unrepresentable in integer range". It reads
  as the exp table index on a very large argument (exp(-quad/2) far from the
  spot). Not investigated; open.
- The `crt_phosphor` errors depend on texel and are not meaningful.

Tests:
- New `tests/test_ssa_wasm_shared_locals.py` (3 tests):
  - a 60,000-add chain declares 3 locals; a 2,000-add chain computes the same
    as before;
  - prove keeps 52 locals for 52 values;
  - the parallel-copy loop of Phis stays correct with fewer than 10 locals.
- With the change, these 8 files pass 144 tests:
  test_ssa_wasm_negative_integer_power, test_ssa_wasm_scalar_cfg,
  test_ssa_wasm_signal_primitives, test_native_int_overflow_checked,
  test_sympy_power_signal_core, test_wasm_container, test_wasm_sequence and
  test_read_head_wasm_state_machine.
- 3 errors in test_read_head_wasm_state_machine: its fixture raises in
  glsl_deployment_strategy ("region value 2 (input 'yes' in function '_select')
  has no settled dtype"). The same error occurs on main 9e5d7c93 without this
  change.
- test_abstract_ui_physics, test_vehicle_tire_force_workshare,
  test_symbolic_fluid_direct_backends, test_vehicle_energy_diagnostics,
  test_abstract_ui_vehicles and test_graph_only_layout_lowering: 56 passed,
  14 failed with the change. Run on main 9e5d7c93, the last four files fail
  the same 14 by name:
  - 2 in symbolic_fluid ("float Pow carries neither a math.pow extraction
    contract ...", raised before emission);
  - 9 in abstract_ui_vehicles;
  - 3 in graph_only_layout.

Not done: the repository-call (batched) WASM emitter and the WGSL/GLSL lanes
are unchanged. Codex's 20261201 Studio rigid-runtime hazard (53,161 locals in
one D20 WGSL entry) is a driver compile-time problem, not a validation limit.
