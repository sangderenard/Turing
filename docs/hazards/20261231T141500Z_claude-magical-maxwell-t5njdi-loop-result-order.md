2026-12-31 A VALUE FROM BEFORE A LOOP SHARED A REGION WITH WORK ON THE LOOP'S RESULT (FIXED, Linux cloud container, on 5ba401d8b)

## Wrong record

`side` is computed before a loop, the loop body stores `side * part` and totals `total`, and `side * total` follows the loop. The
store carries nothing into `total`, so no path in the graph ran from `side` to the loop's result. The region reducer fused `side`
with `side * total`. That region had to run before the loop, whose body reads `side`, and after it, because it reads `total`. The
concordance refused: "loop_exit Call reads a value defined at" the outer loop's exit.

## Rule

`_loop_result_order_edges`: a loop publishes its results when its last iteration is done, so every member of its body precedes every
`LoopResult` of that loop. The edges go to the reducer as `extra_dependency_edges`: they order regions and never justify fusing.

## Measured

- `tests/test_loop_result_region_order.py`: refused without the change; compiled and equal to Python with it.
- engine_toy's `wants` kernel: refused before, compiles in its original form after.
