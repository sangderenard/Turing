# 2026-12-01 22:40Z — Studio `convex_triangle_sat` from source after the tuple repair: the next stops, with short reproductions (claude/studio-rigid-fountain-link)

Branch head `339e61672` = main `a8439118f` (carries the loop-carried tuple repair `14a1649b`)
merged with this branch. Nothing in the compiler is changed by this entry. All runs: system
Python 3.11, cwd `E:\SpeakToMe\temp\rigid\run`, `lower_ast_source_to_ssa`, program ABI rows
as float32 spans, `runtime_closure_only=True`.

## The real kernel's stop now

`studio_convex_pair` -> `convex_triangle_sat`, 8-vertex hull layout (vertices 8x3 float32,
faces 12x3 int32, edges 18x2 int32, triangle 3x3 float32). The loop-carried tuple no longer
stops it. It is refused at the final concordance:

    ConcordanceRefusal: final concordance refused 2 finding(s):
    studio_convex_pair__interval__specialized_cda3eecc3f0a value 16: entry#13 Cast operand 0 is neither a formal nor defined by any instruction
    studio_convex_pair__interval__specialized_df81254b1e3d value 16: entry#13 Cast operand 0 is neither a formal nor defined by any instruction

## Stop 1: `len(points)` as a loop bound in a called function (15 s)

    def _dot(a, b):
        return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

    def interval(points, unit):
        low=high=_dot(points[0],unit)
        for point_index in range(1,len(points)):
            projection=_dot(points[point_index],unit)
            low=T.where(projection<low,projection,low)
            high=T.where(projection>high,projection,high)
        return low,high

    def root(axes, points):            # axes (4,3) float32, points (8,3) float32
        total=axes[0,0]*0.0
        for index in range(4):
            unit=(axes[index,0]/2.0,axes[index,1]/2.0,axes[index,2]/2.0)
            low,high=interval(points,unit)
            total=total+(high-low)
        return total

Same refusal, same words (`...interval__specialized_df81254b1e3d value 16: entry#13 Cast
operand 0 ...`). Observed in the refused function (kept on the refusal as
`rejected_source_result`): the loop's three range casts are

    entry#12 Cast(const int)  -> int64   binding loop_range_width     (start 1)
    entry#13 Cast(16:int)     -> int64   binding loop_range_width     (stop)
    entry#14 Cast(const int)  -> int64   binding loop_range_width     (step)

and no instruction of the function defines value 16; the formal `points` is value 1,
`float32 (8, 3)`. So the stop bound `len(points)` is named but never produced.

| variant | result |
|---|---|
| `interval` a closure in `root`, `range(1,len(points))` (the authored form) | refused, as above |
| closure, `range(len(points))` | refused, as above |
| plain function, `range(1,len(points))` | refused, as above |
| closure, `range(1,8)` | lowers |
| plain function, `range(1,8)` | lowers |

Not located: the pass that should have produced value 16.

## Stop 2, behind it: a row passed to a call (seen only with the literal bound)

With `range(1,8)` both forms lower, then LLVM emission is incomplete:

    LLVMEmissionShortfall(function='studio_interval__interval__specialized_df81254b1e3d__planned_region_1', operation='Indexed', reason='operation has no repository LLVM emission')

The region is the one that produces `points[point_index]` for `_dot`. Not investigated.

## Where float64 enters a float32 kernel: `where` with an arm computed with a Python number (15 s)

    def root(points):                  # points (8,3) float32
        a = points[0,0]
        return T.where(a > 0.0, a, a * 0.0 + 1.0)

Compiled result dtype: float64. Eager AbstractTensor (NumPy backend) keeps float32 through
each step: `points[0,0]*0.0`, `zero+1.0e30`, `points[0,0]/2.0`, `f32+f32` all report float32.

Compiled, one line each, result dtype:

| program | dtype |
|---|---|
| `points[0,0] * 0.0`, `/ 2.0`, `+ 1.0`, `+ 1.0e30`, `1.0 + points[0,0]`, `* 2`; `zero = points[0,0]*0.0; zero + 1.0e30` | float32 |
| `T.where(a > b, a, b)` and `T.where(a > 0.0, a, b)` (a, b elements of points) | float32 |
| `T.where(a > 0.0, a, a * 0.0 + 1.0)` | float64 |
| a loop that carries `best = T.where(take, depth, best)` from `best = points[0,0] + points[0,1]` | float32 |
| the same loop from `best = zero + 1.0e30` | every `where` float64, result float64 |

So the arithmetic with a Python number is described float32, and the `where` that takes it
as an arm is described float64. The authored kernel has that shape in three places:
`T.where(valid, length2, zero + 1.0)` (its square root is `length`, so `unit` follows), and
the carried `best_depth` / `best_normal` from `zero + 1.0e30` and `zero`. In the Stop 1
slice the formals of `unit` (`axes[index,k]/2.0`) and `_dot`'s result are float64 beside
`points` float32. This is the description, not the authored source: the source never names
float64. Not located: which rule writes the `where` descriptor.

Three smaller programs with a literal-arithmetic arm and a tensor-only condition
(`T.where(a > b, a, a * 0.0)`, `... b + 1.0)`, `... c)` with `c = b + 1.0`) are refused by
a different finding, `lit__root__planned_region_3 value 12: entry#0 extent reads a value
defined at [('entry', 6)]` (3 findings). Not investigated.

## Scratch scripts (E:\SpeakToMe\temp\rigid)

`sat_run6.py <root> <bundle>` (the real kernel), `slice7.py <root> closure_len|closure_literal|
closure_len0|plain_len|plain_literal` (`SHOW=1` prints the refused function), `slice8.py
<root> mul0|div2|add1|add1e30|zero_then_add|radd|mul_int|gt|w_plain|w_cond_literal|w_arm_mul|
w_arm_add|w_arm_named`, `slice6.py <root> no_carry|no_literal|sentinel`.
