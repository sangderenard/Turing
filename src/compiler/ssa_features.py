"""Repository SSA algorithms linked when a numerical program calls them."""

from __future__ import annotations

from typing import Mapping

from ..common.tensors.accelerator_backends.llvm_repository_ssa import (
    import_llvm_to_repository_ssa,
)
from ..transmogrifier.ssa import Function
from ..transmogrifier.ssa_registry import Handler
from .native_faults import PRNG_SEED_UNAVAILABLE


XOROSHIRO128SS_FILL = "xoroshiro128ss_fill_double"
UNIFORM_PRNG = "uniform_prng_double"

# make_xoroshiro128ss computes rolu64(s0 * 5, 7) with the full product.
# At s0 = 1 << 63, wrapping the product before the rotation gave a mantissa
# of 0 instead of 1. Split s0 at bit 57 so the right arm includes the carry
# from the low 57 bits and all of the high product, then OR the two arms.
RANDOM_SSA_MODULE = r"""
define void @xoroshiro128ss_fill_double(
    ptr %out, i32 %n, i64 %seed0, i64 %seed1) {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %next.i, %body ]
  %s0 = phi i64 [ %seed0, %entry ], [ %next.s0, %body ]
  %s1 = phi i64 [ %seed1, %entry ], [ %next.s1, %body ]
  %continue = icmp slt i32 %i, %n
  br i1 %continue, label %body, label %exit

body:
  %s0.low = and i64 %s0, 144115188075855871
  %s0.high = lshr i64 %s0, 57
  %star5.low = mul i64 %s0.low, 5
  %star5.high = mul i64 %s0.high, 5
  %star5.carry = lshr i64 %star5.low, 57
  %result.left = shl i64 %star5.low, 7
  %result.right = add i64 %star5.high, %star5.carry
  %result.rot = or i64 %result.left, %result.right
  %result = mul i64 %result.rot, 9
  %mantissa = lshr i64 %result, 11
  %mantissa.float = uitofp i64 %mantissa to double
  %sample = fdiv double %mantissa.float, 9.007199254740992e+15
  %index = zext i32 %i to i64
  %destination = getelementptr inbounds double, ptr %out, i64 %index
  store double %sample, ptr %destination, align 8

  %mixed = xor i64 %s1, %s0
  %s0.left = shl i64 %s0, 24
  %s0.right = lshr i64 %s0, 40
  %s0.rot = or i64 %s0.left, %s0.right
  %mixed.left16 = shl i64 %mixed, 16
  %s0.with.mixed = xor i64 %s0.rot, %mixed
  %next.s0 = xor i64 %s0.with.mixed, %mixed.left16
  %mixed.left37 = shl i64 %mixed, 37
  %mixed.right27 = lshr i64 %mixed, 27
  %next.s1 = or i64 %mixed.left37, %mixed.right27
  %next.i = add i32 %i, 1
  br label %loop

exit:
  ret void
}
"""

_FEATURE_MODULES = {XOROSHIRO128SS_FILL: RANDOM_SSA_MODULE}

# The default uniform request owns a fresh state at the actual draw site.
# Nothing is sampled by the compiler or shared between two invocations.
PRNG_SEED = "turing_prng_seed"
PRNG_KERNELS = {
    XOROSHIRO128SS_FILL: RANDOM_SSA_MODULE,
    UNIFORM_PRNG: f"""
define void @{UNIFORM_PRNG}(ptr %out, i32 %count) {{
entry:
  %state = alloca [2 x i64], align 8
  %rc = call i32 @{PRNG_SEED}(ptr %state)
  %ok = icmp eq i32 %rc, 0
  br i1 %ok, label %draw, label %fault
draw:
  %second = getelementptr inbounds i64, ptr %state, i64 1
  %s0 = load i64, ptr %state, align 8
  %s1 = load i64, ptr %second, align 8
  call void @{XOROSHIRO128SS_FILL}(ptr %out, i32 %count, i64 %s0, i64 %s1)
  ret void
fault:
  call void @turing_validation_error(i32 {PRNG_SEED_UNAVAILABLE})
  ret void
}}
""",
}


def link_required_ssa_features(
    functions: Mapping[str, Function],
) -> dict[str, Function]:
    """Return ``functions`` plus definitions for referenced SSA features."""

    linked = dict(functions)
    callees = {
        str(instruction.attributes.get("callee"))
        for function in linked.values()
        for block in function.blocks.values()
        for instruction in block.instrs
        if instruction.op == Handler.Call.value
        and instruction.attributes.get("callee") is not None
    }
    for callee in sorted(callees & _FEATURE_MODULES.keys()):
        imported = import_llvm_to_repository_ssa(
            _FEATURE_MODULES[callee],
            include_declarations=False,
        )
        if not imported.complete:
            raise ValueError(imported.shortfall_report())
        for name, function in imported.module.functions.items():
            linked.setdefault(name, function)
    return linked


__all__ = [
    "RANDOM_SSA_MODULE",
    "XOROSHIRO128SS_FILL",
    "link_required_ssa_features",
]
