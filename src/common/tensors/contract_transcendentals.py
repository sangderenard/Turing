"""Eager transcendentals under the numeric contract, compiled by our own compiler.

The numeric contract (``ssa_call_input_adapters._NUMERIC_CONVERSION_MODES``)
names what computes a float transcendental. ``compute`` says
``backend_intrinsic``: the eager C library's libm is the answer and nothing
here runs. ``scientific`` and ``stochastic`` say ``signal_cores``: the
repository's own correctly rounded cores, which the source compiler
materialises (``ir_identities.lower_transcendentals_to_signal_cores``) for
any ``math.exp``/``log``/``sin``/``cos``/``tan``/``atan``/``atan2``/
``tanh``/``**`` it lowers under that mode.

So the eager lanes do not reimplement anything. Each operation below is a
plain kernel -- a loop over flat float64 buffers -- authored as compiler
source, lowered through ``lower_ast_source_to_ssa`` INSIDE
``numeric_mode_scope(mode)`` and realised natively by the kernel bank
(``compiler.kernel_bank``), which owns compilation, the contained artifact
store, verified admission and the measured capability of every cell. The
eager C backend (and any other eager backend) hands its buffers to the
admitted cell instead of to libm.

What a kernel adds around the core is only what the eager surface owes and
Python does not: NumPy's special values. Compiled Python faults where
``math.exp``/``log``/``sin`` or ``**`` would raise (``native_faults``); an
eager tensor answers ``inf``/``nan`` instead, so each kernel decides those
lanes before the call and never reaches a fault.

Only operations with a signal core are here. ``asin``, ``acos``, ``sinh``,
``cosh``, ``asinh``, ``acosh``, ``atanh`` and ``sigmoid`` have none, and the
compiler refuses them by name under ``signal_cores``. Composing them from
cored calls was measured on 2026-11-27 (:func:`measure`, about 2000 points
each against mpmath at 200 bits): every one of them landed up to 2 ulp from
the correctly rounded double, worse than the host libm's 1 ulp. A
composition of correctly rounded steps is not a correctly rounded function,
so they stay on the host library until each has its own core.

Measured on the same date, every kernel below returned the correctly
rounded double on every sampled point (hard arguments included), where the
host libm was wrong on 0 (log) to 281 (tanh) points of 2000. Two core
defects showed up and are recorded in ``docs/hazards``: ``exp`` and
``atan2`` round a SUBNORMAL result twice (``exp(-708.5420001637009)``,
``atan2(1e-310, 2.0)``), and ``**`` answered nan for a negative base whose
exponent is an integer of 2**53 or more.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable

import numpy as np


#: The unary kernels: name -> loop body over ``v = x[i]``, writing ``y[i]``.
_UNARY_BODIES: dict[str, str] = {
    "exp": """
        if v != v:
            y[i] = v
        elif v > 709.782712893384:
            y[i] = math.inf
        else:
            y[i] = math.exp(v)
""",
    "log": """
        if v != v:
            y[i] = v
        elif v < 0.0:
            y[i] = math.nan
        elif v == 0.0:
            y[i] = -math.inf
        elif v == math.inf:
            y[i] = v
        else:
            y[i] = math.log(v)
""",
    "sin": """
        if v - v != 0.0:
            y[i] = math.nan
        else:
            y[i] = math.sin(v)
""",
    "cos": """
        if v - v != 0.0:
            y[i] = math.nan
        else:
            y[i] = math.cos(v)
""",
    "tan": """
        if v - v != 0.0:
            y[i] = math.nan
        else:
            y[i] = math.tan(v)
""",
    "atan": """
        y[i] = math.atan(v)
""",
    "tanh": """
        y[i] = math.tanh(v)
""",
}

#: The binary kernels: name -> loop body over ``u = a[i]``, ``w = b[i]``.
_BINARY_BODIES: dict[str, str] = {
    "atan2": """
        y[i] = math.atan2(u, w)
""",
    # NumPy's power special values, decided before ``**`` can fault: zero to
    # a negative power is inf (signed for an odd integer exponent and a
    # negative zero), a negative finite base to a finite non-integer power is
    # nan, and an overflowing magnitude is inf. The overflow decision reads
    # w*log|u| (cored log): beyond 709.782712893385 the result overflows for
    # certain; nearer the boundary ``**`` itself decides, and a fault there
    # is loud, never a wrong number. A negative base to an integer power is
    # the positive base's power with the odd exponent's sign: the core
    # answered nan for (-1.0) ** 1e300 (exponent past 2**53), and
    # |u| ** w is the same correctly rounded magnitude.  The integer test
    # reads ``%`` (exact for every double), not ``math.floor``: compiled
    # ``math.floor(1e300)`` overflows the integer it returns.
    "pow": """
        if w == 0.0:
            y[i] = 1.0
        elif u == 1.0:
            y[i] = 1.0
        elif u != u or w != w:
            y[i] = math.nan
        elif w - w != 0.0 or u - u != 0.0:
            y[i] = u ** w
        else:
            # Integer and odd tests by ``%``, which is exact for every
            # double; compiled ``math.floor(1e300)`` overflows its integer.
            whole = w % 1.0 == 0.0
            odd = whole and w % 2.0 == 1.0
            if u == 0.0:
                if w < 0.0:
                    if odd and math.atan2(u, -1.0) < 0.0:
                        y[i] = -math.inf
                    else:
                        y[i] = math.inf
                else:
                    y[i] = u ** w
            elif u < 0.0 and not whole:
                y[i] = math.nan
            elif w * math.log(abs(u)) > 709.782712893385:
                if odd and u < 0.0:
                    y[i] = -math.inf
                else:
                    y[i] = math.inf
            elif u < 0.0:
                if odd:
                    y[i] = -((-u) ** w)
                else:
                    y[i] = (-u) ** w
            else:
                y[i] = u ** w
""",
}

#: Operations with no signal core, computed in a Precision section and
#: rounded once: name -> its kernel guards (special values and the
#: mathematically declared regions, where the double result is known
#: exactly) and its formulas. Each formula is (condition on ``v``/``a``,
#: formula id, argument -- ``"a"`` (= |v|) or ``"v"`` --, the section body
#: in ``w = Precision.of(argument, W)`` ending in ``r = ...``, and whether
#: the result takes ``v``'s sign). The section's width ``W`` is not chosen
#: here: :func:`plan_widths` measures it per argument binade.
#:
#: Each tiny-argument guard is the declared simplification f(x) = x (or 1):
#: the series' next term is below half an ulp of the result there, so the
#: result IS the argument rounded once (sinh, asin, asinh: x**2/6 < 2**-54
#: for |x| < 2**-26; atanh: x**2/3 < 2**-54 for |x| < 2**-27; cosh:
#: x**2/2 < 2**-54 for |x| < 2**-27).
_TWO_M26 = "1.4901161193847656e-08"
_TWO_M27 = "7.450580596923828e-09"
_TWO_60 = "1.152921504606847e+18"
# sinh and cosh far branches multiply (h * 0.5) * h, not (h * h) * 0.5: near
# the overflow edge h*h overflows and the product's error limb is inf - inf
# (cosh(710.1259243089768) gave nan, 2026-11-28).
_WIDE: dict[str, dict[str, Any]] = {
    "sinh": {
        "guards": f"""
        if v != v:
            y[i] = v
        elif a < {_TWO_M26}:
            y[i] = v
        elif a > 710.5:
            y[i] = v * math.inf
""",
        "formulas": (
            ("a < 40.0", "near", "a",
             "r = (w.exp() - (w * -1.0).exp()) * 0.5", True),
            (None, "far", "a",
             "h = (w * 0.5).exp()\nr = (h * 0.5) * h", True),
        ),
    },
    "cosh": {
        "guards": f"""
        if v != v:
            y[i] = v
        elif a < {_TWO_M27}:
            y[i] = 1.0
        elif a > 710.5:
            y[i] = math.inf
""",
        "formulas": (
            ("a < 40.0", "near", "a",
             "r = (w.exp() + (w * -1.0).exp()) * 0.5", False),
            (None, "far", "a",
             "h = (w * 0.5).exp()\nr = (h * 0.5) * h", False),
        ),
    },
    "asin": {
        "guards": f"""
        if v != v:
            y[i] = v
        elif a > 1.0:
            y[i] = math.nan
        elif a == 1.0:
            y[i] = v * 1.5707963267948966
        elif a < {_TWO_M26}:
            y[i] = v
""",
        "formulas": (
            (None, "main", "a",
             "r = (w / ((1.0 - w) * (1.0 + w)).sqrt()).atan()", True),
        ),
    },
    "acos": {
        "guards": """
        if v != v:
            y[i] = v
        elif a > 1.0:
            y[i] = math.nan
        elif v == 1.0:
            y[i] = 0.0
        elif v == -1.0:
            y[i] = 3.141592653589793
""",
        "formulas": (
            (None, "main", "v",
             "r = ((1.0 - w) / (1.0 + w)).sqrt().atan() * 2.0", False),
        ),
    },
    "asinh": {
        "guards": f"""
        if v != v:
            y[i] = v
        elif a < {_TWO_M26}:
            y[i] = v
        elif a == math.inf:
            y[i] = v
""",
        "formulas": (
            (f"a < {_TWO_60}", "main", "a",
             "r = (w + (w * w + 1.0).sqrt()).log()", True),
            (None, "far", "a", "r = (w * 2.0).log()", True),
        ),
    },
    "acosh": {
        "guards": """
        if v != v:
            y[i] = v
        elif v < 1.0:
            y[i] = math.nan
        elif v == 1.0:
            y[i] = 0.0
        elif v == math.inf:
            y[i] = v
""",
        "formulas": (
            (f"v < {_TWO_60}", "main", "v",
             "r = (w + ((w - 1.0) * (w + 1.0)).sqrt()).log()", False),
            (None, "far", "v", "r = (w * 2.0).log()", False),
        ),
    },
    "atanh": {
        "guards": f"""
        if v != v:
            y[i] = v
        elif a > 1.0:
            y[i] = math.nan
        elif a == 1.0:
            y[i] = v * math.inf
        elif a < {_TWO_M27}:
            y[i] = v
""",
        "formulas": (
            (None, "main", "a",
             "r = ((1.0 + w) / (1.0 - w)).log() * 0.5", True),
        ),
    },
    # sigmoid(v) rounds to 1 above 36.74 and underflows to 0 below
    # -745.14; the guards take both ends past them.
    "sigmoid": {
        "guards": """
        if v != v:
            y[i] = v
        elif v > 40.0:
            y[i] = 1.0
        elif v < -750.0:
            y[i] = 0.0
""",
        "formulas": (
            ("v >= 0.0", "pos", "v",
             "r = 1.0 / ((w * -1.0).exp() + 1.0)", False),
            (None, "neg", "v", "e = w.exp()\nr = e / (e + 1.0)", False),
        ),
    },
}

#: Where each wide operation's argument binades are measured: the signs
#: the domain has and the binade exponents (frexp's ``e``: |v| in
#: [2**(e-1), 2**e)) up to its finite end.
_WIDE_BINS: dict[str, tuple[tuple[bool, ...], int, int, float]] = {
    # name: (signs measured (True = negative), lowest e, highest e, |v| cap)
    "sinh": ((False, True), -25, 10, 710.47),
    "cosh": ((False, True), -26, 10, 710.47),
    "asin": ((False, True), -25, 1, 1.0),
    "acos": ((False, True), -1073, 1, 1.0),
    "asinh": ((False, True), -25, 1024, 1.7976931348623157e308),
    "acosh": ((False,), 1, 1024, 1.7976931348623157e308),
    "atanh": ((False, True), -26, 1, 1.0),
    "sigmoid": ((False, True), -1073, 10, 750.0),
}

#: The widths a section may be measured at, narrowest first: one limb (plain
#: double arithmetic between correctly rounded cored calls -- no extra limb
#: where none is needed) up to the binary64 element's ``sensible_limit``,
#: past which an expansion stops being the right representation. A width is
#: compiled only while some bin is still unsettled (:func:`plan_widths`).
from .extended_precision import LIMB_ELEMENTS as _LIMB_ELEMENTS

_LADDER = tuple(range(1, int(_LIMB_ELEMENTS["float64"]["sensible_limit"]) + 1))

#: Where an operation's ladder stops short of ``_LADDER``, and why.
_WIDEST = {
    # cosh: widths 1-4 lowered in about 5 min; width 5 ran 6 h at full CPU
    # without finishing (pid 66268, 2026-11-28). Owner: skip w5.
    "cosh": 4,
}


def _one_limb_body(body: str) -> str:
    """A section body at ONE limb: plain double arithmetic.

    ``Precision.of(v, 1)`` is not that: the section lowering raises an Exp
    or Log to two limbs whatever the section declares. So each wide method
    call ``(expr).exp()`` becomes its cored call ``math.exp(expr)`` -- the
    correctly rounded double under ``signal_cores`` -- and the section's
    other arithmetic is the doubles' own.
    """

    import ast as _ast

    class _Calls(_ast.NodeTransformer):
        def visit_Call(self, node):
            self.generic_visit(node)
            if (isinstance(node.func, _ast.Attribute) and not node.args
                    and node.func.attr in {"exp", "log", "sqrt", "atan"}):
                return _ast.Call(
                    func=_ast.Attribute(_ast.Name("math", _ast.Load()),
                                        node.func.attr, _ast.Load()),
                    args=[node.func.value], keywords=[],
                )
            return node

    tree = _Calls().visit(_ast.parse(body))
    return _ast.unparse(_ast.fix_missing_locations(tree))

UNARY = tuple(_UNARY_BODIES) + tuple(_WIDE)
BINARY = tuple(_BINARY_BODIES)
OPERATIONS = UNARY + BINARY


def _wide_source(name: str, widths) -> str:
    """The kernel source of wide operation ``name``.

    ``widths`` is either one width (every section at it: the measuring
    kernel) or a map ``{(negative, e): width}`` from :func:`plan_widths`,
    whose runs become thresholds on ``|v|`` in the kernel itself, so the
    compiled loop chooses each element's width with no host pass.
    """

    entry = _WIDE[name]
    if isinstance(widths, int):
        used = {int(widths)}
    else:
        used = set(int(each) for each in widths.values()) or {max(_LADDER)}
    lines = ["", "import math",
             "from src.common.tensors.extended_precision import Precision", ""]
    for _condition, fid, _argument, body, _signed in entry["formulas"]:
        for width in sorted(used):
            lines += ["", f"def ct_{name}_{fid}_w{width}(v: float) -> float:"]
            if width == 1:
                lines += ["    w = v"]
                lines += [f"    {each}" for each in _one_limb_body(body).split("\n")]
                lines += ["    return r", ""]
            else:
                lines += [f"    w = Precision.of(v, {width})"]
                lines += [f"    {each}" for each in body.split("\n")]
                lines += ["    return r.collapse()", ""]

    def dispatch(fid, argument, indent):
        pad = " " * indent
        if isinstance(widths, int):
            return [f"{pad}s = ct_{name}_{fid}_w{int(widths)}({argument})"]
        out = []
        for negative, sign_test in ((True, "v < 0.0"), (False, None)):
            runs = []
            for (is_negative, exponent), width in sorted(widths.items()):
                if is_negative != negative:
                    continue
                if runs and runs[-1][1] == width:
                    runs[-1][0] = exponent
                else:
                    runs.append([exponent, width])
            if not runs:
                runs = [[None, max(used)]]
            inner = pad + ("    " if sign_test else "")
            body = []
            for index, (exponent, width) in enumerate(runs):
                call = f"s = ct_{name}_{fid}_w{width}({argument})"
                if index == len(runs) - 1 or exponent is None:
                    body += ([f"{inner}else:", f"{inner}    {call}"]
                             if index else [f"{inner}{call}"])
                else:
                    keyword = "if" if index == 0 else "elif"
                    body += [f"{inner}{keyword} a < {float(2.0 ** exponent)!r}:",
                             f"{inner}    {call}"]
            if sign_test:
                out += [f"{pad}if {sign_test}:", *body]
            else:
                out += ([f"{pad}else:", *[("    " + each) for each in body]]
                        if out else body)
        return out

    kernel = [f"def ct_{name}(x, y, n):", "    for i in range(n):",
              "        v = x[i]", "        a = abs(v)"]
    kernel += [each for each in entry["guards"].strip("\n").split("\n")]
    for condition, fid, argument, _body, signed in entry["formulas"]:
        if condition is None:
            kernel.append("        else:")
        else:
            kernel.append(f"        elif {condition}:")
        kernel += dispatch(fid, argument, 12)
        if signed:
            kernel += ["            if v < 0.0:", "                y[i] = -s",
                       "            else:", "                y[i] = s"]
        else:
            kernel.append("            y[i] = s")
    kernel.append("    return y")
    return "\n".join(lines + kernel) + "\n"


def kernel_source(name: str) -> str:
    """The authored compiler source of one kernel."""

    function = f"ct_{name}"
    if name in _UNARY_BODIES:
        header, read = f"def {function}(x, y, n):", "        v = x[i]"
        body = _UNARY_BODIES[name]
    elif name in _BINARY_BODIES:
        header = f"def {function}(a, b, y, n):"
        read = "        u = a[i]\n        w = b[i]"
        body = _BINARY_BODIES[name]
    else:
        raise KeyError(f"no contract transcendental kernel named {name!r}")
    return (
        "\nimport math\n\n"
        f"{header}\n"
        "    for i in range(n):\n"
        f"{read}\n"
        f"{body.strip(chr(10))}\n"
        "    return y\n"
    )


#: Where each operation's admission inputs are drawn: a modest domain, so
#: the bank's absolute admission tolerance asks only whether the compiler
#: was faithful to the program. Accuracy is a separate measurement.
_ADMISSION_DOMAIN: dict[str, tuple[float, float]] = {
    "exp": (-20.0, 20.0), "log": (1e-3, 1e3),
    "sin": (-10.0, 10.0), "cos": (-10.0, 10.0), "tan": (-1.5, 1.5),
    "atan": (-50.0, 50.0), "tanh": (-10.0, 10.0),
    "atan2": (-10.0, 10.0), "pow": (0.1, 4.0),
    "sinh": (-10.0, 10.0), "cosh": (-10.0, 10.0), "asin": (-0.99, 0.99),
    "acos": (-0.99, 0.99), "asinh": (-50.0, 50.0), "acosh": (1.01, 50.0),
    "atanh": (-0.99, 0.99), "sigmoid": (-20.0, 20.0),
}


def _oracle_reference(name: str, function: str):
    """The admission reference of a wide kernel: the exact function.

    A wide kernel's Python twin would run ``Precision`` element by element,
    which answers nothing the bank's question needs; the correctly rounded
    value (mpmath at 200 bits) is the program's meaning, so admission asks
    whether the compiled cell reproduces it on the admission domain.
    """

    def reference(x, y, n, _name=name):
        import mpmath

        mpmath.mp.prec = 200
        truth = _oracle(_name)
        for index in range(int(n)):
            y[index] = float(truth(mpmath.mpf(float(x[index]))))
        return y

    reference.__name__ = function
    return reference


def kernel_spec(name: str, mode: str | None = None, width: int | None = None):
    """The kernel bank's :class:`KernelSpec` for one operation.

    A wide operation's spec at ``width`` is its measuring kernel (every
    section at that width); without one it is the shipped kernel, whose
    widths come from :func:`plan_widths` under ``mode``.
    """

    from ...compiler.kernel_bank import KernelSpec

    low, high = _ADMISSION_DOMAIN[name]
    if name in _WIDE:
        widths = int(width) if width is not None else plan_widths(name, mode)
        source = _wide_source(name, widths)
        function = f"ct_{name}"
        spec_name = function if width is None else f"{function}_w{int(width)}"
        reference = _oracle_reference(name, function)
    else:
        source = kernel_source(name)
        function = spec_name = f"ct_{name}"
        namespace: dict[str, Any] = {}
        exec(compile(source, f"<contract-transcendental {name}>", "exec"),
             namespace)
        reference = namespace[function]
    if name in _BINARY_BODIES:
        def example_inputs(sizes, rng, _low=low, _high=high):
            count = int(sizes["n"])
            return {
                "a": rng.uniform(_low, _high, count),
                "b": rng.uniform(-3.0, 3.0, count),
                "y": np.zeros(count), "n": count,
            }

        order, extents = ("a", "b", "y", "n"), {
            "a": ("n",), "b": ("n",), "y": ("n",),
        }
    else:
        def example_inputs(sizes, rng, _low=low, _high=high):
            count = int(sizes["n"])
            return {
                "x": rng.uniform(_low, _high, count),
                "y": np.zeros(count), "n": count,
            }

        order, extents = ("x", "y", "n"), {"x": ("n",), "y": ("n",)}
    return KernelSpec(
        name=spec_name, source=source, function_name=function,
        reference=reference, parameter_order=order,
        size_parameters=("n",), example_inputs=example_inputs,
        extents=extents,
    )


#: The modes whose contract routes transcendentals to signal cores, in the
#: order the native dispatch numbers them.
MODES = ("scientific", "stochastic")


def bank_root(mode: str) -> Path:
    """One bank per numeric mode: the mode is part of what a cell IS."""

    from .accelerator_backends.artifact_cache import repository_cache_root

    return repository_cache_root() / "contract_transcendentals" / str(mode)


_BANKS: dict[str, Any] = {}


def _bank(mode: str):
    from ...compiler.kernel_bank import KernelBank

    bank = _BANKS.get(mode)
    if bank is None:
        bank = _BANKS[mode] = KernelBank(bank_root(mode), {
            f"ct_{each}": kernel_spec(each)
            for each in OPERATIONS if each not in _WIDE
        })
    return bank


#: Nonzero while a cell is being lowered and admitted. The compiler's own
#: tensor arithmetic during that build is not eager user math under the
#: contract -- it is the build -- and routing it back into the bank would
#: ask the cell being built to build itself.
_BUILDING = 0


def cell(spec_name: str, mode: str, spec=None):
    """The admitted C-lane cell ``spec_name`` under ``mode``, built on miss.

    C, because the cell's source is what the eager C backend links
    (:func:`native_units`); the bank's admission builds and verifies that
    same translation unit first.
    """

    from ...compiler.ssa_call_input_adapters import numeric_mode_scope

    global _BUILDING
    bank = _bank(mode)
    if spec is not None:
        bank.specs[spec_name] = spec
    _BUILDING += 1
    try:
        with numeric_mode_scope(mode):
            return bank.get(spec_name, backend="c", compile_missing=True)
    finally:
        _BUILDING -= 1


# --------------------------------------------------------------------------
# Precision bins: the width each argument region needs, measured


def _bin_samples(name: str, per_bin: int, seed: int = 11):
    """``{(negative, e): points}`` over ``name``'s measured binades."""

    signs, low, high, cap = _WIDE_BINS[name]
    rng = np.random.default_rng(seed)
    bins = {}
    for negative in signs:
        for exponent in range(int(low), int(high) + 1):
            start = math.ldexp(0.5, exponent)
            if start > cap:
                continue
            # The top binade (e = 1024) ends at 2**1024, which is not a double.
            stop = cap if exponent >= 1024 else min(math.ldexp(1.0, exponent), cap)
            mantissas = rng.uniform(0.0, 1.0, int(per_bin))
            points = np.concatenate(([start], start + (stop - start) * mantissas))
            points = points[points <= cap]
            bins[(bool(negative), int(exponent))] = -points if negative else points
    return bins


def _map_path(name: str, mode: str) -> Path:
    return bank_root(mode) / "precision_maps" / f"{name}.json"


def _map_fingerprint(name: str, per_bin: int, ladder=_LADDER) -> str:
    import hashlib
    import json as _json

    entry = _WIDE[name]
    payload = _json.dumps({
        "guards": entry["guards"], "formulas": [list(each) for each in entry["formulas"]],
        "bins": list(_WIDE_BINS[name]), "ladder": list(ladder),
        "per_bin": int(per_bin),
    }, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def plan_widths(name: str, mode: str, per_bin: int = 24, widest: int | None = None) -> dict:
    """The narrowest width per argument bin that is 0 ulp on every sample.

    The bins are (sign, binade) of the argument. Progressive, narrowest
    first: one limb is compiled and scored on every bin against the
    correctly rounded value, and each bin it settles takes one limb. Only
    while some bin is unsettled is the next width compiled, up the ladder,
    so no limb is spent where none is needed and no wider cell is built
    that no bin asks for. A bin the widest width tried still does not
    settle takes that width and is recorded as ``unsettled`` with its
    count -- reported, never hidden. ``widest`` stops the ladder early
    (cosh's five-limb lowering did not finish in six hours, 2026-11-28);
    the bins it leaves open are the ones listed as unsettled. The map is
    stored beside the bank, keyed by everything that decides it, and read
    back while that holds.
    """

    import json as _json

    if widest is None:
        widest = _WIDEST.get(name)
    ladder = tuple(w for w in _LADDER if widest is None or w <= int(widest))
    path = _map_path(name, mode)
    fingerprint = _map_fingerprint(name, per_bin, ladder)
    if path.is_file():
        held = _json.loads(path.read_text(encoding="utf-8"))
        if held.get("fingerprint") == fingerprint:
            return {(bool(n), int(e)): int(w) for n, e, w in held["widths"]}
    import mpmath

    mpmath.mp.prec = 200
    truth_of = _oracle(name)
    bins = _bin_samples(name, per_bin)
    keys = sorted(bins)
    points = np.concatenate([bins[key] for key in keys])
    truth = np.array([float(truth_of(mpmath.mpf(float(each)))) for each in points])
    owners = np.concatenate([[index] * len(bins[key])
                             for index, key in enumerate(keys)])
    wrong_at, widths = {}, {}
    for width in ladder:
        built = cell(f"ct_{name}_w{width}", mode, kernel_spec(name, mode, width))
        produced = np.asarray(built.run({
            "x": points.copy(), "y": np.zeros_like(points), "n": int(points.size),
        }), dtype=np.float64)
        same = (produced == truth) | (np.isnan(produced) & np.isnan(truth))
        wrong_at[width] = np.bincount(owners[~same], minlength=len(keys))
        for index, key in enumerate(keys):
            if key not in widths and wrong_at[width][index] == 0:
                widths[key] = width
        if len(widths) == len(keys):
            break
    # A bin no width settles takes the NARROWEST width with its fewest wrong:
    # a wider one that is no better buys nothing (cosh at +-2**-26 was 1
    # wrong at widths 2, 3 and 4 alike, 2026-11-28).
    unsettled = []
    for index, key in enumerate(keys):
        if key not in widths:
            fewest = min(int(wrong_at[w][index]) for w in wrong_at)
            widths[key] = min(w for w in wrong_at if int(wrong_at[w][index]) == fewest)
            unsettled.append([*key, fewest])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_json.dumps({
        "fingerprint": fingerprint, "operation": name, "mode": mode,
        "per_bin": int(per_bin),
        "widths": [[n, e, w] for (n, e), w in sorted(widths.items())],
        "unsettled": unsettled,
        "wrong_by_width": {str(w): int(wrong_at[w].sum()) for w in wrong_at},
        "points": int(points.size),
    }, indent=1), encoding="utf-8")
    return widths


def operation_cell(name: str, mode: str):
    """The shipped cell of ``name`` under ``mode``."""

    if name in _WIDE:
        return cell(f"ct_{name}", mode, kernel_spec(name, mode))
    return cell(f"ct_{name}", mode)


# --------------------------------------------------------------------------
# The native units the eager C backend links


_C_TYPES = {"int64": "int64_t", "int32": "int32_t", "float64": "double",
            "uint8": "uint8_t", "bool": "uint8_t"}


def _wrapper(name: str, mode: str, built) -> str:
    """``ctensor_contract_<mode>_<name>``: the cell's ABI from flat buffers.

    The public buffers are the cell's own (``id_by_name``); every sequence
    formal's length and capacity cells take ``n`` and its status starts
    clear (``_sequence_slots``, exactly as the bank's runner seats them);
    every other buffer the ABI lists starts zeroed at its declared shape,
    which is what ``prepare_artifact_execution`` allocates.
    """

    abi = built.native.runtime_abi()
    ids = built.id_by_name
    binary = name in _BINARY_BODIES
    fed = {ids["n"]: "&count", ids["y"]: "(void *)y"}
    if binary:
        fed.update({ids["a"]: "(void *)a", ids["b"]: "(void *)b"})
    else:
        fed[ids["x"]] = "(void *)x"
    seeded = {}
    for _parameter, length_id, capacity_id, status_id in built._sequence_slots():
        seeded[int(length_id)] = "n"
        seeded[int(capacity_id)] = "n"
        if status_id is not None:
            seeded[int(status_id)] = "0"
    declarations, slots = [], []
    for buffer in abi["buffers"]:
        value_id = int(buffer["value_id"])
        if value_id in fed:
            slots.append(fed[value_id])
            continue
        count = 1
        for extent in (buffer["shape"] or ()):
            count *= int(extent)
        declarations.append(
            f"    {_C_TYPES[buffer['dtype']]} slot{buffer['index']}"
            f"[{max(count, 1)}] = {{{seeded.get(value_id, '0')}}};"
        )
        slots.append(f"(void *)slot{buffer['index']}")
    operands = ("const double *a, const double *b" if binary
                else "const double *x")
    return "\n".join((
        f"void {abi['entry']}(void **buffers, long long *extents);",
        f"static void ctensor_contract_{mode}_{name}({operands}, double *y, int64_t n) {{",
        "    int64_t count = n;",
        *declarations,
        f"    void *buffers[{len(slots)}] = {{ {', '.join(slots)} }};",
        f"    {abi['entry']}(buffers, 0);",
        "}",
    ))


#: The ctensor opcode each operation answers, by the header's own names.
_OPCODES = {name: f"CT_OP_{name.upper()}" for name in OPERATIONS}


def native_units(mode: str) -> Path:
    """Write ``mode``'s compiled cells as C units for the ctensor library.

    Every operation's admitted C-lane cell is written as its own
    translation unit with its wrapper, under the accelerator cache. The
    dispatch that ``ctensor_ops`` calls by opcode is regenerated by
    :func:`write_dispatch` over every mode written so far.
    """

    directory = native_directory() / mode
    directory.mkdir(parents=True, exist_ok=True)
    for name in OPERATIONS:
        built = operation_cell(name, mode)
        (directory / f"ct_{name}.c").write_text(
            built.native.source + "\n\n#include <stdint.h>\n"
            + _wrapper(name, mode, built) + "\n"
            + _dispatch_entry(name, mode) + "\n",
            encoding="utf-8",
        )
    (directory / "complete").write_text("", encoding="utf-8")
    write_dispatch()
    return directory


def _dispatch_entry(name: str, mode: str) -> str:
    """The unit's one exported name, called by the generated dispatch."""

    binary = name in _BINARY_BODIES
    operands = ("const double *a, const double *b" if binary
                else "const double *a")
    forwarded = "a, b" if binary else "a"
    return (
        f"void ctensor_contract_entry_{mode}_{name}({operands}, double *y, int64_t n) {{\n"
        f"    ctensor_contract_{mode}_{name}({forwarded}, y, n);\n}}"
    )


def native_directory() -> Path:
    from .accelerator_backends.artifact_cache import repository_cache_root

    return repository_cache_root() / "contract_transcendentals" / "native"


def built_modes() -> tuple[str, ...]:
    return tuple(mode for mode in MODES
                 if (native_directory() / mode / "complete").is_file())


def write_dispatch() -> Path:
    """``ctensor_contract_unary``/``_binary``: (mode, opcode) -> cell.

    Returns 1 when the cell exists and ran, 0 when the mode or opcode has
    no cell in this library (the caller then builds it).
    """

    lines = ["#include <stdint.h>", '#include "ctensor_ops.h"', ""]
    modes = built_modes()
    for mode in modes:
        for name in OPERATIONS:
            binary = name in _BINARY_BODIES
            operands = ("const double *a, const double *b" if binary
                        else "const double *a")
            lines.append(
                f"void ctensor_contract_entry_{mode}_{name}({operands}, double *y, int64_t n);"
            )
    for binary in (False, True):
        signature = ("int ctensor_contract_binary(int mode, int op, const double *a, "
                     "const double *b, double *y, int64_t n)" if binary else
                     "int ctensor_contract_unary(int mode, int op, const double *a, "
                     "double *y, int64_t n)")
        lines += ["", signature + " {"]
        for mode in modes:
            lines.append(f"    if (mode == {MODES.index(mode)}) {{")
            lines.append("        switch (op) {")
            for name in OPERATIONS:
                if (name in _BINARY_BODIES) != binary:
                    continue
                forwarded = "a, b" if binary else "a"
                lines.append(
                    f"        case {_OPCODES[name]}: ctensor_contract_entry_{mode}_{name}({forwarded}, y, n); return 1;"
                )
            lines += ["        default: return 0;", "        }", "    }"]
        lines += ["    return 0;", "}"]
    path = native_directory() / "ctensor_contract_dispatch.c"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def native_sources() -> tuple[Path, ...]:
    """Every contract C unit the ctensor library links, dispatch first."""

    dispatch = native_directory() / "ctensor_contract_dispatch.c"
    if not dispatch.is_file():
        dispatch = write_dispatch()
    units = [dispatch]
    for mode in built_modes():
        units += sorted((native_directory() / mode).glob("ct_*.c"))
    return tuple(units)


def evaluate(name: str, mode: str, *operands: np.ndarray) -> np.ndarray:
    """Run ``name`` elementwise over float64 ``operands`` under ``mode``,
    natively, through the ctensor library's dispatch.

    Binary operands must already share one shape (the caller broadcasts).
    """

    from .accelerator_backends import c_backend

    arrays = [np.ascontiguousarray(np.asarray(each, dtype=np.float64))
              for each in operands]
    shape = arrays[0].shape
    count = int(arrays[0].size)
    out = np.zeros(shape)
    if count == 0:
        return out
    c_backend.contract_call(name, mode, out, *arrays)
    return out


def active_mode() -> str | None:
    """The numeric mode when its contract routes transcendentals to signal
    cores, else ``None`` (``compute``: the backend's own library)."""

    if _BUILDING:
        return None
    from ...compiler.ssa_call_input_adapters import (
        active_numeric_mode, transcendental_policy,
    )

    mode = active_numeric_mode()
    return mode if transcendental_policy(mode) == "signal_cores" else None


#: What the eager backends route. ``sqrt`` is not a kernel here: IEEE 754
#: requires it correctly rounded, so every backend's own square root already
#: is the contract's answer.
ROUTED = frozenset(OPERATIONS)


def route(name: str, host: Callable[..., Any] | None, *operands):
    """``host(*operands)`` under ``compute``; the compiled kernel under
    ``signal_cores``.

    Operands are arrays or scalars with NumPy broadcasting. Complex operands
    have no signal core and stay on the host. A float32 operand set is
    computed as float64 and rounded once back to float32.
    """

    mode = active_mode() if name in ROUTED else None
    if mode is None:
        if host is None:
            raise ValueError(
                f"{name}: the numeric contract does not route it here and no "
                "host function was given"
            )
        return host(*operands)
    arrays = [np.asarray(each) for each in operands]
    if any(np.iscomplexobj(each) for each in arrays):
        if host is None:
            raise TypeError(f"{name}: complex operands have no signal core")
        return host(*operands)
    single = all(each.dtype == np.float32 for each in arrays
                 if np.issubdtype(each.dtype, np.floating))
    single = single and any(each.dtype == np.float32 for each in arrays)
    widened = np.broadcast_arrays(*(each.astype(np.float64) for each in arrays))
    result = evaluate(name, mode, *widened)
    return result.astype(np.float32) if single else result


def log_softmax(values, dim: int) -> np.ndarray:
    """``log_softmax`` along ``dim`` from the contract's exp and log.

    ``x - max`` keeps every exponent at or below zero; the log of the sum is
    taken once and subtracted, rather than the log of each quotient.
    """

    values = np.asarray(values, dtype=np.float64)
    shifted = values - np.max(values, axis=dim, keepdims=True)
    total = np.sum(route("exp", np.exp, shifted), axis=dim, keepdims=True)
    return shifted - route("log", np.log, total)


# --------------------------------------------------------------------------
# Measurement: what each cell delivers against exact truth


def _oracle(name: str):
    import mpmath

    table = {
        "exp": mpmath.exp, "log": mpmath.log,
        "sin": mpmath.sin, "cos": mpmath.cos, "tan": mpmath.tan,
        "atan": mpmath.atan, "tanh": mpmath.tanh,
        "sinh": mpmath.sinh, "cosh": mpmath.cosh, "asin": mpmath.asin,
        "acos": mpmath.acos, "asinh": mpmath.asinh, "acosh": mpmath.acosh,
        "atanh": mpmath.atanh,
        "sigmoid": lambda value: 1 / (1 + mpmath.exp(-value)),
        "atan2": mpmath.atan2, "pow": mpmath.power,
    }
    return table[name]


#: Measurement domains: the whole representable range a function is
#: interesting over, plus its hard arguments.
_MEASURE_DOMAIN: dict[str, Callable[[np.random.Generator, int], tuple]] = {
    "exp": lambda r, n: (np.concatenate([
        r.uniform(-708.0, 709.7, n), [192.9234597167931, 534.707910443053]]),),
    "log": lambda r, n: (np.concatenate([
        np.exp(r.uniform(-708.0, 709.0, n)), 1.0 + r.uniform(-1e-8, 1e-8, 64),
        [1.0000000000000002]]),),
    "sin": lambda r, n: (np.concatenate([
        r.uniform(-10.0, 10.0, n // 2), r.uniform(-1e22, 1e22, n // 2),
        [1e22]]),),
    "cos": lambda r, n: (np.concatenate([
        r.uniform(-10.0, 10.0, n // 2), r.uniform(-1e22, 1e22, n // 2),
        [1e22]]),),
    "tan": lambda r, n: (np.concatenate([
        r.uniform(-10.0, 10.0, n // 2), r.uniform(-1e15, 1e15, n // 2),
        [1.5707963267948966]]),),
    "atan": lambda r, n: (np.concatenate([
        r.uniform(-4.0, 4.0, n // 2), np.exp(r.uniform(-30.0, 600.0, n // 2))]),),
    "tanh": lambda r, n: (r.uniform(-25.0, 25.0, n),),
    "sinh": lambda r, n: (np.concatenate([r.uniform(-3.0, 3.0, n // 2),
        r.uniform(-710.0, 710.0, n // 2), r.uniform(-1e-6, 1e-6, 64)]),),
    "cosh": lambda r, n: (np.concatenate([r.uniform(-3.0, 3.0, n // 2),
        r.uniform(-710.0, 710.0, n // 2)]),),
    "asin": lambda r, n: (np.concatenate([r.uniform(-1.0, 1.0, n),
        r.uniform(-1e-6, 1e-6, 64)]),),
    "acos": lambda r, n: (np.concatenate([r.uniform(-1.0, 1.0, n),
        1.0 - r.uniform(0.0, 1e-8, 64)]),),
    "asinh": lambda r, n: (np.concatenate([r.uniform(-3.0, 3.0, n // 2),
        np.exp(r.uniform(-30.0, 700.0, n // 2))]),),
    "acosh": lambda r, n: (np.concatenate([1.0 + np.exp(r.uniform(-40.0, 1.0, n // 2)),
        np.exp(r.uniform(0.0, 700.0, n // 2))]),),
    "atanh": lambda r, n: (np.concatenate([r.uniform(-1.0, 1.0, n),
        1.0 - np.exp(r.uniform(-36.0, -1.0, 64))]),),
    "sigmoid": lambda r, n: (r.uniform(-740.0, 740.0, n),),
    "atan2": lambda r, n: (r.uniform(-10.0, 10.0, n), r.uniform(-10.0, 10.0, n)),
    "pow": lambda r, n: (
        np.concatenate([np.exp(r.uniform(-5.0, 5.0, n)), -np.exp(r.uniform(-5.0, 5.0, 64))]),
        np.concatenate([r.uniform(-60.0, 60.0, n), np.round(r.uniform(-40.0, 40.0, 64))])),
}


def measure(name: str, mode: str, samples: int = 2000,
            seed: int = 7) -> dict:
    """Count how far each result of ``name`` lands from the correctly
    rounded double, in ulps, over the operation's measurement domain.

    The reference is mpmath at 200 bits, rounded once to binary64: the
    correctly rounded value. ``host`` scores NumPy (the host libm) on the
    same points, for scale.
    """

    import mpmath

    mpmath.mp.prec = 200
    rng = np.random.default_rng(seed)
    operands = _MEASURE_DOMAIN[name](rng, int(samples))
    function = _oracle(name)
    truth = np.array([
        float(function(*(mpmath.mpf(float(each)) for each in point)))
        for point in zip(*operands)
    ])
    produced = evaluate(name, mode, *operands)
    hosts = {"atan": np.arctan, "atan2": np.arctan2, "pow": np.power,
             "asin": np.arcsin, "acos": np.arccos, "asinh": np.arcsinh,
             "acosh": np.arccosh, "atanh": np.arctanh,
             "sigmoid": lambda v: 1.0 / (1.0 + np.exp(-v))}
    host = hosts.get(name, getattr(np, name, None))(*operands)

    def ulps(values):
        finite = np.isfinite(truth) & (truth != 0.0)
        spacing = np.spacing(np.abs(truth[finite]))
        return np.abs(values[finite] - truth[finite]) / spacing

    ours, theirs = ulps(produced), ulps(np.asarray(host, dtype=np.float64))
    return {
        "operation": name, "mode": mode, "points": int(truth.size),
        "wrong": int(np.sum(produced != truth)),
        "max_ulps": float(ours.max()) if ours.size else 0.0,
        "host_wrong": int(np.sum(host != truth)),
        "host_max_ulps": float(theirs.max()) if theirs.size else 0.0,
    }


__all__ = [
    "BINARY", "OPERATIONS", "ROUTED", "UNARY", "active_mode",
    "bank_root", "evaluate", "kernel_source", "kernel_spec", "log_softmax",
    "measure", "route", "variant",
]
