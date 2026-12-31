"""Spectral T4 wave laws lowered through the repository's symbolic compiler.

Each law acts on columns of independent frequency bins, aperture pixels, or
Jones samples. The FFT, arena ownership, and optical path scheduling remain
with Spectral's T4 implementation. These equations match the arithmetic in
``spectral-analyzer/csrc/kernels/wave_t4.cpp``; domain selection is explicit so
an evanescent bin never evaluates the propagating square root (or vice versa).
"""

from __future__ import annotations

from pathlib import Path

import sympy as sp

from .native_package import piece_from_law
from .symbolic_equation_compiler import compile_sympy_equations


TAU = sp.Float("6.283185307179586476925286766559")


def _symbols(*names: str) -> tuple[sp.Symbol, ...]:
    return tuple(sp.Symbol(name, real=True) for name in names)


def wave_equations() -> dict[str, tuple[sp.Equality, ...]]:
    """The authored T4 arithmetic, split at the source's physical domains."""

    ar, ai, kx, ky, wavelength, distance, direction = _symbols(
        "ar", "ai", "kx", "ky", "wavelength", "distance", "direction")
    kz2 = (TAU / wavelength) ** 2 - kx ** 2 - ky ** 2
    phase = distance * sp.sqrt(kz2)
    transfer_re = sp.cos(phase)
    transfer_im = direction * sp.sin(phase)
    propagating = (
        sp.Eq(sp.Symbol("out_re"), ar * transfer_re - ai * transfer_im,
              evaluate=False),
        sp.Eq(sp.Symbol("out_im"), ar * transfer_im + ai * transfer_re,
              evaluate=False),
    )

    # The caller supplies positive -kz2 for bins selected by kz2 < 0.
    gap, = _symbols("gap")
    decay = sp.exp(-distance * sp.sqrt(gap))
    evanescent = (
        sp.Eq(sp.Symbol("out_re"), ar * decay, evaluate=False),
        sp.Eq(sp.Symbol("out_im"), ai * decay, evaluate=False),
    )

    real_index, background_index, imaginary_index = _symbols(
        "real_index", "background_index", "imaginary_index")
    phase = direction * (TAU / wavelength) * (
        real_index - background_index) * distance
    attenuation = sp.exp(-TAU * imaginary_index * distance / wavelength)
    material_re = attenuation * sp.cos(phase)
    material_im = attenuation * sp.sin(phase)
    aperture = (
        sp.Eq(sp.Symbol("out_re"), ar * material_re - ai * material_im,
              evaluate=False),
        sp.Eq(sp.Symbol("out_im"), ar * material_im + ai * material_re,
              evaluate=False),
    )

    sr, si, pr, pi, a_re, a_im, b_re, b_im, c_re, c_im, d_re, d_im = _symbols(
        "sr", "si", "pr", "pi", "a_re", "a_im", "b_re", "b_im",
        "c_re", "c_im", "d_re", "d_im")
    jones = (
        sp.Eq(sp.Symbol("out_s_re"), a_re * sr - a_im * si + b_re * pr - b_im * pi,
              evaluate=False),
        sp.Eq(sp.Symbol("out_s_im"), a_re * si + a_im * sr + b_re * pi + b_im * pr,
              evaluate=False),
        sp.Eq(sp.Symbol("out_p_re"), c_re * sr - c_im * si + d_re * pr - d_im * pi,
              evaluate=False),
        sp.Eq(sp.Symbol("out_p_im"), c_re * si + c_im * sr + d_re * pi + d_im * pr,
              evaluate=False),
    )
    return {
        "angular_propagating": propagating,
        "angular_evanescent": evanescent,
        "aperture_material": aperture,
        "jones_interface": jones,
    }


def film_equations() -> dict[str, tuple[sp.Equality, ...]]:
    """A stack of uniform plane layers (a coating) at one in-plane wavenumber kx.

    Start at the exit medium (``film_substrate_*``), apply one ``film_layer_*`` per
    layer from the exit side back to the entrance, and close with ``film_exit_*``. The
    columns are the tangential fields (b, c) and their derivatives in kx, so the exit law
    also gives how far the reflected and transmitted light walks sideways inside the
    stack. ``_s``/``_p`` are the two polarizations; ``_gap`` layers are the domain
    kx > index * k0, where the layer's field decays. Entrance and exit media propagate,
    and no layer absorbs. ``direction`` is the module's phase sign.
    """

    kx, wavelength, index, thickness, direction = _symbols(
        "kx", "wavelength", "index", "thickness", "direction")
    names = ("b_re", "b_im", "c_re", "c_im", "db_re", "db_im", "dc_re", "dc_im")
    b_re, b_im, c_re, c_im, db_re, db_im, dc_re, dc_im = _symbols(*names)
    k0 = TAU / wavelength
    kz = sp.sqrt((index * k0) ** 2 - kx ** 2)
    gap = sp.sqrt(kx ** 2 - (index * k0) ** 2)
    admittance = {"s": kz / k0, "p": index ** 2 * k0 / kz}

    def layer(keep, from_c, from_b):
        """b' = keep b + i from_c c, c' = keep c + i from_b b, and their kx derivatives."""
        dkeep, dfrom_c, dfrom_b = (sp.diff(x, kx) for x in (keep, from_c, from_b))
        values = (
            keep * b_re - from_c * c_im,
            keep * b_im + from_c * c_re,
            keep * c_re - from_b * b_im,
            keep * c_im + from_b * b_re,
            dkeep * b_re + keep * db_re - dfrom_c * c_im - from_c * dc_im,
            dkeep * b_im + keep * db_im + dfrom_c * c_re + from_c * dc_re,
            dkeep * c_re + keep * dc_re - dfrom_b * b_im - from_b * db_im,
            dkeep * c_im + keep * dc_im + dfrom_b * b_re + from_b * db_re,
        )
        return tuple(sp.Eq(sp.Symbol("out_" + name), value, evaluate=False)
                     for name, value in zip(names, values))

    result = {}
    exit_index, = _symbols("exit_index")
    for polarization, eta in admittance.items():
        result[f"film_substrate_{polarization}"] = (
            sp.Eq(sp.Symbol("out_c_re"), eta, evaluate=False),
            sp.Eq(sp.Symbol("out_dc_re"), sp.diff(eta, kx), evaluate=False),
        )
        wave = sp.sin(kz * thickness)
        result[f"film_layer_{polarization}"] = layer(
            sp.cos(kz * thickness), -direction * wave / eta, -direction * wave * eta)

        # (eta0 b - c) / (eta0 b + c), its power, and the sideways walk -d(phase)/dkx
        deta = sp.diff(eta, kx)
        n_re, n_im = eta * b_re - c_re, eta * b_im - c_im
        d_re, d_im = eta * b_re + c_re, eta * b_im + c_im
        dn_re, dn_im = deta * b_re + eta * db_re - dc_re, deta * b_im + eta * db_im - dc_im
        dd_re, dd_im = deta * b_re + eta * db_re + dc_re, deta * b_im + eta * db_im + dc_im
        n2, d2 = n_re ** 2 + n_im ** 2, d_re ** 2 + d_im ** 2
        turn_n = (dn_im * n_re - dn_re * n_im) / n2
        turn_d = (dd_im * d_re - dd_re * d_im) / d2
        exit_eta = eta.subs(index, exit_index)
        result[f"film_exit_{polarization}"] = tuple(
            sp.Eq(sp.Symbol(name), value, evaluate=False) for name, value in (
                ("r_re", (n_re * d_re + n_im * d_im) / d2),
                ("r_im", (n_im * d_re - n_re * d_im) / d2),
                ("t_re", 2 * eta * d_re / d2),
                ("t_im", -2 * eta * d_im / d2),
                ("reflected", n2 / d2),
                ("transmitted", 4 * eta * exit_eta / d2),
                ("walk_r", -direction * (turn_n - turn_d)),
                ("walk_t", direction * turn_d)))
    grow, decay = sp.exp(gap * thickness), sp.exp(-gap * thickness)
    wave, spread = (grow - decay) / 2, (grow + decay) / 2
    result["film_gap_s"] = layer(
        spread, -direction * k0 * wave / gap, direction * gap * wave / k0)
    result["film_gap_p"] = layer(
        spread, direction * gap * wave / (index ** 2 * k0),
        -direction * index ** 2 * k0 * wave / gap)
    return result


def compile_wave_kernel(kind: str, batch: int, *, directory: Path | str):
    """Compile one named law as a native batch kernel via AbstractTensor/SSA."""

    equations = {**wave_equations(), **film_equations()}
    if kind not in equations:
        raise KeyError(kind)
    if batch < 1:
        raise ValueError("wave kernel batch must be positive")
    name = f"spectral_wave_{kind}"
    compilation = compile_sympy_equations(equations[kind], name=name,
                                          dtype="float64")
    return piece_from_law(compilation, name, batch, directory=directory)


def compile_wave_compute_shader(kind: str, *, local_size: int = 64):
    """Emit the same law's f32 scalar SSA as a deployable GPU shader.

    The f64 native pieces above preserve T4's transfer-table arithmetic. GPU
    transcendental operations require f32 in the current SPIR-V backend; the
    artifact reports any unsupported operation instead of narrowing itself.
    """

    from .ssa_spirv_backend import emit_deployable_compute_shader

    equations = {**wave_equations(), **film_equations()}
    if kind not in equations:
        raise KeyError(kind)
    name = f"spectral_wave_{kind}_f32"
    compiled = compile_sympy_equations(equations[kind], name=name,
                                       dtype="float32")
    values = {
        instruction.res.id: instruction.res
        for block in compiled.function.blocks.values()
        for instruction in block.instrs
        if instruction.res is not None
    }
    outputs = tuple(values[compiled.output_ids[str(eq.lhs)]]
                    for eq in equations[kind])
    return emit_deployable_compute_shader(
        compiled.function, outputs=outputs, dtype="float32",
        local_size=local_size, name=name, module=compiled.module)


def publish_wave_products(directory: Path | str) -> dict[str, Path]:
    """Publish the four deployable products with the existing shader records."""

    from .shader_deployment import publish_spirv_product

    root = Path(directory)
    products = {}
    for kind in wave_equations():
        product = publish_spirv_product(root / kind,
                                        compile_wave_compute_shader(kind))
        if product.module_path is None:
            raise RuntimeError(f"{kind}: no validated SPIR-V product")
        products[kind] = product.module_path
    return products


__all__ = ["TAU", "wave_equations", "film_equations", "compile_wave_kernel",
           "compile_wave_compute_shader", "publish_wave_products"]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    for name, path in publish_wave_products(args.output).items():
        print(f"{name}\t{path}")
