"""Thin-film laws, compiled, against Airy's recursion over the same stack of interfaces."""

import numpy as np
import pytest

from src.compiler.spectral_wave_laws import (
    compile_wave_compute_shader, compile_wave_kernel, film_equations)

WAVELENGTH = np.array([450e-9, 532e-9, 560e-9, 650e-9])


def quarter_wave_stack(centre, angle, pairs=8, high=2.40, low=1.46):
    """(index, thickness) from the entrance side: quarter waves at one wavelength and angle."""
    layers = []
    for _ in range(pairs):
        for index in (high, low):
            layers.append((index, centre / (4 * np.sqrt(index ** 2 - np.sin(angle) ** 2))))
    return layers


STACKS = {
    "mirror_45deg": (1., 1.52, np.radians(45), quarter_wave_stack(620e-9, np.radians(45))),
    "air_gap_in_glass": (1.52, 1.52, np.radians(48), [(1., 120e-9)]),
}


def airy(kx, wavelength, entrance, exit_, layers, polarization, direction):
    """Reflection and transmission summed interface by interface, from the exit side."""
    k0 = 2 * np.pi / wavelength
    media = [entrance, *(n for n, _ in layers), exit_]
    kz = [np.sqrt((n * k0) ** 2 - kx ** 2 + 0j) for n in media]
    eta = [q / k0 if polarization == "s" else n ** 2 * k0 / q for n, q in zip(media, kz)]
    r, t = 0., 1.
    for i in reversed(range(len(media) - 1)):
        single = (eta[i] - eta[i + 1]) / (eta[i] + eta[i + 1])
        through = 2 * eta[i] / (eta[i] + eta[i + 1])
        phase = np.exp(1j * kz[i + 1] * layers[i][1]) if i < len(layers) else 1.
        around = 1 + single * r * phase ** 2
        r, t = (single + r * phase ** 2) / around, through * t * phase / around
    power = np.real(eta[-1]) / np.real(eta[0]) * abs(t) ** 2
    return (r, t, power) if np.all(direction > 0) else (np.conj(r), np.conj(t), power)


@pytest.mark.parametrize("polarization", ("s", "p"))
@pytest.mark.parametrize("stack", STACKS)
def test_film_matches_airy_recursion(tmp_path, stack, polarization):
    entrance, exit_, angle, layers = STACKS[stack]
    batch = len(WAVELENGTH)
    pieces = {kind: compile_wave_kernel(f"film_{kind}_{polarization}", batch, directory=tmp_path / kind)
              for kind in ("substrate", "layer", "gap", "exit")}

    def law(kind, **values):
        piece = pieces[kind]
        return piece(*(np.broadcast_to(np.float64(values[n]), batch).copy()
                       for n in piece.argument_names))

    kx = entrance * 2 * np.pi / WAVELENGTH * np.sin(angle)
    for direction in (1., -1.):
        shared = dict(kx=kx, wavelength=WAVELENGTH)
        c, dc = law("substrate", index=exit_, **shared)
        field = [np.ones(batch), 0., c, 0., 0., 0., dc, 0.]
        names = ("b_re", "b_im", "c_re", "c_im", "db_re", "db_im", "dc_re", "dc_im")
        for index, thickness in reversed(layers):
            domain = "layer" if index > entrance * np.sin(angle) else "gap"
            field = law(domain, index=index, thickness=thickness, direction=direction,
                        **shared, **dict(zip(names, field)))
        r_re, r_im, t_re, t_im, reflected, transmitted, walk_r, walk_t = law(
            "exit", index=entrance, exit_index=exit_, direction=direction,
            **shared, **dict(zip(names, field)))

        def reference(k):
            return airy(k, WAVELENGTH, entrance, exit_, layers, polarization, direction)
        r, t, power = reference(kx)
        np.testing.assert_allclose(r_re + 1j * r_im, r, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(t_re + 1j * t_im, t, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(transmitted, power, rtol=1e-10)
        np.testing.assert_allclose(reflected + transmitted, 1., rtol=1e-12)
        step = 1e-5 * kx
        for walk, part in ((walk_r, 0), (walk_t, 1)):
            turn = np.angle(reference(kx + step)[part] / reference(kx - step)[part])
            np.testing.assert_allclose(walk, -direction * turn / (2 * step), rtol=1e-6)


@pytest.mark.parametrize("kind", film_equations())
def test_film_law_emits_a_gpu_kernel(kind):
    artifact = compile_wave_compute_shader(kind)
    assert artifact.complete, artifact.shortfalls
