"""The CRT scope laws, checked as SymPy (no lowering)."""

import numpy as np
import sympy as sp

from src.compiler import crt_scope_law as crt


def _numeric(producer, inputs, outputs):
    equations, symbols = producer()
    assert tuple(str(eq.lhs) for eq in equations) == outputs
    free = set().union(*(eq.rhs.free_symbols for eq in equations))
    assert {str(f) for f in free} <= set(inputs)
    assert not any(eq.rhs.has(sp.I, sp.Derivative, sp.Integral) for eq in equations)
    f = sp.lambdify([symbols[name] for name in inputs], [eq.rhs for eq in equations], "numpy")
    return lambda **kw: dict(zip(outputs, f(*[kw[name] for name in inputs])))


TUBE = dict(anode_voltage=3000., ripple_fraction=0., mains_frequency=60., time=0.,
    supply_resistance=0., beam_current=1e-6, plate_x=0., plate_y=25.,
    plate_length_x=0.02, plate_gap_x=0.005, plate_throw_x=0.18,
    plate_length_y=0.02, plate_gap_y=0.004, plate_throw_y=0.22, fringe_ratio=0.,
    faceplate_radius=1e6, crossover_radius=1e-4, gun_throw=0.3, defocus_coefficient=0.,
    dead_voltage=1000., whiddington_exponent=1.5, reference_voltage=1000.,
    luminous_efficiency=0.05, sample_interval=1e-7)


def test_beam_matches_textbook_deflection_with_relativistic_factor():
    beam = _numeric(crt.beam_equations, crt.BEAM_INPUTS, crt.BEAM_OUTPUTS)
    out = beam(**TUBE)
    textbook = 0.02 * 0.22 * 25 / (2 * 0.004 * 3000)
    gamma = 1 / np.sqrt(1 - out["beam_beta"] ** 2)
    assert np.isclose(out["screen_y"], textbook * 2 * gamma / (gamma + 1), rtol=1e-6)
    assert abs(out["screen_x"]) < 1e-15


def test_spot_deposit_conserves_sample_light():
    deposit = _numeric(crt.deposit_equations, crt.DEPOSIT_INPUTS, crt.DEPOSIT_OUTPUTS)
    h = 2e-6
    grid = np.arange(-600, 601) * h
    x, y = np.meshgrid(0.03 + grid, 0.02 + grid)
    energy = deposit(texel_x=x, texel_y=y, texel_area=h * h, screen_x=0.03, screen_y=0.02,
                     sigma_tangential=1e-4, sigma_radial=2.5e-4, light_energy=1.0,
                     axis_radius=1e-6)["texel_energy"]
    assert np.isclose(energy.sum(), 1.0, rtol=1e-4)


def test_phosphor_light_is_population_lost():
    phosphor = _numeric(crt.phosphor_equations, crt.PHOSPHOR_INPUTS, crt.PHOSPHOR_OUTPUTS)
    args = dict(fast_population=0.2, slow_population=0.1, dose=0., deposited_energy=0.,
                frame_interval=1 / 60, fast_lifetime=40e-6, bimolecular_rate=200.,
                trap_branching=0.1, center_density=1., saturation_energy=1.,
                half_efficiency_dose=1e4)
    out = phosphor(**args)
    lost = 0.3 - out["fast_population_next"] - out["slow_population_next"]
    assert np.isclose(out["luminance"] * args["frame_interval"], lost)


def test_amplifier_settles_to_gain_times_drive():
    amplifier = _numeric(crt.amplifier_equations, crt.AMPLIFIER_INPUTS, crt.AMPLIFIER_OUTPUTS)
    plate = rate = 0.
    for _ in range(20000):
        out = amplifier(plate=plate, plate_rate=rate, drive=1., gain=100., decay_rate=2e5,
                        ringing_frequency=1e6, slew_limit=5e7, dt=1e-8)
        plate, rate = float(out["plate_next"]), float(out["plate_rate_next"])
    assert np.isclose(plate, 100., rtol=1e-6)
