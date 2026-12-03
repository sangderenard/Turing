"""An electrostatic oscilloscope CRT, authored as constraining equations.

The equations are the numerical authority.  Each producer states physical
relations among named quantities -- conservation laws, field definitions,
geometric incidence, rate equations -- and SymPy solves them for the declared
outputs before the existing symbolic compiler lowers the result.  Nothing on
the numeric path is a hand-typed closed form: the relativistic beam speed, the
faceplate hit, the amplifier step, phosphor decay, saturation and burn all come
out of ``solve`` / ``dsolve`` applied to the stated constraint.

Four laws, one per execution shape:

``crt_deflection_amplifier``
    One sample of the vertical or horizontal deflection amplifier: an
    underdamped second-order low-pass held over the sample interval (exact
    ``dsolve`` step), then the slew-rate bound.  A sequential recurrence; the
    caller carries ``plate``/``plate_rate`` from one sample to the next.
``crt_beam``
    One beam sample: HV ripple and supply sag, relativistic gun, both plate
    pairs as impulses, the hit on a spherical faceplate, the landing angle,
    spot growth (space charge + deflection defocus + oblique landing) and the
    light deposited through the aluminium dead layer.  Batched over the
    samples of a frame.
``crt_spot_deposit``
    The light one beam sample leaves in one screen texel: the landing spot is
    an elliptical Gaussian, elongated along the radial direction by oblique
    incidence, normalised so the texel sum is the sample's light energy.
    Evaluated per (texel, sample) and summed by the raster blend.
``crt_phosphor``
    One frame of one phosphor texel: saturating excitation of the free
    luminescent centres, a fast exponential (allowed) population and a slow
    bimolecular (trap) population, light out as population lost, and
    coulomb-aging burn of the luminous efficiency.  Batched over texels.

Recurrence belongs to the caller (``symbolic_equation_compiler``): every law
here is one simultaneous state transition.
"""

from __future__ import annotations

import sympy as sp

from .symbolic_equation_compiler import SymbolicPublication, compile_symbolic_program


# SI constants.  e and c are exact by definition; m_e and eps0 are CODATA 2018.
Q_E = sp.Rational(1602176634, 10**28)
C_LIGHT = sp.Integer(299792458)
M_E = sp.Float("9.1093837015e-31", 30)
EPS0 = sp.Float("8.8541878128e-12", 30)


def _solve_unique(constraint, unknown, *, probe, accept):
    """Solve one constraint for one unknown and keep the physical root.

    ``probe`` substitutes representative values for every other symbol;
    ``accept`` judges a root's probed value.  Exactly one root must pass, so
    an ambiguous or empty solution set is an authoring error, not a guess.
    """
    roots = sp.solve(constraint, unknown, dict=False)
    kept = [root for root in roots if accept(complex(sp.N(root.subs(probe))))]
    if len(kept) != 1:
        raise ValueError(
            f"constraint {constraint} gives {len(kept)} physical roots for "
            f"{unknown}: {roots}")
    return kept[0]


def _held_step(ode, function, time, ics, step):
    """Exact solution of an initial-value problem, evaluated at ``step``."""
    solution = sp.dsolve(ode, function(time), ics=ics)
    return solution.rhs.subs(time, step)


# --------------------------------------------------------------------------
# Deflection amplifier
# --------------------------------------------------------------------------

AMPLIFIER_INPUTS = (
    "plate", "plate_rate", "drive", "gain", "decay_rate",
    "ringing_frequency", "slew_limit", "dt",
)
AMPLIFIER_OUTPUTS = ("plate_next", "plate_rate_next")


def amplifier_equations():
    """Underdamped second-order deflection amplifier with a slew bound.

    Constraint: y'' + 2*sigma*y' + (sigma**2 + omega**2)*y = (sigma**2 + omega**2)*gain*u,
    with poles at -sigma +/- i*omega, the input u held over the sample.
    Parametrising by (sigma, omega) rather than (zeta, omega_n) keeps the
    underdamped solution real for every positive input.  The slew bound
    |dy/dt| <= S then clamps the step's mean and final rates.
    """
    s = {name: sp.Symbol(name, real=True) for name in ("plate", "plate_rate", "drive")}
    s.update({name: sp.Symbol(name, positive=True) for name in (
        "gain", "decay_rate", "ringing_frequency", "slew_limit", "dt")})
    t = sp.Symbol("t", nonnegative=True)
    y = sp.Function("y")
    sigma, omega = s["decay_rate"], s["ringing_frequency"]
    natural = sigma**2 + omega**2
    ode = sp.Eq(y(t).diff(t, 2) + 2*sigma*y(t).diff(t) + natural*y(t),
                natural*s["gain"]*s["drive"])
    ics = {y(0): s["plate"], y(t).diff(t).subs(t, 0): s["plate_rate"]}
    solution = sp.dsolve(ode, y(t), ics=ics).rhs
    linear_plate = solution.subs(t, s["dt"])
    linear_rate = solution.diff(t).subs(t, s["dt"])
    bound = s["slew_limit"]
    excursion = sp.Min(sp.Max(linear_plate - s["plate"], -bound*s["dt"]), bound*s["dt"])
    equations = (
        sp.Eq(sp.Symbol("plate_next"), s["plate"] + excursion, evaluate=False),
        sp.Eq(sp.Symbol("plate_rate_next"),
              sp.Min(sp.Max(linear_rate, -bound), bound), evaluate=False),
    )
    return equations, s


# --------------------------------------------------------------------------
# Beam: gun, plates, faceplate, spot, light
# --------------------------------------------------------------------------

BEAM_INPUTS = (
    # supply and gun
    "anode_voltage", "ripple_fraction", "mains_frequency", "time",
    "supply_resistance", "beam_current",
    # plate voltages from the amplifiers, and plate geometry
    "plate_x", "plate_y",
    "plate_length_x", "plate_gap_x", "plate_throw_x",
    "plate_length_y", "plate_gap_y", "plate_throw_y", "fringe_ratio",
    # faceplate and spot
    "faceplate_radius", "crossover_radius", "gun_throw", "defocus_coefficient",
    # screen light
    "dead_voltage", "whiddington_exponent", "reference_voltage",
    "luminous_efficiency", "sample_interval",
)
BEAM_OUTPUTS = (
    "screen_x", "screen_y", "sigma_tangential", "sigma_radial",
    "cos_incidence", "light_energy", "beam_beta",
)


def beam_equations():
    """One beam sample from cathode to phosphor.

    Constraints, in the order they are solved (each introduces one unknown):

    1. Supply:     V = V0*(1 + r*sin(2*pi*f*t)) - I*R
    2. Gun energy: (gamma - 1)*m*c**2 = e*V
    3. Lorentz:    gamma**2*(1 - beta**2) = 1
    4. Plates:     gamma*m*v*tan(theta) = e*(Vp/d)*(l + k*d)/v   (transverse impulse
                   over the fringe-extended plate, small transverse transit)
    5. Faceplate:  x**2 + y**2 + (z + R)**2 = R**2, with the beam
                   x = tx*(z + Lx), y = ty*(z + Ly) from each plate pair's
                   virtual deflection centre (apex at z = 0, convex to the viewer)
    6. Perveance:  K*4*pi*eps0*sqrt(2*e/m)*V**(3/2) = I; drift envelope growth
                   r = r0 + K*L**2/(2*r0)
    7. Light:      P = eta*I*(V - Vd)**n / Vref**(n - 1)   (Thomson-Whiddington
                   through the aluminium dead layer)
    """
    real = ("plate_x", "plate_y", "time")
    s = {name: sp.Symbol(name, real=True) if name in real else sp.Symbol(name, positive=True)
         for name in BEAM_INPUTS}
    V, gamma, beta = sp.symbols("V gamma beta", positive=True)
    tx, ty, z = sp.symbols("tx ty z", real=True)

    # A representative tube, only to select physical roots.
    probe = {
        s["anode_voltage"]: 3000, s["ripple_fraction"]: sp.Rational(1, 100),
        s["mains_frequency"]: 60, s["time"]: sp.Rational(1, 1000),
        s["supply_resistance"]: 10**6, s["beam_current"]: sp.Rational(1, 10**6),
        s["plate_x"]: 40, s["plate_y"]: -25,
        s["plate_length_x"]: sp.Rational(2, 100), s["plate_gap_x"]: sp.Rational(5, 1000),
        s["plate_throw_x"]: sp.Rational(18, 100),
        s["plate_length_y"]: sp.Rational(2, 100), s["plate_gap_y"]: sp.Rational(4, 1000),
        s["plate_throw_y"]: sp.Rational(22, 100), s["fringe_ratio"]: sp.Rational(1, 2),
        s["faceplate_radius"]: 1, V: 3000, gamma: sp.Rational(1006, 1000),
        beta: sp.Rational(1, 10),
    }

    supply = sp.Eq(V, s["anode_voltage"]*(1 + s["ripple_fraction"]*sp.sin(
        2*sp.pi*s["mains_frequency"]*s["time"])) - s["beam_current"]*s["supply_resistance"])
    V_expr = _solve_unique(supply, V, probe=probe, accept=lambda x: x.real > 0)

    energy = sp.Eq((gamma - 1)*M_E*C_LIGHT**2, Q_E*V)
    gamma_expr = _solve_unique(energy, gamma, probe=probe, accept=lambda x: x.real >= 1)

    lorentz = sp.Eq(gamma**2*(1 - beta**2), 1)
    beta_expr = _solve_unique(lorentz, beta, probe=probe, accept=lambda x: 0 < x.real < 1)
    speed = beta*C_LIGHT

    def deflection(axis, plate_voltage):
        slope = tx if axis == "x" else ty
        effective_length = s[f"plate_length_{axis}"] + s["fringe_ratio"]*s[f"plate_gap_{axis}"]
        impulse = sp.Eq(gamma*M_E*speed*slope,
                        Q_E*(plate_voltage/s[f"plate_gap_{axis}"])*effective_length/speed)
        return _solve_unique(impulse, slope, probe=probe, accept=lambda x: True)

    tx_expr = deflection("x", s["plate_x"])
    ty_expr = deflection("y", s["plate_y"])

    R = s["faceplate_radius"]
    x_at = tx*(z + s["plate_throw_x"])
    y_at = ty*(z + s["plate_throw_y"])
    faceplate = sp.Eq(x_at**2 + y_at**2 + (z + R)**2, R**2)
    hit_probe = {**probe, tx: sp.Rational(1, 20), ty: -sp.Rational(1, 30)}
    # The physical hit is the root nearest the apex (z -> 0 as the angles vanish).
    roots = sp.solve(faceplate, z)
    small = {**hit_probe, tx: sp.Rational(1, 10**6), ty: sp.Rational(1, 10**6)}
    z_expr = min(roots, key=lambda root: abs(complex(sp.N(root.subs(small)))))
    if not abs(complex(sp.N(z_expr.subs(hit_probe)))) < 0.5:
        raise ValueError("faceplate hit root left the faceplate")

    hit_x = x_at.subs(z, z_expr)
    hit_y = y_at.subs(z, z_expr)
    normal_z = z_expr + R
    cos_incidence = (tx*hit_x + ty*hit_y + normal_z)/(R*sp.sqrt(tx**2 + ty**2 + 1))

    perveance = sp.Symbol("K", positive=True)
    child = sp.Eq(perveance*4*sp.pi*EPS0*sp.sqrt(2*Q_E/M_E)*V**sp.Rational(3, 2),
                  s["beam_current"])
    K_expr = _solve_unique(child, perveance, probe=probe, accept=lambda x: x.real > 0)
    r0, throw = s["crossover_radius"], s["gun_throw"]
    space_charge_radius = r0 + perveance*throw**2/(2*r0)
    defocus_radius = s["defocus_coefficient"]*(tx**2 + ty**2)*throw
    sigma_t = sp.sqrt(space_charge_radius**2 + defocus_radius**2)
    sigma_r = sigma_t/cos_incidence

    n = s["whiddington_exponent"]
    light_power = (s["luminous_efficiency"]*s["beam_current"]
                   * sp.Max(V - s["dead_voltage"], 0)**n/s["reference_voltage"]**(n - 1))

    # Substitute the solved chain from the inside out.
    chain = [(tx, tx_expr), (ty, ty_expr), (beta, beta_expr), (gamma, gamma_expr),
             (perveance, K_expr), (V, V_expr)]

    def solved(expression):
        for unknown, value in chain:
            expression = expression.subs(unknown, value)
        return expression

    equations = (
        sp.Eq(sp.Symbol("screen_x"), solved(hit_x), evaluate=False),
        sp.Eq(sp.Symbol("screen_y"), solved(hit_y), evaluate=False),
        sp.Eq(sp.Symbol("sigma_tangential"), solved(sigma_t), evaluate=False),
        sp.Eq(sp.Symbol("sigma_radial"), solved(sigma_r), evaluate=False),
        sp.Eq(sp.Symbol("cos_incidence"), solved(cos_incidence), evaluate=False),
        sp.Eq(sp.Symbol("light_energy"), solved(light_power*s["sample_interval"]), evaluate=False),
        sp.Eq(sp.Symbol("beam_beta"), solved(beta), evaluate=False),
    )
    return equations, s


# --------------------------------------------------------------------------
# Spot deposit into one texel
# --------------------------------------------------------------------------

DEPOSIT_INPUTS = (
    "texel_x", "texel_y", "texel_area", "screen_x", "screen_y",
    "sigma_tangential", "sigma_radial", "light_energy", "axis_radius",
)
DEPOSIT_OUTPUTS = ("texel_energy",)


def deposit_equations():
    """Elliptical Gaussian landing spot, energy-normalised by construction.

    The density's amplitude is the unknown of the constraint
    integral(density) = light_energy over the plane; SymPy integrates and
    solves it, so the deposited total cannot drift from the beam's light.
    ``axis_radius`` regularises the radial direction at the tube axis, where
    the spot is round (cos_incidence = 1, sigma_r = sigma_t) and any
    direction is correct.
    """
    real = ("texel_x", "texel_y", "screen_x", "screen_y")
    s = {name: sp.Symbol(name, real=True) if name in real else sp.Symbol(name, positive=True)
         for name in DEPOSIT_INPUTS}
    u, w = sp.symbols("u w", real=True)
    amplitude = sp.Symbol("A", positive=True)
    sr, st = s["sigma_radial"], s["sigma_tangential"]
    shape = sp.exp(-(u**2/sr**2 + w**2/st**2)/2)
    total = sp.integrate(amplitude*shape, (u, -sp.oo, sp.oo), (w, -sp.oo, sp.oo))
    A = _solve_unique(sp.Eq(total, s["light_energy"]), amplitude,
                      probe={sr: 1, st: 2, s["light_energy"]: 3},
                      accept=lambda x: x.real > 0)
    length = sp.sqrt(s["screen_x"]**2 + s["screen_y"]**2 + s["axis_radius"]**2)
    ux, uy = s["screen_x"]/length, s["screen_y"]/length
    dx, dy = s["texel_x"] - s["screen_x"], s["texel_y"] - s["screen_y"]
    radial = dx*ux + dy*uy
    tangential = -dx*uy + dy*ux
    energy = A*shape.subs({u: radial, w: tangential})*s["texel_area"]
    return (sp.Eq(sp.Symbol("texel_energy"), energy, evaluate=False),), s


# --------------------------------------------------------------------------
# Phosphor texel
# --------------------------------------------------------------------------

PHOSPHOR_INPUTS = (
    "fast_population", "slow_population", "dose", "deposited_energy",
    "frame_interval", "fast_lifetime", "bimolecular_rate", "trap_branching",
    "center_density", "saturation_energy", "half_efficiency_dose",
)
PHOSPHOR_OUTPUTS = (
    "fast_population_next", "slow_population_next", "dose_next", "luminance",
)


def phosphor_equations():
    """One frame of a P31-like phosphor texel from four rate constraints.

    Burn (coulomb aging):   d(eta)/dD = -eta**2/D_half,       eta(0) = 1
    Saturation:             dX/dE = eta*(N - n_f - n_s - X)/E_sat, X(0) = 0
    Allowed emission:       dn_f/dt = -n_f/tau
    Trap recombination:     dn_s/dt = -k*n_s**2
    The frame's excitation enters at its start (the beam's dwell is far
    shorter than a frame) and splits by the trap branching ratio; the light
    emitted during the frame is the excited population lost.
    """
    s = {name: sp.Symbol(name, nonnegative=True) for name in PHOSPHOR_INPUTS[:4]}
    s.update({name: sp.Symbol(name, positive=True) for name in PHOSPHOR_INPUTS[4:]})
    t, D, E = sp.symbols("t D E", nonnegative=True)
    eta, X, nf, ns = (sp.Function(name) for name in ("eta", "X", "n_f", "n_s"))

    efficiency = _held_step(
        sp.Eq(eta(D).diff(D), -eta(D)**2/s["half_efficiency_dose"]),
        eta, D, {eta(0): 1}, s["dose"])
    free = s["center_density"] - s["fast_population"] - s["slow_population"]
    excitation = _held_step(
        sp.Eq(X(E).diff(E), efficiency*(free - X(E))/s["saturation_energy"]),
        X, E, {X(0): 0}, s["deposited_energy"])
    branch = s["trap_branching"]
    fast_start = s["fast_population"] + (1 - branch)*excitation
    slow_start = s["slow_population"] + branch*excitation
    fast_end = _held_step(
        sp.Eq(nf(t).diff(t), -nf(t)/s["fast_lifetime"]),
        nf, t, {nf(0): fast_start}, s["frame_interval"])
    slow_end = _held_step(
        sp.Eq(ns(t).diff(t), -s["bimolecular_rate"]*ns(t)**2),
        ns, t, {ns(0): slow_start}, s["frame_interval"])
    emitted = (fast_start - fast_end) + (slow_start - slow_end)
    equations = (
        sp.Eq(sp.Symbol("fast_population_next"), fast_end, evaluate=False),
        sp.Eq(sp.Symbol("slow_population_next"), slow_end, evaluate=False),
        sp.Eq(sp.Symbol("dose_next"), s["dose"] + s["deposited_energy"], evaluate=False),
        sp.Eq(sp.Symbol("luminance"), emitted/s["frame_interval"], evaluate=False),
    )
    return equations, s


# --------------------------------------------------------------------------
# Compilation entries
# --------------------------------------------------------------------------

def compile_crt_amplifier():
    return compile_symbolic_program(amplifier_equations, name="crt_deflection_amplifier", publications=(
        SymbolicPublication("plate_next", "crt.amplifier.plate_voltage", unit="V"),
        SymbolicPublication("plate_rate_next", "crt.amplifier.plate_slew", unit="V/s")))


def compile_crt_beam():
    return compile_symbolic_program(beam_equations, name="crt_beam", publications=(
        SymbolicPublication("screen_x", "crt.beam.landing_x", unit="m"),
        SymbolicPublication("screen_y", "crt.beam.landing_y", unit="m"),
        SymbolicPublication("sigma_tangential", "crt.beam.spot_sigma_tangential", unit="m"),
        SymbolicPublication("sigma_radial", "crt.beam.spot_sigma_radial", unit="m"),
        SymbolicPublication("cos_incidence", "crt.beam.landing_cosine", unit="1"),
        SymbolicPublication("light_energy", "crt.beam.sample_light", unit="J"),
        SymbolicPublication("beam_beta", "crt.beam.speed_fraction_of_c", unit="1")))


def compile_crt_spot_deposit():
    return compile_symbolic_program(deposit_equations, name="crt_spot_deposit", publications=(
        SymbolicPublication("texel_energy", "crt.screen.texel_light", unit="J"),))


def compile_crt_phosphor():
    return compile_symbolic_program(phosphor_equations, name="crt_phosphor", publications=(
        SymbolicPublication("fast_population_next", "crt.phosphor.allowed_population", unit="1/m^2"),
        SymbolicPublication("slow_population_next", "crt.phosphor.trap_population", unit="1/m^2"),
        SymbolicPublication("dose_next", "crt.phosphor.coulomb_dose", unit="J"),
        SymbolicPublication("luminance", "crt.phosphor.texel_luminance", unit="1/(m^2 s)")))


__all__ = [
    "AMPLIFIER_INPUTS", "AMPLIFIER_OUTPUTS", "BEAM_INPUTS", "BEAM_OUTPUTS",
    "DEPOSIT_INPUTS", "DEPOSIT_OUTPUTS", "PHOSPHOR_INPUTS", "PHOSPHOR_OUTPUTS",
    "amplifier_equations", "beam_equations", "deposit_equations", "phosphor_equations",
    "compile_crt_amplifier", "compile_crt_beam", "compile_crt_spot_deposit",
    "compile_crt_phosphor",
]
