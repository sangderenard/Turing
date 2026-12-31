"""Fountain: a soft-sphere (DEM) granular fountain in a 3-D box chamber (a true volume) that fills a basin, takes an image, fills it again.

ONE batched per-step law (``fountain_step``), authored once over spans of
particle ids in the repository's AbstractTensor style, compiled by the
repository to native, wasm and (generated) WebGPU compute.

NO PER-ID TABLES.  Everything an id is -- its emit time, where it leaves the
inlet, its launch velocity, its species and so radius, mass and friction -- is
DERIVED IN THE LAW from the id itself by an integer hash done in exact float
arithmetic (every intermediate is a whole number below 2**24, so f64 and f32
agree to the bit and native, wasm and WGSL cannot disagree).  The only per-id
columns are the state (x y z vx vy vz wx wy wz age rs), the iota ``pid`` (which
the generated shader reads from its own invocation index, never from memory)
and the image colours ``ir ig ib``.

THE CHAMBER (3-D)
-----------------
A BOX between two plexiglass walls ``z = -depth/2`` and ``z = +depth/2`` (``dh`` = depth/2, a runtime uniform; the default is
about nine grain diameters deep, up to as deep as the chamber is wide; a depth of one grain diameter is the 2-D fountain).  The basin outline in the x-y plane is a POLYLINE of up to
``NV`` vertices (uniforms ``px0..py7``; unused vertices repeat the last one), extruded through the depth: each segment is a
wall that is a contact of the same law as a grain (a body of infinite mass).  The default is the old basin (a floor and two
side walls, open top).  The INLET is a tube: a source line/rectangle of half-widths ``bar_half`` x ``bar_z`` about a runtime
position, perpendicular to a runtime direction ``(in_dx, in_dy, in_dz)``, launching grains along it within a cone of
half-angle ``spread`` (0 = a colinear stream).  GRAVITY is a full 3-vector runtime input.

PHYSICS
-------
* SPHERES of four SPECIES, each with a radius, density (mass = rho 4/3 pi r^3), sliding friction, restitution (the
  contact's damping ratio), ROLLING resistance (roughness) and shape IRREGULARITY.  Irregularity is modelled as a
  deterministic per-id radius jitter: grain ``k`` of a species has radius ``r (1 + irr h(k))`` with ``h`` in [-1, 1) hashed
  from its id, so a species is a population of different sizes.  (Rolling resistance is the separate roughness term.)
* Contacts are SOFT SPHERES: a normal spring-dashpot (stiffness ``omega^2`` times the pair's reduced mass), blended
  from linear toward HERTZ (force ~ overlap^1.5) by ``hertz``, with an adhesion (COHESION ``coh`` weights, within a
  short range), tangential Coulomb friction regularised with a tanh of the slip speed, acting on the slip of the contact
  point, spin included, so spheres roll, and a constant-torque rolling resistance on the relative spin.
* An INTERSTITIAL FLUID of density ``fl_rho`` and viscosity ``fl_mu`` acts on every grain: buoyancy (gravity times
  1 - fl_rho / rho), Stokes drag (6 pi mu r v) and quadratic drag, integrated IMPLICITLY so a stiff setting damps and
  never explodes.  Air, water and glycerine are presets of the page.
* ORBEEZ: a species with ``swell`` > 0 swells in the fluid (the 2-D law's model; see ``FULL_COORDINATION``).  Its CURRENT radius is the state
  column ``rs``; the mass follows it (r^3), and the grid cell is sized for the largest radius a grain can reach (``cell_of``, swmax-aware).
* TEMPERATURE: a Langevin thermostat.  ``temp`` (kT, a runtime uniform; 0 = off, exactly) adds to every live grain a
  random force and torque whose variance follows from the drag it feels (fluctuation-dissipation: 2 gamma m kT / DT), so
  small, light grains in a viscous fluid jitter most, like dust in water.  The noise is a hash of (id, step, component).
  The measured temperature is ``ke / (3 n_live)`` of the diagnostics (translational + rotational energy over the six
  degrees of freedom: each holds kT / 2).
* Contacts WRITE FORCES (and torques); the integrator (semi-implicit Euler, fixed ``DT``) is the only thing that moves
  anything.  Both sides of a pair evaluate the same symmetric expressions, so they are equal and opposite without any
  per-pair bookkeeping.
* STABILITY: the explicit contact spring needs ``omega * DT * sqrt(contacts)`` well under 2.  ``uniforms`` clamps the
  stiffness to ``OMEGA_MAX / sqrt(1 + 2 hertz)`` (Hertz stiffens the spring as the overlap grows); damping and drag are
  implicit; the friction and rolling forces are limited to a share of the slip per step.
* The inlet EMITS: id ``k`` leaves at ``k * emit_rate`` (runtime), armed at its slot until no live grain is within contact
  distance of it (see ``fountain_step``), so a grain never spawns inside another.
* DIAGNOSTICS: the law reduces, by a fixed tree of additions, the kinetic + rotational energy, the largest speed, and the
  number of ids that are not finite / outside the chamber / parked / live, plus the contacts the neighbour walk dropped.

NEIGHBOUR SEARCH (in the law, from tensor ops; deterministic)
-------------------------------------------------------------
A uniform grid of cubes of ``cell`` (the largest diameter) in x, y AND z: ``cols`` x ``rows`` x ``lays`` cells (``lays`` a runtime
uniform like ``cols`` and ``rows``; the z origin is the back plexiglass), the cell index ``(iz rows + iy) cols + ix``.  Each step the
particles are sorted by the pair ``(cell, id)`` with Knuth's merge exchange; the 3x3x3 neighbourhood is NINE runs of the sorted cells
(a run is the three x-adjacent cells of one (y, z) pair, contiguous in the index), each found by two binary searches; the contact loop
walks the first ``k_run`` candidates of each run (a RUNTIME uniform up to ``K_RUN_MAX``: the loop is fixed-trip, the cap masks the
candidates past it, so a lower cap saves no time on the device -- it trades accuracy for nothing but the dropped-contact count; the
dropped contacts are counted in ``n_drop``).  A run is searched and walked at once, so no run's bounds are held across the others.

COLOUR
------
Phase 1: hue from the ANGLE of the id's launch vector (mode 0 atan2, mode 1 rotation) or from the id's emission order
(mode 2, time strata, ``strata`` cycles).  The image step samples the picked image at every id's rest position into per-id
colours; phase 2 replays the identical simulation with ``use_image = 1``.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from meowdoku import toy_design as _toy_design

from meowdoku.entities import LawPiece, as_float
from src.common.tensors import AbstractTensor
from src.common.tensors import numpy_backend  # noqa: F401  (registers the NumPy backend the eager law runs on)

# ----------------------------------------------------------------- the world
N_BASE = 4096                          # the basin's reference count (its width is WIDTH_BASE)
WIDTH_BASE = 2.0
FLOOR_Y = 0.0
EMIT_SPAN = 6.0                        # seconds over which ids are emitted (at nozzle rate 1)
#: The pile is AT REST (phase 1 ends, at step S; phase 2 stops at exactly S) when everything is emitted and the law's
#: kinetic + rotational energy has stayed under BOTH ``ke_per_id`` per id and ``relative`` of its peak, with the largest speed
#: under ``speed``, for ``hold_samples`` consecutive samples taken every ``sample`` steps.  ``max_seconds`` caps a pile that
#: never quiets.  ``web/compute.js`` ``SettleDetector`` is this rule.  (``ke_per_id`` is per SPHERE: a sphere's mass is ~80x
#: less than the disk it replaced, so the floor is 80x lower.)
SETTLE = {"sample": 30, "hold_samples": 12, "relative": 0.01, "ke_per_id": 1.0e-9, "speed": 0.25, "max_seconds": 40.0}
DT = 1.0 / 360.0
G = 1.0
OMEGA = 150.0                          # default contact stiffness: kn = m_eff * omega^2
OMEGA_MAX = 200.0                      # the CFL bound at one contact blend: omega * DT * sqrt(contacts) stays under 2
ZETA = 0.7                             # default normal damping ratio (restitution ~0.046)
VREF = 0.02                            # tangential slip speed over which friction saturates
WREF = 2.0                             # relative spin (rad/s) over which rolling resistance saturates
SPIN_DRAG = 3.0                        # 1/s
TEMP_MAX = 3.0e-6                      # the hottest kT the page offers (a grain of mass 3e-6 then moves at ~1.7 rms; the slider is logarithmic)
TEMP_MIN_LOG = 1.0e-10                 # the coldest non-zero kT on the page's logarithmic slider
HERTZ_REF = 0.04                       # the overlap (in mean radii) at which the Hertz and linear springs agree
COH_RANGE = 0.1                        # adhesion acts to this gap (in mean radii)
STRATA = 1.0                           # default hue cycles over the emission in mode 2 (time strata); a runtime uniform ``strata``
# the page's render looks for the particle field (web/particle_styles.js STYLES -- a test holds the two lists equal)
PARTICLE_STYLES = (("points", "points"), ("liquid", "liquid"), ("sand", "sand"), ("glow", "glow"), ("heat", "heat"),
                   ("stamp", "stamp (memory)"))
K_RUN_MAX = 12                         # candidates walked per run (9 runs): the compile-time maximum of the runtime uniform ``k_run``
K_RUN = 12                             # its default (a run is 3 cells of one (y, z) pair: a few grains per cell, and the 3-D pile's contacts are ~12 in all)
KEY_MAX = 16_000_000                   # the cell index is carried as a float32 whole number: it must stay under 2**24
ROWS_MARGIN = 64                       # rows the page may add while a sensor drives gravity (``tilt_inputs``), reserved in the key budget
ARMED = -1.0e9                         # the vy of an id waiting at its inlet slot (see ``fountain_step``)
EMIT_MARGIN = 1.0e-3                   # an id is emitted only where no live grain, at its NEXT-step position, is within contact distance + this
#: The share of a contact's slip that ONE step's friction may remove (see the 2-D history of this law): friction is limited to
#: ``FRICTION_SHARE`` of the slip per step, in the contact's own slip mass (m_eff / 3.5 for a sphere's slip, spin included).
FRICTION_SHARE = 0.15
BAR_HEIGHT = 0.12                      # the source's extent ALONG the stream
QUEUE_STEPS = 16                       # the ARMED QUEUE is bounded as in the 2-D law (``fountain.QUEUE_STEPS``): an id arms once the id ``queue`` before it was emitted
NV = 8                                 # polygon vertices (uniforms px0..px7, py0..py7)
DEPTH_MAX = WIDTH_BASE                 # the deepest box: as deep as the reference chamber is wide (a size may cap it lower: ``depth_cap``)
DEPTH_DEFAULT = 0.18                   # about nine grain diameters: a visibly three-dimensional pile
LID_OFF = 1.0e9
LID_ABOVE = 1.45                       # the lid the page closes while a sensor drives gravity: this far above the nozzle (the jet's apex is ~1.34)

#: species: name, radius, density, sliding friction, MATERIAL, irregularity (the DEFAULTS of the page's table).  The material is a surface of
#: engine_toy's material database (``material_physics.SURFACES``); the species' rolling resistance is that surface's (``species_rolling``).
SPECIES = (
    ("grain", 0.0090, 1.0, 0.35, "quartz-grain", 0.0),       # a natural quartz sand grain
    ("bead",  0.0105, 1.6, 0.20, "soda-lime-glass", 0.0),    # a glass bead
    ("dust",  0.0120, 0.7, 0.55, "plaster", 0.0),            # a gypsum crumb
    ("pearl", 0.0140, 2.2, 0.10, "porcelain", 0.0),          # a glazed porcelain bead
)


def _material_physics():
    """engine_toy's material database, imported at build (the owner, 2026-12-31: "Import at build"): from the path, or from engine_toy
    beside the repository (entity_motion's and scroller.py's rule)."""
    import sys
    try:
        import material_physics
    except ImportError:
        sys.path.append(str(Path(__file__).resolve().parents[3] / "engine_toy"))
        import material_physics
    return material_physics


def species_rolling() -> tuple[float, ...]:
    """Each species' rolling resistance: the database's BREAKAWAY rolling resistance (``material_physics.rolling_breakaway``: the rigid
    step of the two surfaces' combined roughness, plus the plastic dimple past first yield) of a grain of its material resting on another
    of the same material under its own weight, its radius the species radius.  The law's lengths are read as metres and the load is the
    grain's weight at its material's density in standard gravity (the law's own density and gravity are in the page's units).  This is
    the hold of the held turn (``settle_turn``), and the cap of the rolling damper."""
    mp = _material_physics()
    out = []
    for _name, r, _rho, _mu, material, _irr in SPECIES:
        bulk = mp.SURFACES[material].body or material
        load = mp.substance(bulk).density_kg_m3 * 4.0 / 3.0 * math.pi * r ** 3 * mp.STANDARD_GRAVITY
        out.append(float(mp.rolling_breakaway((material, None), (material, None), r, load)))
    return tuple(out)
MONO_WEIGHT = (0.6, 0.4, 0.0, 0.0)       # mix 0: near-monodisperse grains and beads (a crystal wants to form)
POLY_WEIGHT = (0.15, 0.15, 0.35, 0.35)   # mix 1: all four species, widely polydisperse
CELL = 2.0 * max(s[1] for s in SPECIES)  # the reference grid cell; the running one is ``cell_of(params)``

#: interstitial fluids: name -> (density relative to a grain of density 1, viscosity in the sim's units).  Sim units: grain
#: density 1, g = 1, grain radius ~0.01.  Stokes damping rate of the grain = 4.5 mu / (rho r^2) (1/s): air 0.1, water 1.5,
#: glycerine 11 (a grain falls ~0.05 per second in it).
FLUIDS = {"air": (0.0005, 3.0e-6), "water": (0.38, 2.5e-5), "glycerine": (0.48, 2.0e-4)}
DEFAULT_FLUID = "air"

#: ORBEEZ (grains that swell with hydration), the 2-D law's model (``fountain.py``) in 3-D.  Per species ``swell`` (growth rate, a fraction of
#: the initial radius per second; 0 = does not swell) and ``swmax`` (largest radius, a multiple of the initial one).  A grain's radius grows at
#: ``swell x r0 x exposure x solvent``: ``exposure`` = 1 - contacts / ``FULL_COORDINATION`` (the grains and walls it touches close its surface)
#: and ``solvent`` is the FLUID's (``fl_rho`` above air's over ``WET_RHO``, times ``WET_MU`` over ``fl_mu``, each clamped to 1: air 0, water 1, glycerine 1/2).
#: The 3-D normaliser is 12 (a sphere's kissing number: the contacts of a grain in a close packing, so 12 contacts close it entirely; the
#: 2-D law's 6 is the disk's).  The mass follows the volume (density constant: mass ~ r^3).
SWELL_RATE_MAX = 0.5                   # 1/s
SWELL_MAX_RATIO = 4.0
FULL_COORDINATION = 12.0
DRY_RHO = FLUIDS["air"][0]                 # the 3-D air has a density (the 2-D one has none): the uptake counts the fluid's density ABOVE it, so air soaks nothing, exactly
WET_RHO = 0.38                         # a fluid at least this dense (water) fills a swelling grain's pores entirely; a thinner one proportionally less (air 0)
WET_MU = 1.0e-4                        # up to this viscosity the uptake is not rate-limited; above it the uptake falls as WET_MU / mu (glycerine: 1/2)

SHAPES = ("box", "funnel", "hexagon", "ramp")
INLETS = ("fountain", "jet", "pour", "side")


def zeta_of(restitution: float) -> float:
    """Damping ratio of a spring-dashpot contact that returns ``restitution`` of the approach speed."""
    ln = math.log(min(max(float(restitution), 1.0e-4), 0.9999))
    return -ln / math.sqrt(math.pi ** 2 + ln * ln)


def restitution_of(zeta: float) -> float:
    return math.exp(-math.pi * zeta / math.sqrt(1.0 - zeta * zeta))


#: The tunables the page sets (no rebuild).  name -> (label, lo, hi, step, default, restart, group).  ``restart`` ones change
#: what an id IS at emission or the grid itself (radius, irregularity, mix weights, the chamber, the inlet, the rate): a
#: new run.  The others are RUNTIME INPUTS of the law, applied at a step boundary and logged with their step.
def _params() -> dict[str, tuple]:
    out: dict[str, tuple] = {}
    rolling = species_rolling()
    for s, (name, r, rho, mu, _material, irr) in enumerate(SPECIES):
        roll = rolling[s]
        out[f"r{s}"] = (f"{name} radius", 0.005, 0.020, 0.0005, r, True, "Grains")
        out[f"rho{s}"] = (f"{name} density", 0.2, 5.0, 0.1, rho, False, "Grains")
        out[f"mu{s}"] = (f"{name} friction", 0.0, 1.0, 0.05, mu, False, "Grains")
        out[f"e{s}"] = (f"{name} restitution", 0.02, 0.95, 0.01, restitution_of(ZETA), False, "Grains")
        out[f"roll{s}"] = (f"{name} rolling resistance", 0.0, 0.3, 0.001, roll, False, "Grains")
        out[f"irr{s}"] = (f"{name} irregularity", 0.0, 0.3, 0.01, irr, True, "Grains")
        # swell / swmax size the GRID (the largest radius a grain can reach), which is fixed when a run starts: a new run
        out[f"swell{s}"] = (f"{name} swell rate (orbeez, 1/s)", 0.0, SWELL_RATE_MAX, 0.01, 0.0, True, "Grains")
        out[f"swmax{s}"] = (f"{name} max swell (x radius)", 1.0, SWELL_MAX_RATIO, 0.1, 1.0, True, "Grains")
        out[f"wt{s}"] = (f"{name} share", 0.0, 1.0, 0.05, MONO_WEIGHT[s], True, "Grains")
    out.update({
        "omega": ("stiffness (compressibility)", 40.0, OMEGA_MAX, 5.0, OMEGA, False, "Physics"),
        "hertz": ("Hertz blend", 0.0, 1.0, 0.05, 0.0, False, "Physics"),
        "coh": ("cohesion", 0.0, 3.0, 0.05, 0.0, False, "Physics"),
        "spin_drag": ("spin drag", 0.0, 20.0, 0.5, SPIN_DRAG, False, "Physics"),
        "temp": ("temperature kT", 0.0, TEMP_MAX, 1.0e-9, 0.0, False, "Physics"),
        "k_run": ("neighbour cap", 4.0, float(K_RUN_MAX), 1.0, float(K_RUN), False, "Physics"),
        "nozzle_speed": ("nozzle speed", 0.3, 2.0, 0.05, 1.0, False, "Physics"),
        "rate": ("nozzle rate", 0.25, 4.0, 0.05, 1.0, True, "Physics"),
        "fl_rho": ("fluid density", 0.0, 1.2, 0.01, FLUIDS[DEFAULT_FLUID][0], False, "Fluid"),
        "fl_mu": ("fluid viscosity", 0.0, 5.0e-4, 1.0e-5, FLUIDS[DEFAULT_FLUID][1], False, "Fluid"),
        "lognormal": ("size distribution (0 uniform, 1 lognormal)", 0.0, 1.0, 1.0, 0.0, True, "Grains"),
        "bi_ratio": ("bidisperse size ratio (large / small)", 1.0, 3.0, 0.05, 1.0, True, "Grains"),
        "bi_frac": ("bidisperse number fraction large", 0.0, 1.0, 0.05, 0.5, True, "Grains"),
        "depth": ("depth", 0.02, DEPTH_MAX, 0.01, DEPTH_DEFAULT, True, "Chamber"),
        # the hinged wheel (shape "waterwheel" only): paddles and radius are what the body IS (a new run); inertia, damping and the motor are runtime inputs
        "wheel_n": ("wheel paddles", 2.0, 16.0, 1.0, 8.0, True, "Wheel"),
        "wheel_r": ("wheel radius (x)", 0.5, 2.0, 0.05, 1.0, True, "Wheel"),
        "wheel_i": ("wheel inertia (x)", 0.1, 10.0, 0.1, 1.0, False, "Wheel"),
        "wheel_gam": ("hinge damping rate (1/s)", 0.0, 20.0, 0.1, 1.0, False, "Wheel"),
        "wheel_alpha": ("motor (rad/s^2, 0 = free)", -50.0, 50.0, 0.5, 0.0, False, "Wheel"),
        "spread": ("inlet spread (rad)", 0.0, 0.9, 0.05, 0.7, True, "Chamber"),
    })
    return out


PARAMS = _params()


def resolve_params(mix: float = 0.5, params: dict | None = None) -> dict[str, float]:
    """Every tunable's value: the defaults, the mix weights from ``mix`` (poly mix is the macro that sets the four shares),
    then the caller's overrides, each clamped to its range."""
    p = {k: float(v[4]) for k, v in PARAMS.items()}
    for s in range(len(SPECIES)):
        p[f"wt{s}"] = (1.0 - mix) * MONO_WEIGHT[s] + mix * POLY_WEIGHT[s]
    for k, v in (params or {}).items():
        if k in PARAMS:
            p[k] = min(max(float(v), PARAMS[k][1]), PARAMS[k][2])
    if sum(p[f"wt{s}"] for s in range(len(SPECIES))) < 1.0e-6:
        p["wt0"] = 1.0
    return p


def size_factor_max(p: dict[str, float], s: int) -> float:
    """The largest multiple of species ``s``'s mean radius any of its grains can have: its uniform width, or the lognormal's
    tail (the law clamps the normal at 3 sigma), times the bidisperse mode's large-size factor."""
    spread = p[f"irr{s}"]
    wide = math.exp(3.0 * spread) if p["lognormal"] > 0.5 else 1.0 + spread
    return wide * math.sqrt(max(p["bi_ratio"], 1.0))


def rmax_of(p: dict[str, float], swollen: bool = False) -> float:
    """The largest radius any grain has when it is placed; with ``swollen``, the largest it can REACH (a swelling species grows to ``swmax`` x)."""
    return max(p[f"r{s}"] * size_factor_max(p, s) * (p[f"swmax{s}"] if swollen and p[f"swell{s}"] > 0.0 else 1.0) for s in range(len(SPECIES)))


def cell_of(p: dict[str, float]) -> float:
    """The grid cell: the largest diameter any grain can reach (species radius with its size spread and bidisperse mode, and a swelling
    species' growth to ``swmax`` x)."""
    return 2.0 * rmax_of(p, True)


def stiffness_of(p: dict[str, float]) -> float:
    """The contact stiffness the law is given: the page's ``omega`` clamped to the CFL bound (Hertz stiffens the spring up
    to 1 + 2 hertz times its linear tangent, so the bound drops with it)."""
    return min(p["omega"], OMEGA_MAX / math.sqrt(1.0 + 2.0 * p["hertz"]))


STATE = ("x", "y", "z", "vx", "vy", "vz", "wx", "wy", "wz", "age", "rs")          # rs: the grain's CURRENT radius (0 until placed; it grows for a swelling species)
CONSTANTS = ("pid", "ir", "ig", "ib")
_SPECIES_UNIFORMS = tuple(f"{k}{s}" for k in ("r", "rho", "mu", "zeta", "roll", "irr", "swell", "swmax") for s in range(len(SPECIES)))
POLYGON_UNIFORMS = tuple(f"{c}{k}" for c in ("px", "py") for k in range(NV))
#: ANALYTIC SDF CHAMBERS (true 3-D solids; runtime uniforms, no recompile when the chamber changes).  ``SDF_SLOTS`` primitive slots, each
#: ``q<k><field>``: ``kind`` (0 unused), ``role`` (0 FLUID: the chamber's inside; 1 SOLID: an obstacle inside it), the centre ``cx cy cz``, the
#: rotation ``rot`` about the z axis and the parameters ``p0..p5`` (see ``sdf_field``).  ``sdf_on`` (0 / 1) picks the SDF walls; 0 is the old
#: law bit for bit (the contact is multiplied by an exact zero).
SDF_SLOTS = 12
SDF_FIELDS = ("kind", "role", "cx", "cy", "cz", "rot", "p0", "p1", "p2", "p3", "p4", "p5")
SDF_KINDS = {"box": 1, "sphere": 2, "capsule": 3, "torus": 4, "tetra": 5, "hourglass": 6, "pegs": 7}
SDF_FAR = 1.0e9
#: TYPED slots: the kind of each slot is fixed at compile time (3 boxes, 2 spheres, 3 capsules, a torus, a tetrahedron, a revolved hourglass,
#: a peg field), so a slot evaluates only its own SDF; ``kind`` is just its used flag and a preset fills the slots it needs.
SDF_LAYOUT = ("box", "box", "box", "box", "sphere", "capsule", "capsule", "capsule", "torus", "tetra", "hourglass", "pegs")
assert len(SDF_LAYOUT) == SDF_SLOTS
SDF_UNIFORMS = ("sdf_on",) + tuple(f"q{k}{f}" for k in range(SDF_SLOTS) for f in SDF_FIELDS)
SDF_SHAPES = ("sdf_sphere", "sdf_cube", "sdf_tetra", "sdf_torus", "sdf_hourglass", "sdf_toy")
#: The chamber-shape select's options (key, label): the polygons (extruded through the depth) and the SDF solids.
CHAMBER_CHOICES = (("box", "box (open basin)"), ("waterwheel", "waterwheel: a nozzle falls on a hinged paddle wheel (box)"), ("funnel", "funnel"), ("hexagon", "hexagon"), ("ramp", "ramp"),
                   ("sdf_sphere", "sphere (SDF)"), ("sdf_cube", "cube (SDF)"), ("sdf_tetra", "tetrahedron (SDF)"),
                   ("sdf_torus", "toroidal shell (SDF)"), ("sdf_hourglass", "hourglass (SDF)"),
                   ("sdf_toy", "oil & glycerine toy: ramps, throat, pegs (SDF)"))
UNIFORMS = (("mode", "use_image", "half", "nozzle_y", "bar_half", "cols", "rows", "lays", "cell", "dh", "bar_z", "k_run",
             "nozzle_x", "nozzle_z", "in_dx", "in_dy", "in_dz", "e1x", "e1y", "e1z", "e2x", "e2y", "e2z",
             "spread", "nozzle_speed", "emit_rate")
            + POLYGON_UNIFORMS
            + ("grav_x", "grav_y", "grav_z", "lid", "strata", "omega", "hertz", "coh", "spin_drag", "temp", "fl_rho", "fl_mu", "lognormal", "bi_ratio", "bi_frac",
               "wt0", "wt1", "wt2", "wt3", "case_omega", "case_domega", "case_omega_x", "case_omega_y",
               "case_acc_x", "case_acc_y", "case_acc_z",
               "case_domega_x", "case_domega_y", "pivot_x", "pivot_y", "pivot_z")
            + _SPECIES_UNIFORMS + SDF_UNIFORMS)
#: The uniforms the PAGE drives moment by moment (no rebuild, no reset): the gravity vector (the phone's tilt), ``lid`` and
#: ``rows`` (a ceiling and the grid's height, which the page closes while a sensor drives gravity), and the live tunables.  The
#: server sends their defaults; the page's runtime owns them after that and LOGS each change with its step, so a re-run
#: (Continue) reproduces it exactly.
LIVE_PARAMS = tuple(k for k, v in PARAMS.items() if not v[5])
RUNTIME_INPUTS = ("grav_x", "grav_y", "grav_z", "lid", "rows", "strata", "case_omega", "case_domega", "case_omega_x", "case_omega_y",
                  "case_domega_x", "case_domega_y", "case_acc_x", "case_acc_y", "case_acc_z", "omega", "hertz", "coh", "spin_drag", "temp", "k_run",
                  "nozzle_speed", "fl_rho", "fl_mu") \
    + tuple(f"{k}{s}" for k in ("rho", "mu", "zeta", "roll") for s in range(len(SPECIES)))
IOTA = ("pid",)                        # columns the generated shader derives from its invocation index
#: ``ke``..``n_drop`` are the law's DIAGNOSTICS: reduced by a fixed-order tree, so element 0 holds the total over all ids
#: (kinetic + rotational energy, the largest speed squared, and the counts of the ids that are not finite, outside the
#: chamber, parked, live, plus the contacts the neighbour walk dropped).  The four classes partition the ids.
#: ``n_out_x``, ``n_out_y``, ``n_out_z`` and ``n_sdf_gone`` say WHY ids are ``n_out`` in the chamber law: past a side
#: wall, under the floor, past the plexiglass, on the wrong side of the SDF.  An id may meet more than one test, so they
#: need not add up to ``n_out`` (case a0e9535f).  With an ``environment`` its own ``contains`` decides, and they are 0.
DIAGNOSTICS = ("ke", "vmax2", "n_nan", "n_out", "n_parked", "n_live", "n_drop", "n_out_x", "n_out_y", "n_out_z", "n_sdf_gone")
OUTPUTS = tuple(f"{s}_next" for s in STATE) + ("cr", "cg", "cb", "rad", "shown") + DIAGNOSTICS
ARGUMENTS = STATE + CONSTANTS + UNIFORMS
#: The HINGED BODY (the waterwheel), the 2-D law's (``fountain.py``) in 3-D: present only in the BODY VARIANT of the law (``make_law(.., body=True)``),
#: whose argument list adds the two replicated state columns ``bth`` (angle about the hinge axis, counterclockwise) and ``bom`` (angular velocity) and the
#: uniforms below; the default law has none of it (its signature, products and sizes are unchanged).  The body is a hub disc and ``body_np`` capsule paddles
#: in the x-y plane about the hinge (``body_x, body_y``), EXTRUDED through the whole slab depth: the hinge axis is z.
BODY_STATE = ("bth", "bom")
BODY_UNIFORMS = ("body_x", "body_y", "body_rh", "body_pl", "body_ht", "body_np", "body_i", "body_gam", "body_alpha", "body_tau")
BODY_RUNTIME_INPUTS = ("body_i", "body_gam", "body_alpha", "body_tau")
BODY_DIAGNOSTICS = ("body_th", "body_om", "body_tq")
BODY_SHAPES = ("waterwheel", "sdf_toy")
BODY_ARGUMENTS = STATE + BODY_STATE + CONSTANTS + UNIFORMS + BODY_UNIFORMS
BODY_OUTPUTS = tuple(f"{s}_next" for s in STATE + BODY_STATE) + ("cr", "cg", "cb", "rad", "shown") + DIAGNOSTICS + BODY_DIAGNOSTICS
#: The GRAIN POSE: present only in the POSE VARIANT of the law (``make_law(.., pose=True)``), whose argument list adds each grain's orientation, the unit
#: quaternion ``qx qy qz qw`` (Studio's: ``studio_rigid_dynamics.RigidContactProgram.state_names``; a grain is placed unrotated, (0, 0, 0, 1)), and per
#: species its INERTIA TENSOR in body coordinates (the law takes its inverse itself, from the tensor it multiplies, so the pair agrees to the working
#: precision); the default law has none of it (its signature, products and sizes are unchanged).
#: The tensor is carried as a SHAPE, ``I / (m r^2)``: the pure number the sphere law holds as the constant ``SPHERE_INERTIA`` (``0.4 * mass * radius *
#: radius``).  A grain's own tensor is the shape times its own mass and current radius squared, so it follows the size jitter and a swelling grain as
#: the sphere's does, and needs no length or mass scale between a saved object's units and the law's.  The torque update is
#: ``w += R inverse(I_body) R^T torque dt`` and the quaternion is turned by ``studio_rigid_dynamics.advance_orientation``, which keeps the world angular
#: momentum as the body frame rotates.  With ``hulls`` a species meets the walls and other grains with its hull (``hull_pair_table``).
#: THE SETTLE SPRING (the owner, 2026-12-30: "a brownean+settle spring like a confined brownean"; the confinement is the static pressure
#: of what the grain rests on).  Each grain also carries an ANCHOR ``sx sy sz``, a point in the world.  A spring of its CONTACTS' stiffness
#: (``omega^2 m_eff`` and damping ``2 zeta omega m_eff``, each contact's effective mass and damping ratio weighted by its normal force) pulls
#: the grain toward it, its part along the summed contact push removed (it
#: never holds a grain up off what it rests on), and its pull capped at the grip the contacts are not already spending: the sum of
#: ``mu x`` each contact's normal force less the friction each already applies (so a sliding grain feels its kinetic friction, not twice
#: it).  Past the cap the anchor slides after the grain, kept at the cap's stretch: a free or flowing grain drags its anchor with it and
#: feels nothing; a resting one is held still, where the friction alone (a slip-speed damper) lets it creep under any sideways load.  With
#: ``temp`` > 0 a held grain's Langevin jitter is confined to that well, and a kick past the grip moves the anchor (the grain hops).  The
#: anchor RIDES WITH THE SUPPORTS: each step it moves by the velocity of what the grain is pressed against (the grain's own less its mean
#: velocity relative to its contacts, weighted by their normal forces), and the dashpot damps that relative velocity, so a grain on a
#: moving support is carried, and two grains pressed together in mid-air hold each other with equal and opposite springs (their momentum
#: is kept, whatever their masses).  A grain touching several others pulls toward ONE anchor, with no exact counterpart in each of them:
#: a free-floating cluster of three or more keeps its momentum only within its grip.
#: THE HELD TURN (the owner, 2026-12-30: "Yes, hold turn"; "maybe make that a configurable": the uniform ``settle_turn``, 1 on, 0 exactly
#: off).  The settle spring's counterpart for rolling: each grain also carries a TWIST ``twx twy twz``, the turn it has rolled relative to
#: what it is pressed against since it was last held (a small-angle vector, across the summed contact push).  A couple of the contacts'
#: rolling stiffness (``omega^2 I_roll`` and damping ``2 zeta omega I_roll``, each contact's rolling moment weighted by its normal force)
#: turns the grain back against it, capped at the rolling resistance its contacts are not already spending (``roll N reff`` less the
#: rolling couple each applies); past the cap the twist is kept at the cap's, so a grain rolls freely once its rolling resistance is
#: exceeded.  Without it rolling resistance is a spin damper only and a grain rolls down any slope however small (measured compiled,
#: 2026-12-30: a sphere resting on a cube rolled off the cube's 0.14 degree tilt).  It is a pure couple: a pair's two twists are equal
#: and opposite (each advances by the pair's relative spin, opposite in the two lanes), so a pair keeps its angular momentum.
QUAT_STATE = ("qx", "qy", "qz", "qw")
ANCHOR_STATE = ("sx", "sy", "sz")
TWIST_STATE = ("twx", "twy", "twz")
POSE_STATE = QUAT_STATE + ANCHOR_STATE + TWIST_STATE
POSE_UNIFORMS = tuple(f"inertia_{i}{j}_{s}" for s in range(len(SPECIES)) for i in range(3) for j in range(3)) + ("settle_spring",
                                                                                                                 "settle_turn")
SPHERE_INERTIA = 0.4


def law_layout(body: bool = False, pose: bool = False) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """(state, arguments, outputs) of a law variant.  With neither it is (``STATE``, ``ARGUMENTS``, ``OUTPUTS``); with ``body`` alone the BODY lists."""
    state = STATE + (POSE_STATE if pose else ()) + (BODY_STATE if body else ())
    arguments = state + CONSTANTS + UNIFORMS + (BODY_UNIFORMS if body else ()) + (POSE_UNIFORMS if pose else ())
    outputs = tuple(f"{s}_next" for s in state) + ("cr", "cg", "cb", "rad", "shown") + DIAGNOSTICS + (BODY_DIAGNOSTICS if body else ())
    return state, arguments, outputs


def hull_table(hulls) -> tuple:
    """ONE HULL PER SPECIES for the pose variant: per species ``None`` (the species stays a sphere) or the vertices of its convex hull in body
    coordinates about the centre of mass, divided by the body's radius (a saved Studio object's ``hull["vertices"] / radiusM``: the same radius
    its inertia shape is divided by, so the law's grain radius stands for the saved radius in both).  The vertices are constants of the traced
    law, as Studio's are.  Returned as float32-representable tuples."""
    if len(hulls) != len(SPECIES):
        raise ValueError(f"one hull (or None) per species is required ({len(SPECIES)})")
    table = []
    for s, hull in enumerate(hulls):
        if hull is None:
            table.append(None)
            continue
        points = np.asarray(hull, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 4 or not np.all(np.isfinite(points)):
            raise ValueError(f"species {s}: a hull is at least four finite vertices (x, y, z)")
        table.append(tuple(tuple(float(c) for c in row) for row in _f32(points)))
    return tuple(table)


#: Padding of the fixed-size per-species hull tables: a vertex that is absent (weight 0), and a plane that is never the nearest (its signed
#: distance n . p - offset is -1e30 for every p).
_NO_VERTEX = (0.0, 0.0, 0.0, 0.0)
_NO_PLANE = (0.0, 0.0, 0.0, 1.0e30, 0.0)
#: How far outside the other hull (in mean radii of the pair) a vertex still counts as inside it.  A corner of a hull set flush on another lies
#: exactly on the other's side planes; this is the same kind of geometric contact margin Studio's ``convex_triangle_contacts`` keeps
#: (its ``margin``, 1e-5 m for a 10 mm body).
HULL_CONTACT_SKIN = 1.0e-3


def hull_pair_table(table) -> tuple:
    """The GRAIN-PAIR geometry of a ``hull_table``: per species its convex hull's vertices ``(x, y, z, 1)`` and its outward face planes
    ``(nx, ny, nz, offset, 1)`` (unit normal, ``n . p <= offset`` inside; the 1 marks a real plane), both in grain radii and padded to ONE count across the species
    (``_NO_VERTEX``, ``_NO_PLANE``; a species that stays a sphere is all padding), so every pair is the same branch-free evaluation.

    The hull is the convex envelope of the given vertices (``scipy.spatial.ConvexHull``, as ``studio_scene_prepare`` builds Studio's), and
    exactly coplanar triangles are one plane (``studio_rigid_collision.convex_contact_features``, its exact f32 rule).  Every vertex must lie
    within the grain's radius (|v| <= 1): the neighbour grid's cell is the largest grain DIAMETER, so a corner beyond the radius could touch a
    grain the walk never visits.  Returns ``(vertices, planes, carries)``, ``carries`` 1.0 or 0.0 per species."""
    from scipy.spatial import ConvexHull
    from meowdoku.studio_rigid_collision import convex_contact_features
    per = []
    for s, hull in enumerate(table):
        if hull is None:
            per.append(None)
            continue
        points = np.asarray(hull, dtype=np.float64)
        if float(np.max(np.linalg.norm(points, axis=1))) > 1.0 + 1.0e-6:
            raise ValueError(f"species {s}: a hull vertex lies beyond the grain radius (|v| > 1); the neighbour grid would miss its contacts")
        envelope = ConvexHull(points)
        facets = []
        for triangle, equation in zip(envelope.simplices, envelope.equations, strict=True):
            a, b, c = map(int, triangle)
            if np.dot(np.cross(points[b] - points[a], points[c] - points[a]), equation[:3]) < 0:
                b, c = c, b
            facets.append((a, b, c))
        faces, _edges = convex_contact_features(points.tolist(), facets)
        planes = []
        for a, b, c in faces:
            normal = np.cross(points[b] - points[a], points[c] - points[a])
            normal = normal / np.linalg.norm(normal)
            planes.append(tuple(float(v) for v in _f32(np.append(normal, np.dot(normal, points[a])))) + (1.0,))
        vertices = tuple(tuple(float(v) for v in points[k]) + (1.0,) for k in sorted(set(map(int, envelope.vertices))))
        per.append((vertices, tuple(planes)))
    if all(entry is None for entry in per):
        raise ValueError("hull grain pairs need at least one species with a hull")
    vertex_count = max(len(entry[0]) for entry in per if entry is not None)
    plane_count = max(len(entry[1]) for entry in per if entry is not None)
    vertices = tuple(((entry[0] if entry else ()) + (_NO_VERTEX,) * (vertex_count - len(entry[0] if entry else ()))) for entry in per)
    planes = tuple(((entry[1] if entry else ()) + (_NO_PLANE,) * (plane_count - len(entry[1] if entry else ()))) for entry in per)
    return vertices, planes, tuple(0.0 if entry is None else 1.0 for entry in per)


def pose_uniforms(shapes=None) -> dict[str, float]:
    """The pose variant's inertia columns as float32-representable values.  ``shapes``: per species one symmetric positive definite 3x3 tensor in
    body coordinates about the centre of mass, divided by the body's mass and its radius squared (a saved Studio object's ``inertiaKgM2 / (massKg *
    radiusM ** 2)``).  ``None`` is the sphere's ``SPHERE_INERTIA`` x identity for every species."""
    if shapes is None:
        shapes = [np.eye(3) * SPHERE_INERTIA] * len(SPECIES)
    if len(shapes) != len(SPECIES):
        raise ValueError(f"one inertia shape per species is required ({len(SPECIES)})")
    out: dict[str, float] = {}
    for s, shape in enumerate(shapes):
        tensor = np.asarray(shape, dtype=np.float64)
        if tensor.shape != (3, 3) or not np.all(np.isfinite(tensor)):
            raise ValueError(f"species {s}: the inertia shape is a finite 3x3 tensor")
        tensor = _f32(tensor)
        if not np.array_equal(tensor, tensor.T) or float(np.linalg.eigvalsh(tensor)[0]) <= 0.0:
            raise ValueError(f"species {s}: the inertia shape must be symmetric and positive definite")
        for i in range(3):
            for j in range(3):
                out[f"inertia_{i}{j}_{s}"] = float(tensor[i, j])
    out["settle_spring"] = 1.0                                   # the settle spring on (0 is exactly off: the pose law's motion is the plain law's)
    out["settle_turn"] = 1.0                                     # the held turn on (0 is exactly off: rolling resistance is then a spin damper only)
    return out


def spring_graph_arguments(slots: int) -> tuple[str, ...]:
    """Runtime columns for paired node edges in the optional fountain graph."""
    if type(slots) is not int or slots < 1:
        raise ValueError("spring graph needs a positive fixed neighbor capacity")
    return ("spring_group", "spring_intergrain") + tuple(
        name for slot in range(slots) for name in
        (f"spring_j{slot}", f"spring_rest{slot}", f"spring_k{slot}",
         f"spring_damp{slot}", f"spring_on{slot}"))
WHEEL_RADIUS = 0.30                    # the wheel's outer reach at the reference basin (x the basin scale s)
WHEEL_HUB = 0.2                        # hub radius / reach
WHEEL_PADDLE_HALF = 0.012              # paddle half thickness (about one grain radius: it does not scale with the basin)
WHEEL_DENSITY = 3.0                    # wheel material, x the grain's density 1 (mass per VOLUME; the wheel is extruded through the depth): sets the reference inertia
WHEEL_NOZZLE_BAR = 0.04                # the inlet's half width at the reference basin (x s): a stream, not a curtain

TAU = 2.0 * math.pi


def merge_exchange_stages(n: int) -> list[tuple[int, int, int]]:
    """Knuth 5.2.2 Algorithm M (merge exchange) for any ``n``: the sorting network as stages
    ``(p, d, r)`` -- compare-exchange ``(i, i + d)`` for every ``i`` with ``bit_p(i) == r`` (r in {0, 1})
    and ``i + d < n``.  The pairs of a stage are disjoint, so a stage is one dispatch."""
    stages: list[tuple[int, int, int]] = []
    if n < 2:
        return stages
    t = (n - 1).bit_length()
    p = 1 << (t - 1)
    while p > 0:
        q, r, d = 1 << (t - 1), 0, p
        while d > 0:
            stages.append((p, d, 1 if r else 0))
            d, q, r = q - p, q >> 1, p
        p >>= 1
    return stages


def reduction_shifts(n: int) -> list[int]:
    """The shifts 1, 2, 4 .. of the law's fixed-order reduction (each is a gather, so a dispatch): after them element 0
    of a reduced column holds the total over all ``n`` ids."""
    return [1 << k for k in range((n - 1).bit_length())] if n > 1 else []


def pad_count(n: int) -> int:
    """The sort length: ``n`` rounded up to a power of two."""
    return 1 << max(1, (int(n) - 1).bit_length())


ASPECT_MIN, ASPECT_MAX = 0.35, 3.0     # the viewport aspects (width / height) a basin will stretch to
VIEW_BOTTOM, VIEW_TOP, VIEW_SIDE = 0.05, 1.35, 1.02


def fit_scale(s: float, aspect: float) -> float:
    """The width factor ``k`` of a basin whose VIEW (side walls to the top of the plume) has width:height ``aspect``.
    The pile keeps its area: width goes as ``s k`` and the nozzle height as ``0.6 s / k + 0.7`` (a narrower basin
    heaps the pile higher), so the view is ``2 VIEW_SIDE s k`` wide and ``VIEW_BOTTOM s + 0.7 + VIEW_TOP + 0.6 s / k`` tall;
    equating the ratio to ``aspect`` is a quadratic in ``k``."""
    a = min(max(float(aspect), ASPECT_MIN), ASPECT_MAX)
    b = a * (0.7 + VIEW_TOP + VIEW_BOTTOM * s)
    w = 2.0 * VIEW_SIDE * s
    return (b + math.sqrt(b * b + 4.0 * w * 0.6 * a * s)) / (2.0 * w)


def basin(n: int, aspect: float | None = None, cell: float = CELL, shape: str | None = None) -> dict[str, float]:
    """Geometry for ``n`` active ids: basin and nozzle scale with sqrt(n / N_BASE).  ``aspect`` (the screen's
    width / height, clamped) stretches it to fill that screen at the same pile area; ``None`` is the reference basin.
    ``cell`` is the grid cell (``cell_of``).  Every number the law needs is a RUNTIME uniform (see ``uniforms``).
    An SDF ``shape`` is not stretched to the screen: its solid keeps its DESIGNED proportions (``sdf_design``: scaled by the id count and the grain
    size) and the view, grid and lid follow the solid's bounding box plus a margin of three cells."""
    s = math.sqrt(n / N_BASE)
    if shape in SDF_SHAPES:
        c, w, top = sdf_design(shape, s, cell)
        half = w + 2.0 * c
        cols = int(math.ceil(2.0 * half / cell))
        rows = int(math.ceil((top + 0.1) / cell))
        return {"scale": s, "stretch": 1.0, "width": 2.0 * half, "half": half, "nozzle_y": top, "bar_half": 0.8 * s, "cols": cols, "rows": rows,
                "cells": cols * rows, "cell": cell, "view": (-(w + 3.0 * c), w + 3.0 * c, -VIEW_BOTTOM * s, top + 3.0 * c),
                "sdf_w": w, "sdf_top": top}
    k = 1.0 if not aspect else fit_scale(s, aspect)
    width = WIDTH_BASE * s * k
    nozzle_y = 0.6 * s / k + 0.7
    cols = int(math.ceil(width / cell))
    rows = int(math.ceil((nozzle_y + 0.1) / cell))
    return {"scale": s, "stretch": k, "width": width, "half": width / 2.0, "nozzle_y": nozzle_y, "bar_half": 0.8 * s * k,
            "cols": cols, "rows": rows, "cells": cols * rows, "cell": cell,
            "view": (-VIEW_SIDE * s * k, VIEW_SIDE * s * k, -VIEW_BOTTOM * s, nozzle_y + VIEW_TOP)}


def tilt_inputs(n: int, aspect: float | None = None, cell: float = CELL, shape: str | None = None) -> dict[str, float]:
    """What the page writes to the runtime inputs ``lid`` and ``rows`` while a sensor drives gravity: a ceiling above the
    jet's reach and a grid tall enough to cover everything under it."""
    geo = basin(n, aspect, cell, shape)
    lid = geo["nozzle_y"] + LID_ABOVE
    return {"lid": float(_f32(lid)), "rows": float(math.ceil(lid / cell))}


def depth_cap(n: int, cell: float = CELL, aspect: float | None = None, shape: str | None = None) -> float:
    """The deepest box that ``n`` ids can have: the cell index (cols x rows x lays) is a float32 whole number, so it must stay under
    ``KEY_MAX`` (< 2**24).  The cap is whole cells of ``cell`` (every size below 10M clears the default depth; 10M is capped lower)."""
    geo = basin(n, aspect, cell, shape)
    lays = KEY_MAX // (geo["cols"] * (geo["rows"] + ROWS_MARGIN))
    return max(1, lays) * cell


def board_size(view) -> tuple[float, float]:
    """The free board (scene units) a basin view maps onto: the view's aspect, the reference basin's area."""
    a = (view[1] - view[0]) / (view[3] - view[2])
    ref = basin(N_BASE)["view"]
    a0 = (ref[1] - ref[0]) / (ref[3] - ref[2])
    return (10.5, 10.5 / a) if a >= a0 else (13.5 * a, 13.5)


def shape_vertices(shape: str, geo: dict[str, float]) -> list[tuple[float, float]]:
    """The basin outline as a polyline (at most ``NV`` vertices; the law pads it by repeating the last), the chamber on its
    LEFT as it runs (counterclockwise).  ``box`` is the old basin: a floor and two side walls, open top, tall (it keeps the
    splash).  Every other shape is a CLOSED polygon (its first vertex repeated, so its top is its own ceiling) INSCRIBED in the
    visible sim window in BOTH axes, centred: |x| <= the window's half-width less a margin of three grain diameters, from the
    floor (y = 0) to the window's top less that margin, as large as fits.  ``hexagon``; ``funnel`` a vessel with a V bottom
    that narrows to its throat; ``ramp`` a vessel with a sloping floor."""
    h, ny = geo["half"], geo["nozzle_y"]
    if shape == "box":
        top = ny + 2.5
        return [(-h, top), (-h, 0.0), (h, 0.0), (h, top)]
    margin = 3.0 * geo.get("cell", CELL)
    w = 0.5 * (geo["view"][1] - geo["view"][0]) - margin          # the window is centred on x = 0
    top = geo["view"][3] - margin
    mid = 0.5 * top
    if shape == "funnel":
        return [(-w, top), (-w, 0.55 * top), (-0.2 * w, 0.0), (0.2 * w, 0.0), (w, 0.55 * top), (w, top), (-w, top)]
    if shape == "hexagon":
        return [(-w, mid), (-0.5 * w, 0.0), (0.5 * w, 0.0), (w, mid), (0.5 * w, top), (-0.5 * w, top), (-w, mid)]
    if shape == "ramp":
        return [(-w, top), (-w, 0.3 * top), (w, 0.0), (w, top), (-w, top)]
    raise ValueError(f"unknown chamber shape {shape!r}")


def chord(verts: list[tuple[float, float]], y: float) -> tuple[float, float]:
    """The x extent of the chamber at height ``y``: the leftmost and rightmost crossings of the outline."""
    xs = []
    for (ax, ay), (bx, by) in zip(verts[:-1], verts[1:]):
        if (ay - y) * (by - y) <= 0.0 and ay != by:
            xs.append(ax + (bx - ax) * (y - ay) / (by - ay))
    return (min(xs), max(xs)) if xs else (-1.0e9, 1.0e9)


def inlet_spec(inlet: str, geo: dict[str, float], p: dict[str, float], verts: list[tuple[float, float]] | None = None) -> dict[str, float]:
    """The inlet (a tube: position, direction, cross-section) for a preset, as the law's uniforms.  ``fountain`` is the old
    bar with a fan; the others are colinear tubes (``spread`` 0 unless the page raised it)."""
    h, ny = geo["half"], geo["nozzle_y"]
    if inlet == "fountain":
        pos, d, half_w = (0.0, ny, 0.0), (0.0, 1.0, 0.0), geo["bar_half"]
    elif inlet == "jet":
        pos, d, half_w = (0.0, 0.25 * ny, 0.0), (0.0, 1.0, 0.0), 0.04
    elif inlet == "pour":
        pos, d, half_w = (0.0, ny, 0.0), (0.0, -1.0, 0.0), 0.04
    elif inlet == "side":
        pos, d, half_w = (-h + 0.06, 0.55 * ny, 0.0), (1.0, 0.25, 0.0), 0.04
    else:
        raise ValueError(f"unknown inlet {inlet!r}")
    if verts is not None:
        # INSIDE the shape: the source's centre goes to within the chamber's chord at its height (and below the top), and the
        # bar is narrowed to 80% of the chord's half-width there
        margin = 3.0 * geo.get("cell", CELL)
        top = max(v[1] for v in verts) - margin
        y = min(pos[1], top)
        xl, xr = chord(verts, y)
        cx = min(max(pos[0], xl + margin), xr - margin) if xr - xl > 2 * margin else 0.5 * (xl + xr)
        half_w = min(half_w, 0.8 * 0.5 * (xr - xl))
        pos = (cx, y, pos[2])
    norm = math.sqrt(sum(c * c for c in d))
    d = tuple(c / norm for c in d)
    ref = (0.0, 0.0, 1.0) if abs(d[2]) <= 0.9 else (1.0, 0.0, 0.0)          # e1 = d x ref, e2 = d x e1
    e1 = (d[1] * ref[2] - d[2] * ref[1], d[2] * ref[0] - d[0] * ref[2], d[0] * ref[1] - d[1] * ref[0])
    n1 = math.sqrt(sum(c * c for c in e1))
    e1 = tuple(c / n1 for c in e1)
    e2 = (d[1] * e1[2] - d[2] * e1[1], d[2] * e1[0] - d[0] * e1[2], d[0] * e1[1] - d[1] * e1[0])
    return {"nozzle_x": pos[0], "nozzle_y": pos[1], "nozzle_z": pos[2], "bar_half": half_w,
            "in_dx": d[0], "in_dy": d[1], "in_dz": d[2], "e1x": e1[0], "e1y": e1[1], "e1z": e1[2],
            "e2x": e2[0], "e2y": e2[1], "e2z": e2[2]}


def inlet_default_spread(inlet: str) -> float:
    return PARAMS["spread"][4] if inlet == "fountain" else 0.0


# ----------------------------------------------- SDF chambers: presets, slots, the inlet fit (host side)
def _slot(kind: str, role: str, cx: float, cy: float, cz: float, rot: float, *p: float) -> dict[str, float]:
    """One SDF primitive slot as uniforms ``{field: value}`` (``p`` pads with zeros to p0..p5)."""
    ps = list(p) + [0.0] * (6 - len(p))
    return {"kind": float(SDF_KINDS[kind]), "role": 0.0 if role == "fluid" else 1.0, "cx": cx, "cy": cy, "cz": cz, "rot": rot,
            **{f"p{i}": float(ps[i]) for i in range(6)}}


def _ramp_slot(high: tuple[float, float], low: tuple[float, float], rad: float, half_z: float) -> dict[str, float]:
    """A RAMP from its ``high`` end to its ``low`` end (x, y), thickened by ``rad`` and spanning the depth (``half_z`` past the glass): a capsule
    slot whose segment is stretched across z."""
    (hx, hy), (lx, ly) = high, low
    return _slot("capsule", "solid", 0.5 * (hx + lx), 0.5 * (hy + ly), 0.0, math.atan2(ly - hy, lx - hx),
                 0.5 * math.hypot(hx - lx, hy - ly), rad, half_z)


_TET_C = math.sqrt(8.0) / 3.0
_TET_S = math.sqrt(3.0) / 2.0
TET_X, TET_Z_HI, TET_Z_LO = _TET_S * _TET_C, _TET_C, 0.5 * _TET_C         # a unit-circumradius tetrahedron's extents (apex up)
TET_Z_MID = 0.5 * (TET_Z_HI - TET_Z_LO)                                     # its z extent is [-TET_Z_LO, TET_Z_HI]: the slot is shifted to centre it
TET_HALF_Z = 0.5 * (TET_Z_HI + TET_Z_LO)
Z_MARGIN_CELLS = 1.5                                                          # a solid keeps this many cells from the front and back glass


HOURGLASS_ASPECT = 2.6                 # the hourglass is 2.6 half-widths tall


def sdf_design(shape: str, s: float, c: float) -> tuple[float, float, float]:
    """``(cell, w, top)``: the DESIGNED bounding box of an SDF chamber, |x| <= w and 0 <= y <= top, for the id scale ``s`` (sqrt(n / N_BASE)) and the
    grain cell ``c``.  The half-width is the reference window's (the same at any screen aspect); the height is the solid's own: a sphere, cube and
    torus are as tall as wide, the tetrahedron stands at its natural 4/3 circumradius, the hourglass is ``HOURGLASS_ASPECT`` half-widths and the toy is as
    tall as the shared ``toy_design.toy_parts`` geometry needs."""
    w = max(VIEW_SIDE * s - 3.0 * c, 4.0 * c)
    if shape in ("sdf_sphere", "sdf_cube", "sdf_torus"):
        return c, w, 2.0 * w
    if shape == "sdf_tetra":
        return c, w, (4.0 / 3.0) * w / TET_X
    if shape == "sdf_hourglass":
        return c, w, max(HOURGLASS_ASPECT * w, 30.0 * c)
    if shape == "sdf_toy":
        w = max(w, 6.0 * c)
        return c, w, _toy_design.toy_parts(w, c, [species[1] for species in SPECIES])["top"]
    raise ValueError(f"unknown SDF chamber {shape!r}")


def window_fit(shape: str, geo: dict[str, float]) -> tuple[float, float, float]:
    """(cell, w, top): the designed bounding box of the SDF solid (``sdf_design``) for the basin ``geo``'s id scale and cell."""
    return sdf_design(shape, geo["scale"], geo.get("cell", CELL))


def _torus_fit(big: float, c: float, dm: float) -> float:
    """The tube radius of the toroidal shell whose outer radius is ``big``: a quarter of it, at least four cells, at most 0.4 of it and the depth."""
    return min(max(0.25 * big, 4.0 * c), 0.4 * big, dm)


def sdf_default_depth(shape: str, geo: dict[str, float]) -> float:
    """The depth an SDF chamber is built for when the page has not set one: the z extent of the designed solid (``sdf_design``), plus the margin
    to the glass (a sphere needs a ball's depth; the toy keeps the old default, its parts all run through the depth)."""
    c, w, top = window_fit(shape, geo)
    if shape == "sdf_toy":
        return DEPTH_DEFAULT
    if shape in ("sdf_sphere", "sdf_cube"):
        ext = min(w, 0.5 * top)
    elif shape == "sdf_tetra":
        ext = TET_HALF_Z * min(w / TET_X, 0.75 * top)
    elif shape == "sdf_torus":
        ext = _torus_fit(min(w, 0.5 * top), c, 1.0e9)
    elif shape == "sdf_hourglass":
        ext = w
    else:
        raise ValueError(f"unknown SDF chamber {shape!r}")
    return 2.0 * ext + 2.0 * Z_MARGIN_CELLS * c


def sdf_preset(shape: str, geo: dict[str, float], dh: float) -> dict[str, Any]:
    """An SDF chamber as slots (pure data): the solid in its DESIGNED box (``sdf_design``: |x| <= w, 0 <= y <= top; the view follows it) AND in
    the depth (|z| <= dh less ``Z_MARGIN_CELLS`` cells), as large as fits; and where its inlet goes (``nozzle_y``) -- the inlet is then fitted
    inside the fluid by ``fit_inlet``.  Revolved and standing solids are centred in z; the toy's parts all run through the depth."""
    c, w, top = window_fit(shape, geo)
    dm = max(dh - Z_MARGIN_CELLS * c, 0.5 * c)
    slots: list[dict[str, float]] = []
    bar = 0.4 * w
    if shape == "sdf_sphere":
        rad = min(w, 0.5 * top, dm)
        slots.append(_slot("sphere", "fluid", 0.0, rad, 0.0, 0.0, rad))
        nozzle_y = rad
    elif shape == "sdf_cube":
        half = min(w, 0.5 * top, dm)
        slots.append(_slot("box", "fluid", 0.0, half, 0.0, 0.0, half, half, half, min(2.0 * c, 0.5 * half)))
        nozzle_y = half
    elif shape == "sdf_tetra":
        rad = min(w / TET_X, dm / TET_HALF_Z, 0.75 * top)
        slots.append(_slot("tetra", "fluid", 0.0, rad / 3.0, -TET_Z_MID * rad, 0.0, rad))
        nozzle_y = rad / 3.0
    elif shape == "sdf_torus":
        big = min(w, 0.5 * top)
        tube = _torus_fit(big, c, dm)
        slots.append(_slot("torus", "fluid", 0.0, big, 0.0, 0.0, big - tube, tube))
        nozzle_y = big + big - tube
    elif shape == "sdf_hourglass":
        top_w = min(w, dm)
        slots.append(_slot("hourglass", "fluid", 0.0, 0.5 * top, 0.0, 0.0, top_w, min(max(0.1 * top_w, 3.5 * c), 0.5 * top_w), 0.5 * top, 0.0, 0.0))
        nozzle_y = 0.75 * top
    elif shape == "sdf_toy":
        d = _toy_design.toy_parts(w, c, [species[1] for species in SPECIES])
        pg = d["pegs"]
        slots.append(_slot("hourglass", "fluid", 0.0, d["yc"], 0.0, 0.0, w, d["throat"], d["yc"], d["slope"], 1.0))
        join = d["yc"] + d["delta"]
        slots.append(_slot("box", "fluid", 0.0, 0.5 * (join + d["top"]), 0.0, 0.0,
                           w, 0.5 * (d["top"] - join), dh + 2.0 * c, 0.0))
        for ramp in d["ramps"]:
            for kind, a, b in ramp["pieces"]:
                if kind == "capsule":
                    slots.append(_ramp_slot(a, b, ramp["r"], dh + 2.0 * c))
                else:
                    slots.append(_slot("box", "solid", 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.0,
                                       math.atan2(b[1] - a[1], b[0] - a[0]),
                                       0.5 * math.hypot(b[0] - a[0], b[1] - a[1]) + ramp["r"], ramp["r"], dh + 2.0 * c, ramp["r"]))
        slots.append(_slot("pegs", "solid", pg["cx"], pg["cy"], 0.0, 0.0,
                           pg["px"], pg["py"], pg["r"], pg["cols"], pg["rows"], 1.0))
        nozzle_y = d["nozzle_y"]
        bar = 0.25 * w
    else:
        raise ValueError(f"unknown SDF chamber {shape!r}")
    return {"slots": slots, "nozzle_y": nozzle_y, "top": top, "half": w, "bar": bar}


def slot_uniforms(slots: list[dict[str, float]]) -> dict[str, float]:
    """Each slot dict goes to the next free slot of its kind (``SDF_LAYOUT``); the rest are unused (all zero)."""
    names = {v: k for k, v in SDF_KINDS.items()}
    placed: dict[int, dict[str, float]] = {}
    for slot in slots:
        kind = names[int(slot["kind"])]
        free = [k for k in range(SDF_SLOTS) if SDF_LAYOUT[k] == kind and k not in placed]
        if not free:
            raise ValueError(f"a chamber has at most {SDF_LAYOUT.count(kind)} SDF slots of kind {kind}")
        placed[free[0]] = slot
    out = {"sdf_on": 1.0 if slots else 0.0}
    for k in range(SDF_SLOTS):
        out.update({f"q{k}{f}": float(placed.get(k, {}).get(f, 0.0)) for f in SDF_FIELDS})
    return out


def chamber_distance(u: dict[str, float], xs, ys, zs) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The law's own ``sdf_field`` (the same code, on the NumPy backend) at points: ``(d, nx, ny, nz)``.  Host side: the mesh, the inlet check, tests."""
    xs, ys, zs = (np.asarray(v, dtype=np.float64) for v in (xs, ys, zs))
    xs, ys, zs = np.broadcast_arrays(xs, ys, zs)
    q = lambda k, f: AbstractTensor.get_tensor(np.asarray(float(_f32(np.float64(u[f"q{k}{f}"])))))
    out = sdf_field(AbstractTensor.get_tensor(xs), AbstractTensor.get_tensor(ys), AbstractTensor.get_tensor(zs), q)
    return tuple(np.asarray(v.numpy(), dtype=np.float64) for v in out)


def source_points(u: dict[str, float], bar_half: float, bar_z: float, na: int = 21, nb: int = 9) -> np.ndarray:
    """Points of the inlet's source volume (the rectangle ``bar_half`` x ``bar_z`` about the nozzle, across the stream; the grains leave within
    +-BAR_HEIGHT/2 of it along the stream), shape (3, count)."""
    c0 = np.array([u["nozzle_x"], u["nozzle_y"], u["nozzle_z"]])
    e1 = np.array([u["e1x"], u["e1y"], u["e1z"]])
    e2 = np.array([u["e2x"], u["e2y"], u["e2z"]])
    d = np.array([u["in_dx"], u["in_dy"], u["in_dz"]])
    a, b, h = np.meshgrid(np.linspace(-1.0, 1.0, na) * bar_half, np.linspace(-1.0, 1.0, nb) * bar_z, np.array([-0.5, 0.0, 0.5]) * BAR_HEIGHT)
    pts = c0[:, None] + e1[:, None] * a.ravel() + e2[:, None] * b.ravel() + d[:, None] * h.ravel()
    return pts


def fit_inlet(u: dict[str, float], cell: float) -> tuple[float, float]:
    """The widest source (``bar_half``, ``bar_z`` scaled together by 0.9 steps from the uniforms' own) whose whole volume is deeper than one
    grain diameter (``cell``) inside the SDF fluid -- d > 2 r along the inlet; the narrowest (0.01) if none is."""
    bar, bz = float(u["bar_half"]), float(u["bar_z"])
    while bar >= 0.01:
        px, py, pz = source_points(u, bar, bz)
        if float(chamber_distance(u, px, py, pz)[0].min()) > cell:
            return bar, bz
        bar *= 0.9
        bz *= 0.9
    return 0.01, 0.0                          # no source is clear of the walls (a tiny window): the narrowest, the walls push any grain that starts in them out


def chamber_depth(n: int, aspect: float | None, shape: str, p: dict[str, float], params: dict | None, geo: dict[str, float]) -> float:
    """The depth the run has: the page's ``depth``; an SDF chamber the page has not given one is built to the depth its solid needs
    (``sdf_default_depth``); either way no deeper than the grid can index."""
    depth = p["depth"]
    if shape in SDF_SHAPES and "depth" not in (params or {}):
        depth = min(max(sdf_default_depth(shape, geo), PARAMS["depth"][1]), PARAMS["depth"][2])
    return min(depth, depth_cap(n, geo["cell"], aspect, shape))


_SDF_SETUPS: dict[tuple, tuple[dict[str, float], list[dict[str, float]]]] = {}


def sdf_setup(out: dict[str, float], shape: str, geo: dict[str, float], inlet: str, p: dict[str, float]) -> list[dict[str, float]]:
    """Fill ``out`` (the uniforms so far) with the SDF chamber's inlet and grid height, and return its slots.  The inlet goes where the preset says
    (all four inlet kinds start at that point, with their own direction and cross-section), its source is fitted inside the fluid, and the grid
    covers the whole chamber.  Cached: the fit evaluates the SDF at a few thousand points."""
    key = (shape, round(geo["scale"], 9), round(geo["stretch"], 9), round(geo["cell"], 9), round(out["dh"], 9), inlet, round(p["spread"], 9),
           round(out["bar_z"], 9))
    if key not in _SDF_SETUPS:
        spec = sdf_preset(shape, geo, out["dh"])
        geo2 = {**geo, "nozzle_y": spec["nozzle_y"], "bar_half": min(geo["bar_half"], spec["bar"])}
        spot = inlet_spec(inlet, geo2, p, None)
        spot.update({"nozzle_x": 0.0, "nozzle_y": spec["nozzle_y"], "nozzle_z": 0.0})
        u = {**out, **spot, **slot_uniforms(spec["slots"])}
        bar, bz = fit_inlet(u, geo["cell"])
        spot.update({"bar_half": bar, "bar_z": bz, "rows": max(out["rows"], math.ceil(spec["top"] / geo["cell"]) + 1)})
        _SDF_SETUPS[key] = (spot, spec["slots"])
    spot, slots = _SDF_SETUPS[key]
    out.update(spot)
    return slots


def uniforms(*, n: int, mode: int = 0, use_image: float = 0.0, mix: float = 0.5, aspect: float | None = None,
             gravity: tuple[float, float, float] = (0.0, -G, 0.0), lid: float = LID_OFF, strata: float = STRATA,
             params: dict | None = None, shape: str = "box", inlet: str = "fountain") -> dict[str, np.ndarray]:
    """The law's scalar columns (shape ()) as float32-representable values: the run (``mode``, ``use_image``), the chamber
    for ``n`` active ids at the screen ``aspect`` (``None``: the reference basin) with its ``shape`` outline, depth and
    ``inlet``, the RUNTIME INPUTS (``gravity`` vector, ``lid``, the live tunables of ``params``) and the species table.
    ``mix`` sets the four species shares unless ``params`` overrides them.  The stiffness is clamped to the CFL bound."""
    p = resolve_params(mix, params)
    if "spread" not in (params or {}):
        p["spread"] = inlet_default_spread(inlet)
    cell = cell_of(p)
    geo = basin(n, aspect, cell, shape)
    out: dict[str, float] = {"mode": mode, "use_image": use_image}
    out.update({k: geo[k] for k in ("half", "nozzle_y", "bar_half", "cols", "rows")})
    sdf = shape in SDF_SHAPES
    wheel = shape in BODY_SHAPES
    if not sdf:
        verts = shape_vertices("box" if wheel else shape, geo)
        out.update(inlet_spec(inlet, geo, p, None if shape == "box" or wheel else verts))
        if wheel:
            out["bar_half"] = WHEEL_NOZZLE_BAR * geo["scale"]
    rmax = rmax_of(p)
    depth = chamber_depth(n, aspect, shape, p, params, geo)
    lays = max(1, int(math.ceil(depth / cell - 1.0e-9)))
    dh = 0.5 * depth
    out.update({"lays": lays, "cell": cell, "dh": dh, "bar_z": max(0.0, dh - 1.1 * rmax), "k_run": min(max(round(p["k_run"]), 1), K_RUN_MAX),
                "spread": p["spread"], "nozzle_speed": p["nozzle_speed"], "emit_rate": EMIT_SPAN / float(n) / p["rate"]})
    slots: list[dict[str, float]] = []
    if sdf:
        verts = [(0.0, 0.0)] * NV                                                # no polyline: the SDF walls
        slots = sdf_setup(out, shape, geo, inlet, p)
    if len(verts) > NV:
        raise ValueError(f"a chamber outline has at most {NV} vertices")
    verts = verts + [verts[-1]] * (NV - len(verts))
    out.update(slot_uniforms(slots))
    out.update({f"px{k}": verts[k][0] for k in range(NV)})
    out.update({f"py{k}": verts[k][1] for k in range(NV)})
    out.update({"grav_x": gravity[0], "grav_y": gravity[1], "grav_z": gravity[2], "lid": lid, "strata": strata,
                "case_omega": 0.0, "case_domega": 0.0, "case_omega_x": 0.0, "case_omega_y": 0.0,
                "case_acc_x": 0.0, "case_acc_y": 0.0, "case_acc_z": 0.0,
                "case_domega_x": 0.0, "case_domega_y": 0.0,
                "pivot_x": 0.0, "pivot_y": 0.5 * (geo["view"][2] + geo["view"][3]), "pivot_z": 0.0,
                "omega": stiffness_of(p), "hertz": p["hertz"], "coh": p["coh"], "spin_drag": p["spin_drag"], "temp": p["temp"],
                "lognormal": 1.0 if p["lognormal"] > 0.5 else 0.0, "bi_ratio": p["bi_ratio"], "bi_frac": p["bi_frac"],
                "fl_rho": p["fl_rho"], "fl_mu": p["fl_mu"]})
    for s in range(len(SPECIES)):
        out.update({f"wt{s}": p[f"wt{s}"], f"r{s}": p[f"r{s}"], f"rho{s}": p[f"rho{s}"], f"mu{s}": p[f"mu{s}"],
                    f"zeta{s}": zeta_of(p[f"e{s}"]), f"roll{s}": p[f"roll{s}"], f"irr{s}": p[f"irr{s}"],
                    f"swell{s}": p[f"swell{s}"], f"swmax{s}": p[f"swmax{s}"]})
    if wheel:
        out.update(wheel_geometry({**geo, "shape": shape}, p, dh))
    return {k: _f32(np.float64(v)) for k, v in out.items()}


def wheel_geometry(geo: dict[str, float], p: dict[str, float], dh: float) -> dict[str, float]:
    """The wheel's uniforms for a basin of half depth ``dh``: the hinge left of the stream (so the stream, falling at x ~ 0, strikes the right half and
    turns the wheel clockwise), reach, hub, paddles, and the reference inertia of its material about the hinge axis (paddles as rods, a hub disc,
    both extruded through the depth ``2 dh`` at ``WHEEL_DENSITY``)."""
    s = geo["scale"]
    if geo.get("shape") == "sdf_toy":
        d = _toy_design.toy_parts(window_fit("sdf_toy", geo)[1], geo.get("cell", CELL), [species[1] for species in SPECIES])
        s = d["wheel"]["reach"] / WHEEL_RADIUS
    reach = WHEEL_RADIUS * s * p["wheel_r"]
    hub = WHEEL_HUB * reach
    count = round(p["wheel_n"])
    ht = WHEEL_PADDLE_HALF
    m_paddle = WHEEL_DENSITY * 2.0 * dh * 2.0 * ht * reach
    i_ref = count * m_paddle * reach * reach / 3.0 + 0.5 * math.pi * WHEEL_DENSITY * 2.0 * dh * hub ** 4
    return {"body_x": d["wheel"]["x"] if geo.get("shape") == "sdf_toy" else -0.5 * reach,
            "body_y": d["wheel"]["y"] if geo.get("shape") == "sdf_toy" else 0.45 * s + 0.2 * reach,
            "body_rh": hub, "body_pl": reach, "body_ht": ht, "body_np": float(count),
            "body_i": i_ref * p["wheel_i"], "body_gam": p["wheel_gam"], "body_alpha": p["wheel_alpha"], "body_tau": 0.0}


# --------------------------------------------------------------- id hashing
# Exact in f32 and f64: every intermediate is a whole number below 2**24.
_PRIME = 4093.0


def _mod(x, m):
    return x - (x / m).floor() * m


def _lin(pid, a):
    """``pid * a mod 4093`` for a pid up to 2**24, without ever forming the product."""
    hi = (pid * (1.0 / 4096.0)).floor()
    lo = pid - hi * 4096.0
    return _mod(_mod(lo * a, _PRIME) + _mod(hi * float((4096 * int(a)) % 4093), _PRIME), _PRIME)


def _mix(pid, a, c):
    """A hashed uniform in [0, 1) of the id (24 bits from two independent 12-bit hashes)."""
    r1 = _mod(_lin(pid, a) + c, _PRIME)
    r1 = _mod(r1 * r1 + 3.0 * r1 + 11.0, _PRIME)
    r2 = _mod(_lin(pid, a + 6.0) + 2.0 * c + 1.0, _PRIME)
    r2 = _mod(r2 * r2 + 5.0 * r2 + 13.0, _PRIME)
    return (r1 + r2 * (1.0 / _PRIME)) * (1.0 / _PRIME)


def _lin_t(pid, a):
    """``pid * a mod 4093`` for a pid up to 2**24 and a RUNTIME multiplier ``a`` < 4093 (4096 = 3 mod 4093)."""
    hi = (pid * (1.0 / 4096.0)).floor()
    lo = pid - hi * 4096.0
    return _mod(_mod(lo * a, _PRIME) + _mod(hi * _mod(a * 3.0, _PRIME), _PRIME), _PRIME)


def _mix_t(pid, a, c):
    """``_mix`` with a runtime multiplier ``a`` and offset ``c`` (exact in f32 and f64 like ``_mix``)."""
    r1 = _mod(_lin_t(pid, a) + c, _PRIME)
    r1 = _mod(r1 * r1 + 3.0 * r1 + 11.0, _PRIME)
    r2 = _mod(_lin_t(pid, a + 6.0) + 2.0 * c + 1.0, _PRIME)
    r2 = _mod(r2 * r2 + 5.0 * r2 + 13.0, _PRIME)
    return (r1 + r2 * (1.0 / _PRIME)) * (1.0 / _PRIME)


def _noise(pid, step, comp):
    """A zero-mean, unit-variance random number that is a PURE FUNCTION of (id, step, component): the sum of two hashed
    uniforms (triangular, variance 1/6, scaled).  No generator state: a replay from any step repeats it bit for bit.  ``step``
    is a whole number below 2**24 (the run's step count), ``comp`` a Python integer."""
    hi = (step * (1.0 / 4093.0)).floor()
    lo = step - hi * 4093.0
    a1 = 1.0 + 2.0 * _mod(hi * 7.0 + comp * 131.0 + 17.0, 1999.0)
    c1 = _mod(lo * 31.0 + comp * 977.0 + 5.0, _PRIME)
    a2 = 1.0 + 2.0 * _mod(hi * 11.0 + comp * 173.0 + 29.0, 1999.0)
    c2 = _mod(lo * 37.0 + comp * 811.0 + 3.0, _PRIME)
    return (_mix_t(pid, a1, c1) + _mix_t(pid, a2, c2) - 1.0) * 2.449489742783178


# ------------------------------------------------------------------ the law
def _ramp(h, offset):
    """One channel of the HSV ramp at hue ``h`` in [0, 1] (full saturation, value)."""
    f = h + offset
    f = f - f.floor()
    return ((f * 6.0 - 3.0).abs() - 1.0).clamp(0.0, 1.0)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


class ContactScales(NamedTuple):
    """Every scaling constant ``_contact`` uses, in the caller's own units; none has a default.  ``vref``: the slip speed over which friction
    saturates.  ``wref``: the relative spin (rad/s) over which rolling resistance saturates.  ``hertz_ref``: the overlap, in mean radii, at
    which the Hertz and linear springs agree.  ``coh_range``: the gap, in mean radii, to which adhesion acts.  ``friction_share``: the share of
    a slip (or of a relative spin) one step may remove.  ``gravity``: the acceleration a cohesion of 1 is one pair weight under."""
    vref: Any
    wref: Any
    hertz_ref: Any
    coh_range: Any
    friction_share: Any
    gravity: Any


#: The fountain's own (board units): the module constants above, which its law has always used.
FOUNTAIN_SCALES = ContactScales(vref=VREF, wref=WREF, hertz_ref=HERTZ_REF, coh_range=COH_RANGE, friction_share=FRICTION_SHARE, gravity=G)


def _axis_index(like, count):
    """The entries 0 .. count - 1 of a leading axis as a (count, 1) column on ``like``'s backend.  COMPUTED (arange), never an array
    literal: on 2026-12-30 the native lane lost the data of literals longer than ~17 elements (a 108-row literal read as zeros, so the
    slot axis found no neighbour), and a view of a literal read as zeros; reported to the compiler lane."""
    return AbstractTensor.arange(0.0, float(count), 1.0, cls=type(like)).reshape((count, 1))


def _axis_values(index, values):
    """Python floats as a column along the axis ``index`` (``_axis_index``): each a scalar times the exact one-hot of its entry, so no
    array literal enters the program (see ``_axis_index``)."""
    column = index * 0.0
    for entry, value in enumerate(values):
        if value != 0.0:
            column = column + float(value) * as_float((index - float(entry)).abs() < 0.5)
    return column


def _over_axis(value, mask):
    """A value of one candidate per entry of a leading axis (``mask``'s shape (entries, n)) summed over that axis.  A value that does
    not vary along the axis counts once per entry, as a loop over the entries would add it."""
    if len(value.shape) < len(mask.shape):
        value = value + mask * 0.0
    return value.sum(dim=0)


def point_contact(reach, valid, n, velocity, spin, arm, mass, turn_inverse, omega, mu, zeta, roll, radius, hertz, coh, *, dt, scales,
                  other=None, other_spin=None, tally=None, tally_velocity=None):
    """Force (3) and torque about the centre (3) on a RIGID BODY from one contact at the point ``arm`` from its centre of mass: ``_contact``,
    the same law, at a lever arm.  ``reach`` is the point's overlap, ``n`` the unit normal pointing at the body, ``velocity`` and ``spin`` the
    body's (relative to the other side), ``turn_inverse`` its inverse inertia in the world frame.

    The point's own velocity is the centre's plus ``spin x arm``, so the law takes no separate spin slip and no radius arm.  The law's spring is
    ``omega^2 m_eff`` with ``m_eff`` the mass the contact moves (a pair's reduced mass; a sphere on a wall, its own).  A point on a rigid body
    moves less: the body also turns about its centre, so along ``n`` the point has ``1 / (1/m + (arm x n) . turn_inverse (arm x n))``
    (Studio's ``normal_mass``).  With the whole mass instead, the four corners of a cube lying on a face are four full springs and four full
    dashpots (2 zeta omega dt x 4 = 2.33 > 2 at the fountain's defaults): measured, a cube falling onto its face left the floor with 8x its
    kinetic energy.  With the point's own effective mass those corners are m / 4 each and together carry exactly one wall.
    The force acts AT the point: the torque is ``arm x force``, the NORMAL force's part included (a sphere has none; it is what turns a hull
    that lands on a corner), plus the law's rolling couple.  The caller sums these and its integrator integrates; nothing here moves state.

    AGAINST ANOTHER MOVING BODY (a grain pair): ``velocity`` is this body's centre velocity less the OTHER body's velocity at the same point,
    ``other`` = ``(1/m_j, arm_j, I_j^-1)``, the other body's inverse mass, the point's arm from its centre and its world inverse inertia: its
    inverse effective mass at the point adds to this one's along every direction (the pair's reduced mass at the contact, as the sphere pair's
    ``m_eff``), and ``other_spin`` the other body's spin, subtracted for the rolling resistance.  Left out, the other side is a wall: infinite
    mass, at rest.

    FRICTION AND ROLLING get the masses of their own directions, not the normal's: along the slip ``t`` the point has
    ``1 / (1/m + (arm x t) . I^-1 (arm x t))`` (the same formula as along ``n``), and the relative spin about its tangential axis ``a`` meets
    the moment ``1 / (a . I^-1 a)`` (both bodies' added in a pair).  A body whose spin and slip are zero gets ``t`` = ``a`` = 0: its full
    mass and an unbounded moment, both multiplied by a zero slip."""
    zero = reach * 0.0

    def _matvec(matrix, vector):
        return (_dot(matrix[0], vector), _dot(matrix[1], vector), _dot(matrix[2], vector))

    def inverse_along(direction):
        """The inverse effective mass of the contact point along ``direction``: this body's, plus the other's in a pair."""
        lean = _cross(arm, direction)
        total = 1.0 / mass + _dot(lean, _matvec(turn_inverse, lean))
        if other is not None:
            lean_j = _cross(other[1], direction)
            total = total + other[0] + _dot(lean_j, _matvec(other[2], lean_j))
        return total

    swing = _cross(spin, arm)
    point_velocity = (velocity[0] + swing[0], velocity[1] + swing[1], velocity[2] + swing[2])
    point_mass = 1.0 / inverse_along(n)
    along = _dot(point_velocity, n)
    slip = tuple(point_velocity[k] - along * n[k] for k in range(3))
    slip_size = (_dot(slip, slip) + 1.0e-20).sqrt()
    tangent_mass = 1.0 / inverse_along(tuple(slip[k] / slip_size for k in range(3)))
    wrel = spin if other_spin is None else (spin[0] - other_spin[0], spin[1] - other_spin[1], spin[2] - other_spin[2])
    about = _dot(wrel, n)
    roll_axis = tuple(wrel[k] - about * n[k] for k in range(3))
    roll_size = (_dot(roll_axis, roll_axis) + 1.0e-20).sqrt()
    axis = tuple(roll_axis[k] / roll_size for k in range(3))
    turning = _dot(axis, _matvec(turn_inverse, axis))
    if other is not None:
        turning = turning + _dot(axis, _matvec(other[2], axis))
    force, couple = _contact(reach, valid, n, point_velocity,
                             (zero, zero, zero), wrel, omega * omega * point_mass, point_mass, mu, zeta, roll, zero,
                             radius, radius, hertz, coh, dt=dt, scales=scales, tangent_mass=tangent_mass,
                             roll_inertia=1.0 / (turning + 1.0e-30), tally=tally,
                             tally_velocity=point_velocity if tally_velocity is None else tally_velocity, tally_arm=arm)
    lever = _cross(arm, force)
    return force, (lever[0] + couple[0], lever[1] + couple[1], lever[2] + couple[2])


def _contact(dl, valid, n, vr, spin_slip, wrel, kn, m_eff, mu, zeta, roll, radius, reff, rbar, hertz, coh, split=False, *, dt=DT,
             scales=FOUNTAIN_SCALES, tangent_mass=None, roll_inertia=None, tally=None, tally_velocity=None, tally_arm=None):
    """Force (3-vector) and torque (3-vector) on the particle from one contact.  ``dl`` is the signed overlap (> 0
    touching), ``valid`` the weight of the contact (0 or 1 for a pair; a wall's share), ``n`` the unit normal pointing at
    THIS particle, ``vr`` its velocity relative to the other body, ``spin_slip`` = (r_i w_i + r_j w_j) x n, ``wrel`` =
    w_i - w_j, ``reff`` the effective radius of the rolling contact, ``rbar`` the mean radius.

    Normal: spring blended from linear to Hertz by ``hertz`` (the Hertz force equals the linear one at HERTZ_REF mean
    radii of overlap; past 4x that the blend stays linear), dashpot of damping ratio ``zeta``, minus an adhesion of
    ``coh`` weights of the pair within COH_RANGE.  Tangential: Coulomb friction limited to a share of the slip per step.
    Rolling: a constant torque against the relative spin, limited the same way.  ``scales``: the law's scaling constants (the fountain's
    unless a caller in other units gives its own: Studio does, every one of them).

    The two limits need the mass the slip moves and the moment the relative spin turns.  Left out they are a SPHERE PAIR's: ``m_eff / 3.5``
    (a sphere's contact point slides 3.5x as fast per unit tangential impulse as its centre) and ``0.4 m_eff rbar^2``.  ``point_contact``
    gives a rigid body's own: ``tangent_mass`` the point's effective mass along the slip, ``roll_inertia`` the moment about the spin axis.
    ``tally`` (the pose variant's settle spring): a list of fourteen sums this contact adds to: ``mu`` times its normal force N, N along
    ``n`` (three components), the size of the friction it applies, N times the CONTACT POINT's velocity relative to the other side
    (``tally_velocity``, default ``vr`` less ``spin_slip``; three components), N, N times the contact point's arm from the centre (``tally_arm``,
    default ``-radius n``, a sphere's; three components), N times the contact's effective mass ``m_eff``, and N times ``zeta m_eff``.
    The last two are the CONTACT's, the same number in both lanes of a pair, so a pair's two settle springs are equal and opposite
    whatever the grains' masses (codex, review 14dc6d8e: each grain's own mass made them unequal).  Seven more for the held turn: the
    rolling resistance's limit ``roll N reff``, the rolling couple it applies, N times the relative spin across ``n`` (three components),
    N times the rolling moment, and N times ``zeta`` times it (the rolling moment is the contact's, the same in both lanes)."""
    vn = _dot(vr, n)
    cn = 2.0 * zeta * (kn * m_eff).sqrt()
    over = dl.clamp(0.0, 1.0e9)
    xr = (over * (1.0 / (scales.hertz_ref * rbar + 1.0e-12))).clamp(0.0, 4.0)
    elastic = kn * over * ((1.0 - hertz) + hertz * xr.sqrt())
    rep = (elastic - cn * vn).clamp(0.0, 1.0e9) * as_float(dl > 0.0)
    near = as_float(dl > -scales.coh_range * rbar)
    fn = (rep - coh * (m_eff * scales.gravity) * near) * valid
    rep = rep * valid
    # slip of the contact point (tangential): relative velocity less its normal part, less the spin's
    vt = (vr[0] - vn * n[0] - spin_slip[0], vr[1] - vn * n[1] - spin_slip[1], vr[2] - vn * n[2] - spin_slip[2])
    vtn = (_dot(vt, vt) + 1.0e-20).sqrt()
    # tanh of the slip speed over VREF, argument clamped (a tanh built from exp(2x) is inf/inf = NaN past ~44 in f32)
    tanh = (vtn * (1.0 / scales.vref)).clamp(0.0, 20.0).tanh()
    coulomb = mu * rep * tanh
    if tangent_mass is None:                                            # the most that removes FRICTION_SHARE of the slip in one step
        stick = (scales.friction_share / (3.5 * dt)) * m_eff * vtn
    else:
        stick = (scales.friction_share / dt) * tangent_mass * vtn
    ft_mag = coulomb - (coulomb - stick).clamp(0.0, 1.0e30)
    ft = (-(ft_mag / vtn) * vt[0], -(ft_mag / vtn) * vt[1], -(ft_mag / vtn) * vt[2])
    if tally is not None:
        # the CONTACT POINT's velocity relative to the other side (its centre's less the spin's slip): what static friction holds, so
        # the settle spring follows the point's slip, not the centre's motion.  Measured compiled (eigen, 2026-12-30) with the centre's:
        # a sphere resting on a cube spun on at -0.2 rad/s for 96 steps, its centre held still while its contact point slid at 1.8
        # mm/s; the spring, pushing at the contact point against the friction that opposed the slide, cancelled the friction's torque.
        moving = tuple(vr[k] - spin_slip[k] for k in range(3)) if tally_velocity is None else tally_velocity
        lever = tuple(-radius * n[k] for k in range(3)) if tally_arm is None else tally_arm
        tally[0] = tally[0] + mu * rep
        for k in range(3):
            tally[1 + k] = tally[1 + k] + rep * n[k]
            tally[5 + k] = tally[5 + k] + rep * moving[k]
            tally[9 + k] = tally[9 + k] + rep * lever[k]
        tally[4] = tally[4] + ft_mag
        tally[8] = tally[8] + rep
        tally[12] = tally[12] + rep * m_eff
        tally[13] = tally[13] + rep * zeta * m_eff
    tq_f = _cross(n, ft)
    # rolling resistance
    wn = _dot(wrel, n)
    wt = (wrel[0] - wn * n[0], wrel[1] - wn * n[1], wrel[2] - wn * n[2])
    wtn = (_dot(wt, wt) + 1.0e-20).sqrt()
    tanh_r = (wtn * (1.0 / scales.wref)).clamp(0.0, 20.0).tanh()
    r_max = roll * rep * reff * tanh_r
    moment = (0.4 * m_eff * rbar * rbar) if roll_inertia is None else roll_inertia
    r_stick = (scales.friction_share / dt) * moment * wtn
    r_mag = r_max - (r_max - r_stick).clamp(0.0, 1.0e30)
    if tally is not None:                                               # the held turn's sums
        tally[14] = tally[14] + roll * rep * reff
        tally[15] = tally[15] + r_mag
        for k in range(3):
            tally[16 + k] = tally[16 + k] + rep * wt[k]
        tally[19] = tally[19] + rep * moment
        tally[20] = tally[20] + rep * zeta * moment
    force = (fn * n[0] + ft[0], fn * n[1] + ft[1], fn * n[2] + ft[2])
    torque = (-radius * tq_f[0] - (r_mag / wtn) * wt[0], -radius * tq_f[1] - (r_mag / wtn) * wt[1],
              -radius * tq_f[2] - (r_mag / wtn) * wt[2])
    if split:                                      # (the hinged body) also the rolling couple alone, which a body takes back
        return force, torque, (-(r_mag / wtn) * wt[0], -(r_mag / wtn) * wt[1], -(r_mag / wtn) * wt[2])
    return force, torque


def _cap(v, hi):
    """``min(v, hi)`` for a RUNTIME bound ``hi`` (a scalar uniform): clamp bounds are compile-time numbers."""
    return v - (v - hi).clamp(0.0, 1.0e9)


def _cap_i(v, hi):
    """``min(v, hi)`` for a whole-number cell index ``v`` and a RUNTIME bound ``hi``, spelled with ``v`` used ONCE (``_cap`` uses it
    twice, so a cap of a cap doubles the expression tree): the grid's index arithmetic stays under the arena's rematerialisation
    cone limit, so the first search's bounds are recomputed where used and hold no arena slot across the sort's last dispatch.  Exact
    for whole numbers."""
    return hi - (hi - v).clamp(0.0, 1.0e9)


def _nozzle(pid, centre, e1, e2, d, bar_half, bar_z):
    """Where id ``pid`` leaves the inlet tube: a low-discrepancy step along the source line (the golden-ratio step
    2531/4093, so ids emitted close together in time are far apart along it), a hashed place across the depth and a hashed
    height along the stream.  ``centre``, ``e1``, ``e2``, ``d`` are 3-tuples of runtime scalars."""
    u1 = _mod(_lin(pid, 2531.0), _PRIME) * (1.0 / _PRIME)
    u2 = _mod(_lin(pid, 3187.0), _PRIME) * (1.0 / _PRIME)
    u3 = _mod(_lin(pid, 1613.0), _PRIME) * (1.0 / _PRIME)
    a = (u1 - 0.5) * (2.0 * bar_half)
    b = (u3 - 0.5) * (2.0 * bar_z)
    c = (u2 - 0.5) * BAR_HEIGHT
    return tuple(centre[k] + a * e1[k] + b * e2[k] + c * d[k] for k in range(3))


# ----------------------------------------------------- analytic SDF chambers (3-D solids)
def _sgn(v):
    """+1 where ``v >= 0`` else -1 (never 0: a gradient on an axis of symmetry picks a side)."""
    return as_float(v >= 0.0) * 2.0 - 1.0


def _max(a, b):
    return b + (a - b).clamp(0.0, 1.0e30)


def _min(a, b):
    return a - (a - b).clamp(0.0, 1.0e30)


def _sdf_box(lx, ly, lz, hx, hy, hz, rc):
    """Rounded box: half extents ``hx, hy, hz``, corner radius ``rc``.  Returns (f, gx, gy, gz): f < 0 inside, the gradient of f."""
    sx, sy, sz = _sgn(lx), _sgn(ly), _sgn(lz)
    qx, qy, qz = lx.abs() - (hx - rc), ly.abs() - (hy - rc), lz.abs() - (hz - rc)
    ox, oy, oz = qx.clamp(0.0, 1.0e9), qy.clamp(0.0, 1.0e9), qz.clamp(0.0, 1.0e9)
    ol = (ox * ox + oy * oy + oz * oz + 1.0e-24).sqrt()
    qm = _max(_max(qx, qy), qz)
    f = ol + _min(qm, 0.0) - rc
    out = as_float((ox + oy + oz) > 0.0)
    xdom = as_float(qx >= qy) * as_float(qx >= qz)                 # inside: the nearest face is the axis with the largest q
    ydom = (1.0 - xdom) * as_float(qy >= qz)
    zdom = 1.0 - xdom - ydom
    return (f, (out * (ox / ol) + (1.0 - out) * xdom) * sx, (out * (oy / ol) + (1.0 - out) * ydom) * sy,
            (out * (oz / ol) + (1.0 - out) * zdom) * sz)


def _sdf_box2(lx, ly, hw, hh, rc):
    """Rounded rectangle in the plane (the waterwheel's paddle): half extents ``hw, hh``, corner radius ``rc``.  Returns (f, gx, gy): f < 0 inside."""
    sx, sy = _sgn(lx), _sgn(ly)
    qx, qy = lx.abs() - (hw - rc), ly.abs() - (hh - rc)
    ox, oy = qx.clamp(0.0, 1.0e9), qy.clamp(0.0, 1.0e9)
    ol = (ox * ox + oy * oy + 1.0e-12).sqrt()
    qm = _max(qx, qy)
    f = ol + _min(qm, 0.0) - rc
    out = as_float((ox + oy) > 0.0)
    xdom = as_float(qx > qy)
    return f, (out * (ox / ol) + (1.0 - out) * xdom) * sx, (out * (oy / ol) + (1.0 - out) * (1.0 - xdom)) * sy


def _sdf_sphere(lx, ly, lz, rad):
    r = (lx * lx + ly * ly + lz * lz + 1.0e-12).sqrt()
    return r - rad, lx / r, ly / r, lz / r


def _clamp_to(v, half):
    """``v`` clamped to ``[-half, half]`` for a RUNTIME ``half``."""
    m1 = v - (v - half).clamp(0.0, 1.0e30)
    return m1 + (-half - m1).clamp(0.0, 1.0e30)


def _sdf_capsule(lx, ly, lz, half_len, rad, half_z):
    """The rectangle ``[-half_len, half_len] x {0} x [-half_z, half_z]`` (a segment along the local x axis when ``half_z`` = 0) thickened by
    ``rad``: a capsule, or a RAMP that spans the depth (``half_z`` past the glass).  Exact."""
    ex = lx - _clamp_to(lx, half_len)
    ez = lz - _clamp_to(lz, half_z)
    er = (ex * ex + ly * ly + ez * ez + 1.0e-12).sqrt()
    return er - rad, ex / er, ly / er, ez / er


def _sdf_torus(lx, ly, lz, big_r, small_r):
    """A torus whose axis is the local z axis (a ring standing in the x-y plane, as the 2-D annulus): major radius ``big_r``, tube radius ``small_r``."""
    rho = (lx * lx + ly * ly + 1.0e-12).sqrt()
    qx = rho - big_r
    d = (qx * qx + lz * lz + 1.0e-12).sqrt()
    return d - small_r, (qx / d) * (lx / rho), (qx / d) * (ly / rho), lz / d


#: the outward unit normals of a regular tetrahedron with its apex up (+y): the face under it, then three slanted faces
_TET_NORMALS = ((0.0, -1.0, 0.0), (0.0, 1.0 / 3.0, -_TET_C), (_TET_S * _TET_C, 1.0 / 3.0, 0.5 * _TET_C), (-_TET_S * _TET_C, 1.0 / 3.0, 0.5 * _TET_C))


def _sdf_tetra(lx, ly, lz, rad):
    """A REGULAR tetrahedron of circumradius ``rad`` about its centre, apex up: ``f = max over the four faces of the plane distance``
    (each face is at the inradius ``rad / 3``).  Exact inside, and outside wherever the nearest point is a face's interior; past an edge
    or a vertex it is the largest face distance (a lower bound), as the 2-D n-gon is."""
    best, bgx, bgy, bgz = None, None, None, None
    for nx, ny, nz in _TET_NORMALS:
        f = nx * lx + ny * ly + nz * lz - rad * (1.0 / 3.0)
        if best is None:
            best, bgx, bgy, bgz = f, f * 0.0 + nx, f * 0.0 + ny, f * 0.0 + nz
        else:
            take = as_float(f > best)
            best = best + take * (f - best)
            bgx = bgx + take * (nx - bgx)
            bgy = bgy + take * (ny - bgy)
            bgz = bgz + take * (nz - bgz)
    return best, bgx, bgy, bgz


def _sdf_hourglass(lx, ly, lz, top_w, throat_w, half_h, slope, planar):
    """A profile REVOLVED about the vertical (local y) axis: radius <= min(top_w, throat_w + slope |y|), |y| <= half_h, each side
    Lipschitz-normalised (slope 0: the full taper from the throat to ``top_w`` at the caps).  ``planar`` = 1 extrudes the profile through z
    instead (the radius is |x|: the 2-D hourglass vessel through the depth)."""
    hh = half_h.clamp(1.0e-6, 1.0e9)
    sy = _sgn(ly)
    ay = ly.abs()
    rho = (lx * lx + (1.0 - planar) * lz * lz + 1.0e-12).sqrt()
    ux, uz = lx / rho, (1.0 - planar) * lz / rho
    kdef = (top_w - throat_w) * (1.0 / hh)
    has = as_float(slope > 1.0e-9)
    kk = kdef + has * (slope - kdef)
    inv = 1.0 / (1.0 + kk * kk).sqrt()
    fa = (rho - throat_w - kk * ay) * inv                                    # the tapering wall
    gax, gay, gaz = ux * inv, -kk * sy * inv, uz * inv
    fb = rho - top_w                                                          # the vertical wall
    fc = ay - hh                                                              # the cap
    pb = as_float(fa >= fb)
    f1 = _max(fa, fb)
    g1x, g1y, g1z = pb * gax + (1.0 - pb) * ux, pb * gay, pb * gaz + (1.0 - pb) * uz
    pc = as_float(f1 >= fc)
    return _max(f1, fc), pc * g1x, pc * g1y + (1.0 - pc) * sy, pc * g1z


def _sdf_pegs(lx, ly, pitch_x, pitch_y, peg_r, cols, rows, stagger):
    """A PEG FIELD of cylinders along z (through the whole depth) by domain repetition with clamped indices: the nearest peg in each of the
    three rows around the point's own.  Returns (f, gx, gy) of the nearest peg (the gradient has no z part)."""
    px = pitch_x.clamp(1.0e-6, 1.0e9)
    py = pitch_y.clamp(1.0e-6, 1.0e9)
    rm = (rows - 1.0).clamp(0.0, 1.0e9)
    cm = (cols - 1.0).clamp(0.0, 1.0e9)
    j0 = (ly * (1.0 / py) + 0.5 * rm + 0.5).floor()
    best, bgx, bgy = None, None, None
    for dj in (-1.0, 0.0, 1.0):
        j = _min((j0 + dj).clamp(0.0, 1.0e9), rm)
        odd = j - 2.0 * (j * 0.5).floor()
        shift = stagger * 0.5 * px * odd
        i = _min(((lx - shift) * (1.0 / px) + 0.5 * cm + 0.5).floor().clamp(0.0, 1.0e9), cm)
        ex = lx - ((i - 0.5 * cm) * px + shift)
        ey = ly - (j - 0.5 * rm) * py
        er = (ex * ex + ey * ey + 1.0e-12).sqrt()
        f = er - peg_r
        if best is None:
            best, bgx, bgy = f, ex / er, ey / er
        else:
            take = as_float(f < best)
            best = best + take * (f - best)
            bgx = bgx + take * (ex / er - bgx)
            bgy = bgy + take * (ey / er - bgy)
    return best, bgx, bgy


def sdf_field(x, y, z, q):
    """The composed chamber SDF at ``(x, y, z)`` from the slot uniforms (``q(k, field)`` gives slot ``k``'s scalar).
    d = max over FLUID slots of their inside distance, then min with the signed distance to each SOLID: ``d > 0`` is inside the fluid, the
    distance to the nearest wall.  Returns ``(d, nx, ny, nz)``: ``n`` is the ANALYTIC gradient of the active primitive (unit, pointing into the
    fluid), chosen by masks, no finite differences.  Each slot evaluates only its own kind's SDF (``SDF_LAYOUT``)."""
    zero = x * 0.0
    d_f, f_n = zero - SDF_FAR, [zero, zero, zero]
    d_s, s_n = zero + SDF_FAR, [zero, zero, zero]
    for k in range(SDF_SLOTS):
        kind, role, cx, cy, cz, rot = (q(k, f) for f in ("kind", "role", "cx", "cy", "cz", "rot"))
        p0, p1, p2, p3, p4, p5 = (q(k, f) for f in ("p0", "p1", "p2", "p3", "p4", "p5"))
        c, s = rot.cos(), rot.sin()
        dx, dy = x - cx, y - cy
        lx, ly, lz = c * dx + s * dy, c * dy - s * dx, z - cz

        fns = {"box": lambda: _sdf_box(lx, ly, lz, p0, p1, p2, p3), "sphere": lambda: _sdf_sphere(lx, ly, lz, p0),
               "capsule": lambda: _sdf_capsule(lx, ly, lz, p0, p1, p2), "torus": lambda: _sdf_torus(lx, ly, lz, p0, p1),
               "tetra": lambda: _sdf_tetra(lx, ly, lz, p0), "hourglass": lambda: _sdf_hourglass(lx, ly, lz, p0, p1, p2, p3, p4),
               "pegs": lambda: _sdf_pegs(lx, ly, p0, p1, p2, p3, p4, p5)}
        f, gx, gy, *rest = fns[SDF_LAYOUT[k]]()                   # TYPED slot: only its own kind's SDF is evaluated
        gz = rest[0] if rest else zero
        gwx, gwy = c * gx - s * gy, s * gx + c * gy
        used = as_float(kind > 0.5)
        fluid = used * as_float(role < 0.5)
        solid = used * (1.0 - fluid)
        cf = fluid * (-f) + (1.0 - fluid) * (-SDF_FAR)
        take = as_float(cf > d_f)
        d_f = AbstractTensor.where(take > 0.5, cf, d_f)                 # a SELECT, not d_f + take (cf - d_f): with the SDF_FAR sentinel that is (-1e9) + (1e9 + cf), which f32 rounds to 0
        for i, g in enumerate((-gwx, -gwy, -gz)):
            f_n[i] = f_n[i] + take * (g - f_n[i])
        cs = solid * f + (1.0 - solid) * SDF_FAR
        take = as_float(cs < d_s)
        d_s = AbstractTensor.where(take > 0.5, cs, d_s)
        for i, g in enumerate((gwx, gwy, gz)):
            s_n[i] = s_n[i] + take * (g - s_n[i])
    pick = as_float(d_s < d_f)
    return (AbstractTensor.where(pick > 0.5, d_s, d_f),) + tuple(f_n[i] + pick * (s_n[i] - f_n[i]) for i in range(3))


def make_law(n: int, active: int | None = None, sdf: bool = True, body: bool = False, *, environment=None, dt=DT, spring_slots=0, pair_contacts=True,
             pose: bool = False, hulls=None):
    """The fountain law over ``n`` ids; ``active`` of them (default all) are ever emitted, the rest stay parked.
    The chamber, inlet, species table and every tunable are runtime uniforms: see ``uniforms``.  ``sdf`` = False compiles the SDF walls out
    (the law as it was before them; the reference the tests hold ``sdf_on = 0`` bit-identical to).  ``pose`` = True is the POSE VARIANT (see
    ``POSE_STATE``): each grain carries an orientation and turns under its own inertia tensor.  ``hulls`` (pose variant only): ONE HULL PER
    SPECIES, see ``hull_table``; a species with a hull meets the flat walls with its hull's vertices, each through ``_contact`` at its own
    lever arm."""
    # An authored environment replaces, rather than overlays, the toy chamber.
    # It contributes named scalar inputs, contacts through the SAME wall law,
    # and containment diagnostics. The default ABI and operation order stay
    # unchanged. Compilers trace this branch once; there is no runtime dispatch.
    if not math.isfinite(dt) or not 0 < dt <= DT:
        raise ValueError("native timestep must be positive and no larger than the default")
    if type(pose) is not bool:
        raise ValueError("pose selects a law variant: True or False")
    _state_names, names, _output_names = law_layout(body, pose)
    if type(spring_slots) is not int or spring_slots < 0:
        raise ValueError("spring_slots must be a nonnegative fixed capacity")
    if pose and spring_slots:
        # A spring-graph grain is many point nodes; its rotation is its graph's.
        raise ValueError("a spring graph carries its rotation in its nodes: pose=True needs spring_slots=0")
    if hulls is not None:
        if not pose:
            raise ValueError("a hull turns with its grain: hulls need pose=True")
        if sdf or body or environment is not None:
            # A hull vertex's overlap is taken from the wall's plane through the grain: exact for the polygon outline, the plexiglass and the
            # lid.  A curved SDF, a scene triangle's finite extent and the hinged body's paddles are not planes; their hull contact is not built.
            raise ValueError("hull contact is built for the flat walls only: hulls need sdf=False, body=False and no environment")
        hulls = hull_table(hulls)
        hull_pairs = hull_pair_table(hulls) if pair_contacts else None
    else:
        hull_pairs = None
    if type(pair_contacts) is not bool or (not pair_contacts and not spring_slots):
        raise ValueError("pair contacts may be disabled only for a spring graph")
    if spring_slots:
        names = names + spring_graph_arguments(spring_slots)
    if environment is not None:
        if sdf or body:
            raise ValueError("authored environments require sdf=False and body=False")
        extra = tuple(environment.input_names)
        if len(set(extra)) != len(extra) or set(extra).intersection(names):
            raise ValueError("environment input names must be unique and independent")
        names = names + extra
    active = int(n if active is None else active)
    stages = merge_exchange_stages(n) if pair_contacts else ()
    search_steps = int(math.ceil(math.log2(n + 1))) + 1 if pair_contacts else 0
    scan_shifts = reduction_shifts(n)
    queue = max(1, int(active * QUEUE_STEPS * dt / EMIT_SPAN))        # the armed queue's length, in ids
    nsp = len(SPECIES)
    if pose:
        # Studio's rigid pose arithmetic, used as it is (one writer of a quaternion step and of a rotated tensor).
        from meowdoku.studio_rigid_dynamics import _inverse3, _matvec, _rotation, _world_inverse_inertia, advance_orientation

    slot_axis = bool(pose)                 # the pose law (native): the slot axis; the flat law keeps one slot per WGSL invocation

    def fountain_step(*args):
        """One fixed step of every particle (see the module docstring)."""
        a = dict(zip(names, args))
        x, y, z, vx, vy, vz, wx, wy, wz, age, rs = (a[k] for k in STATE)
        if pose:
            quat = tuple(a[k] for k in QUAT_STATE)
            anchor = tuple(a[k] for k in ANCHOR_STATE)
            twist_state = tuple(a[k] for k in TWIST_STATE)
            tally = [x * 0.0 for _ in range(21)]      # the settle spring's and the held turn's sums (see ``_contact``)
        else:
            tally = None
        pid, ir, ig, ib = (a[k] for k in CONSTANTS)
        half, nozzle_y, bar_half, cols, rows, lays, cell, dh, bar_z = (a[k] for k in ("half", "nozzle_y", "bar_half", "cols", "rows", "lays", "cell", "dh", "bar_z"))
        emit_rate, k_run, spread, nozzle_speed = a["emit_rate"], a["k_run"], a["spread"], a["nozzle_speed"]
        grav = (a["grav_x"], a["grav_y"], a["grav_z"])
        lid, strata, mode, use_image = a["lid"], a["strata"], a["mode"], a["use_image"]
        omega, hertz, coh, spin_drag, fl_rho, fl_mu, temp = (a[k] for k in ("omega", "hertz", "coh", "spin_drag", "fl_rho", "fl_mu", "temp"))
        lognormal, bi_ratio, bi_frac = a["lognormal"], a["bi_ratio"], a["bi_frac"]
        # the ORBEEZ solvent IS the fluid: the uptake is the fraction of a swelling grain's pores the fluid fills (its density over WET_RHO,
        # 1 at most: air 0, water 1) times the rate limit of its viscosity (1 up to WET_MU, then WET_MU / mu: glycerine 1/2)
        solvent = ((fl_rho - DRY_RHO) * (1.0 / (WET_RHO - DRY_RHO))).clamp(0.0, 1.0) * (WET_MU / (fl_mu + 1.0e-12)).clamp(0.0, 1.0)
        centre = (a["nozzle_x"], nozzle_y, a["nozzle_z"])
        d_in = (a["in_dx"], a["in_dy"], a["in_dz"])
        e1 = (a["e1x"], a["e1y"], a["e1z"])
        e2 = (a["e2x"], a["e2y"], a["e2z"])
        cells = cols * rows * lays
        weights = [a[f"wt{s}"] for s in range(nsp)]
        total_w = weights[0] + weights[1] + weights[2] + weights[3] + 1.0e-9
        c0 = weights[0] / total_w
        c1 = (weights[0] + weights[1]) / total_w
        c2 = (weights[0] + weights[1] + weights[2]) / total_w

        def table(name):
            return [a[f"{name}{s}"] for s in range(nsp)]

        def pick(vals, m1, m2, m3):
            return vals[0] + (vals[1] - vals[0]) * m1 + (vals[2] - vals[0]) * m2 + (vals[3] - vals[0]) * m3

        def masks(u):
            sp = as_float(u >= c0) + as_float(u >= c1) + as_float(u >= c2)
            return tuple(as_float((sp - float(k)).abs() < 0.5) for k in (1, 2, 3))

        def species(ident):
            """radius (with its irregularity jitter), mass, friction, damping ratio, rolling coefficient of an id."""
            m1, m2, m3 = masks(_mix(ident, 1237.0, 5.0))
            # the SIZE DISTRIBUTION, a hash of the id: the species' mean radius times a spread factor (uniform: 1 + irr u,
            # u in [-1, 1); lognormal: exp(irr z - irr^2 / 2), z a unit normal clamped at 3 sigma, so the mean stays 1) times the
            # bidisperse mode's factor (a ``bi_frac`` share of the grains are sqrt(bi_ratio) larger, the rest as much smaller;
            # ratio 1 is exactly 1).  Each is an exact 1.0 when off.
            u1 = _mix(ident, 2999.0, 61.0)
            z = ((u1 + _mix(ident, 3511.0, 43.0) - 1.0) * 2.449489742783178).clamp(-3.0, 3.0)
            spread = pick(table("irr"), m1, m2, m3)
            size_f = (1.0 - lognormal) * (1.0 + spread * (u1 * 2.0 - 1.0)) + lognormal * (spread * z - 0.5 * spread * spread).exp()
            big = as_float(_mix(ident, 3733.0, 71.0) < bi_frac)
            sq = bi_ratio.sqrt()
            bi_f = 1.0 + big * (sq - 1.0) + (1.0 - big) * (1.0 / sq - 1.0)
            rr = pick(table("r"), m1, m2, m3) * size_f * bi_f
            rho = pick(table("rho"), m1, m2, m3)
            return (rr, rho, rho * ((4.0 / 3.0) * math.pi) * rr * rr * rr, pick(table("mu"), m1, m2, m3),
                    pick(table("zeta"), m1, m2, m3), pick(table("roll"), m1, m2, m3))

        def current(ident, sp):
            """``species`` of an id with its CURRENT radius (the state ``rs``; the species radius until the id is placed) and the mass that
            follows it (density x 4/3 pi r^3): (radius, density, mass, friction, damping ratio, rolling, species radius).  With no swelling
            ``rs`` is the species radius, and every value is the unswollen law's, bit for bit."""
            r0_, rho_, _m0, mu_, zeta_, roll_ = sp
            rs_ = rs.index_select(0, ident) if ident is not pid else rs
            rc = AbstractTensor.where(rs_ > 0.0, rs_, r0_)
            return rc, rho_, rho_ * ((4.0 / 3.0) * math.pi) * rc * rc * rc, mu_, zeta_, roll_, r0_

        def frame(search):
            """emit time and the state of each id, from the id and its state.  Evaluated again after the sort
            rather than carried across its ~300 dispatches (a value that crosses them holds an arena slot, 4 bytes
            per id each, for all of them).

            An id is in one of three kinds of state.  PARKED is the exact zero state (x = y = z = 0: no real grain rests
            at the origin).  ARMED (``vy`` = ``ARMED``) is an id whose time has come: it waits AT the inlet slot it
            will leave from (its stored x, y, z), takes part in no contact and does not move, and is emitted at the first
            step its slot is clear (no live grain, where it will be NEXT step, within contact distance).  Anything else is
            LIVE.  With ``search`` an armed id looks up its neighbours at its slot, as a live id does at its place."""
            t = AbstractTensor.where(pid < float(active), pid * emit_rate, pid * 0.0 + 1.0e9)
            a_ = as_float(age >= t)
            parked = as_float((x.abs() + y.abs() + z.abs()) < 1.0e-30)
            armed = as_float(vy < ARMED * 0.5)
            live = a_ * (1.0 - parked) * (1.0 - armed)
            pending = a_ * armed
            before = (pid - float(queue)).clamp(0.0, 1.0e9)
            x_b, y_b, z_b, vy_b = x.index_select(0, before), y.index_select(0, before), z.index_select(0, before), vy.index_select(0, before)
            emitted_b = (1.0 - as_float((x_b.abs() + y_b.abs() + z_b.abs()) < 1.0e-30)) * (1.0 - as_float(vy_b < ARMED * 0.5))
            arming = a_ * parked * AbstractTensor.where(pid < float(queue), pid * 0.0 + 1.0, emitted_b)
            # only particles inside the grid take part (parked ones and the dilute spray above the grid's top
            # get the cell past the end: sorted last, in nobody's block).  z counts from the back plexiglass (z = -dh).
            ix = _cap_i(((x + half) / cell).floor().clamp(0.0, 1.0e9), cols - 1.0)
            iy = _cap_i(((y - FLOOR_Y) / cell).floor().clamp(0.0, 1.0e9), rows - 1.0)
            iz = _cap_i(((z + dh) / cell).floor().clamp(0.0, 1.0e9), lays - 1.0)
            inside = as_float(y < rows * cell + FLOOR_Y)
            return t, a_, arming, live, pending, ix, iy, iz, (live + pending * float(search)) * inside, (live + pending) * inside
        t_emit, act, arming, live, pending, cx, cy, cz, searching, gridded = frame(False)
        kc = AbstractTensor.where(gridded > 0.5, (cz * rows + cy) * cols + cx, cy * 0.0 + cells)
        ki = pid
        # ---- sort of (cell, id) pairs by Knuth's merge exchange (any length, no padding): each stage
        # is a gather of the partner and a compare-exchange; the pairs of one stage are disjoint
        top_i = float(n - 1)
        if pair_contacts:
            for (pp, dd, rr) in stages:
                b_self = (pid * (1.0 / pp)).floor() - 2.0 * (pid * (1.0 / (2 * pp))).floor()
                pj = (pid - float(dd)).clamp(0.0, top_i)
                b_other = (pj * (1.0 / pp)).floor() - 2.0 * (pj * (1.0 / (2 * pp))).floor()
                lower = as_float((b_self - float(rr)).abs() < 0.5) * as_float(pid + float(dd) < float(n))
                upper = as_float((b_other - float(rr)).abs() < 0.5) * as_float(pid >= float(dd)) * (1.0 - lower)
                partner = pid + float(dd) * (lower - upper)
                oc = kc.index_select(0, partner)
                oi = ki.index_select(0, partner)
                less = as_float(kc < oc) + as_float((kc - oc).abs() < 0.5) * as_float(ki < oi)
                keep_self = (1.0 - lower - upper) + lower * less + upper * (1.0 - less)
                kc = AbstractTensor.where(keep_self > 0.5, kc, oc)
                ki = AbstractTensor.where(keep_self > 0.5, ki, oi)
        # ---- the 3x3x3 neighbourhood: nine runs of the sorted cells (the three x-adjacent cells of one (y, z) pair are
        # contiguous in the index), each SEARCHED and WALKED at once, so no run's bounds are held across the others
        if pair_contacts:
            t_emit, act, arming, live, pending, cx, cy, cz, searching, gridded = frame(True)
        zero = x * 0.0
        f_ = [zero, zero, zero]
        q_ = [zero, zero, zero]
        blk = [zero, zero, zero]            # [blocked, dropped, contacts] (updated by the walk and the walls); the contacts close an orbeez's surface
        top = float(n - 1)
        own = []                            # what this id is (its species values), derived at the FIRST walk: after the first search
        # reads the sorted cells, so no value is derived in the sort's last dispatch and carried into the next (it would hold a slot)
        if not pair_contacts:
            own.append(current(pid, species(pid)))
        own_pose = []                       # the pose variant's own tensor (shape, body tensor, its inverse): ONE derivation, for the walk and after it
        own_hull = []                       # with hull pairs: this id's hull in the world, derived at the first walk (as ``own``)

        def own_pose_values():
            """This id's inertia shape (its species' I / (m r^2)), its tensor in body coordinates (the shape times its own mass and CURRENT
            radius squared) and that tensor's inverse."""
            if not own_pose:
                radius_, _density, mass_ = own[0][:3]
                s1, s2, s3 = masks(_mix(pid, 1237.0, 5.0))
                mr2 = mass_ * radius_ * radius_
                inertia_shape = tuple(tuple(pick(table(f"inertia_{i}{j}_"), s1, s2, s3) for j in range(3)) for i in range(3))
                own_pose.append((inertia_shape, tuple(tuple(value * mr2 for value in row) for row in inertia_shape),
                                 tuple(tuple(value / mr2 for value in row) for row in _inverse3(inertia_shape))))
            return own_pose[0]

        def species_weights(ident):
            """The one-hot species weights of an id (1 for its species, 0 for the others): exact selectors."""
            m1, m2, m3 = masks(_mix(ident, 1237.0, 5.0))
            return (1.0 - m1 - m2 - m3, m1, m2, m3)

        def select(values, weights):
            """The value of the species ``weights`` selects, as a sum of one-hot products (exact: 0 x a padding value adds 0)."""
            total = weights[0] * values[0]
            for s in range(1, nsp):
                total = total + weights[s] * values[s]
            return total

        def hull_body(weights, q, centre, r):
            """A grain's hull in the world for GRAIN PAIRS (``hull_pair_table``): its vertices ``(point, weight)``, its face planes
            ``(unit normal, offset, 1 or 0 for padding)`` with ``n . p <= offset`` inside, and 1 if its species carries a hull (0 for a sphere): its species'
            entries placed by its orientation ``q``, centre and current radius ``r``."""
            rot = _rotation(q)
            verts, planes, carries = hull_pairs
            points = []
            for k in range(len(verts[0])):
                local = tuple(select([verts[s][k][c] for s in range(nsp)], weights) for c in range(4))
                points.append((tuple(centre[c] + _dot(rot[c], local[:3]) * r for c in range(3)), local[3]))
            faces = []
            for f in range(len(planes[0])):
                local = tuple(select([planes[s][f][c] for s in range(nsp)], weights) for c in range(5))
                normal = tuple(_dot(rot[c], local[:3]) for c in range(3))
                faces.append((normal, _dot(normal, centre) + local[3] * r, local[4]))
            return points, faces, select(list(carries), weights)

        def nearest_face(point, faces):
            """The signed distance of ``point`` from a convex hull's surface (the largest ``n . p - offset``; negative inside) and that
            face's outward normal: the shallowest way out for a point inside."""
            depth, normal = None, None
            for face_normal, offset, _present in faces:
                d = _dot(face_normal, point) - offset
                if depth is None:
                    depth, normal = d, face_normal
                else:
                    take = d > depth
                    depth = AbstractTensor.where(take, d, depth)
                    normal = tuple(AbstractTensor.where(take, face_normal[c], normal[c]) for c in range(3))
            return depth, normal

        def facing(faces, direction):
            """The face (outward normal, offset) of a hull whose normal is closest to ``direction``: the face a contact along it presses.
            Faces are visited in their table order in every lane, so two lanes of a pair pick the same face."""
            best, normal, offset = None, None, None
            for face_normal, face_offset, present in faces:
                score = AbstractTensor.where(present > 0.5, _dot(face_normal, direction), zero - 2.0)
                if best is None:
                    best, normal, offset = score, face_normal, face_offset
                else:
                    take = score > best
                    best = AbstractTensor.where(take, score, best)
                    normal = tuple(AbstractTensor.where(take, face_normal[c], normal[c]) for c in range(3))
                    offset = AbstractTensor.where(take, face_offset, offset)
            return normal, offset

        def extent(values, points):
            """The largest and smallest of a hull's vertex projections.  A padding vertex sits at the grain's centre, inside its hull, so it
            is never either extreme and needs no mask."""
            high = low = values[0]
            for value in values[1:]:
                high = AbstractTensor.where(value > high, value, high)
                low = AbstractTensor.where(value < low, value, low)
            return high, low

        runs = []                           # the SLOT AXIS: each run's (lo, hi, ok), walked together after the nine searches

        def walk(lo, hi, ok):
            """The particle-particle contacts of one run: forces from the neighbours' state.  Per slot (the flat law, whose
            WGSL lane holds one slot per invocation), or, with the SLOT AXIS (the pose law), recorded for ``walk_slots``."""
            if not own:
                own.append(current(pid, species(pid)))
            # candidates beyond the walk's reach (``k_run``) are DROPPED contacts: counted (the law's dropped output), never silent
            blk[1] = blk[1] + (hi - lo - k_run).clamp(0.0, 1.0e9) * ok * searching
            if slot_axis:
                runs.append((lo, hi, ok))
                return
            for slot in range(K_RUN_MAX):
                idx = lo + float(slot)
                slot_contacts(idx, as_float(idx < hi) * ok * searching * as_float(k_run > float(slot) + 0.5))

        def walk_slots():
            """THE SLOT AXIS (owner, 2026-12-30: "use abstract tensor and use tensors and vectorize it"): the nine runs' K_RUN_MAX
            candidates as one leading axis of 9 x K_RUN_MAX slots, shape (slots, n).  This id's own values, shape (n,), broadcast
            against it, so the contact law below is written once and traced once, not once per slot; every sum over the slots is
            one reduction.  Slot s is run s // K_RUN_MAX, candidate s % K_RUN_MAX, the per-slot form's order."""
            slot = _axis_index(x, len(runs) * K_RUN_MAX)
            run = (slot * (1.0 / K_RUN_MAX)).floor()
            candidate = slot - run * float(K_RUN_MAX)
            lo_s = hi_s = ok_s = None
            for r, (lo, hi, ok) in enumerate(runs):
                one = as_float((run - float(r)).abs() < 0.5)
                lo_s, hi_s, ok_s = ((one * lo, one * hi, one * ok) if lo_s is None
                                    else (lo_s + one * lo, hi_s + one * hi, ok_s + one * ok))
            idx = lo_s + candidate
            slot_contacts(idx, as_float(idx < hi_s) * ok_s * searching * as_float(k_run > candidate + 0.5))

        def slot_contacts(idx, valid):
            """The contacts of the candidates at sorted positions ``idx`` (one slot, shape (n,), or the slot axis, (slots, n)), masked by
            ``valid``: forces, torques and counts summed into this id's accumulators."""
            radius, density, mass, mu, zeta, roll, _r0 = own[0]

            def total(value):
                """A per-candidate value summed over the slot axis (the per-slot form adds it as it is)."""
                return _over_axis(value, valid) if slot_axis else value

            slot_tally = None if tally is None else ([0.0] * len(tally) if slot_axis else tally)
            j = ki.index_select(0, idx.clamp(0.0, top))
            valid = valid * as_float((j - pid).abs() > 0.5)
            if spring_slots:
                # Nodes within one grain are joined by its graph, not by
                # the fountain's sphere-sphere grain contact law.
                same_grain = as_float((a["spring_group"] - a["spring_group"].index_select(0, j)).abs() < 0.5)
                valid = valid * (1.0 - same_grain)
            vyj = vy.index_select(0, j)
            armed_j = as_float(vyj < ARMED * 0.5)                           # an armed neighbour is a slot, not a body
            xj = x.index_select(0, j)
            yj = y.index_select(0, j)
            zj = z.index_select(0, j)
            vxj = vx.index_select(0, j)
            vzj = vz.index_select(0, j)
            wj = (wx.index_select(0, j), wy.index_select(0, j), wz.index_select(0, j))
            rj, _dj, mj, muj, zetaj, rollj, _rj0 = current(j, species(j))
            # coincident centres (two ids at one point) have no contact normal; they are pushed apart
            # along a direction fixed by the ids (antisymmetric, so equal and opposite) instead of
            # dividing a zero separation
            same = as_float((x - xj).abs() + (y - yj).abs() + (z - zj).abs() < 1.0e-9)
            side = as_float(pid > j) - as_float(pid < j)
            dx = x - xj + same * side * 1.0e-4
            dyy = y - yj
            dzz = z - zj
            dist = (dx * dx + dyy * dyy + dzz * dzz + 1.0e-12).sqrt()
            # an armed id is emitted only into a CLEAR slot: no live neighbour, at the position it moves to this
            # step, within the contact distance (plus EMIT_MARGIN): the grain is placed overlapping nothing
            nxt_x = x - (xj + vxj * dt)
            nxt_y = y - (yj + vyj * dt)
            nxt_z = z - (zj + vzj * dt)
            blk[0] = blk[0] + total(pending * valid * (1.0 - armed_j) * as_float(
                radius + rj + EMIT_MARGIN - (nxt_x * nxt_x + nxt_y * nxt_y + nxt_z * nxt_z + 1.0e-12).sqrt() > 0.0))
            # ... and not into the slot of a LOWER armed id that is within contact distance of this slot (the lower
            # id goes first; both are stationary, so the slots' own distance decides)
            blk[0] = blk[0] + total(pending * valid * armed_j * as_float(j < pid) * as_float(radius + rj + EMIT_MARGIN - dist > 0.0))
            nrm = (dx / dist, dyy / dist, dzz / dist)
            m_eff = mass * mj / (mass + mj)
            kn = omega * omega * m_eff
            vr = (vx - vxj, vy - vyj, vz - vzj)
            sp_sum = (radius * wx + rj * wj[0], radius * wy + rj * wj[1], radius * wz + rj * wj[2])
            spin_slip = _cross(sp_sum, nrm)
            wrel = (wx - wj[0], wy - wj[1], wz - wj[2])
            sphere_pair = valid * (1.0 - armed_j)
            if hull_pairs is not None:
                # ---- GRAIN PAIRS WITH HULLS (one hull per species; the owner, 2026-12-01 and 2026-12-29).  Every contact is
                # ``point_contact``: the same contact law at a point of each body, the pair's effective mass at that point, forces on
                # THIS id only (the neighbour's lane writes the equal and opposite ones).  Branch-free: every case is evaluated for every
                # slot and weighted by the two species' hull flags (the pose law walks the slot axis: native only, not WGSL).
                #   hull-hull:   each of this hull's vertices against the neighbour's face planes, and each of the neighbour's vertices
                #                against this hull's planes (a vertex inside leaves by the nearest face).  Two edges that cross with no
                #                vertex inside give no contact (no edge-edge test: the owner asked for "very very dumb" collision).
                #   hull-sphere: the sphere's centre against the hull's planes, the sphere's radius as the overlap's offset.
                #   sphere-sphere: the fountain's own contact below, unchanged.
                if not own_hull:
                    _shape, _tensor, inverse_own = own_pose_values()
                    own_hull.append(hull_body(species_weights(pid), quat, (x, y, z), radius)
                                    + (_world_inverse_inertia(quat, inverse_own),))
                points_i, faces_i, carries_i, turn_i = own_hull[0]
                qj = tuple(a[k].index_select(0, j) for k in QUAT_STATE)
                centre_j = (xj, yj, zj)
                points_j, faces_j, carries_j = hull_body(species_weights(j), qj, centre_j, rj)
                mj1, mj2, mj3 = masks(_mix(j, 1237.0, 5.0))
                shape_j = tuple(tuple(pick(table(f"inertia_{r_}{c_}_"), mj1, mj2, mj3) for c_ in range(3)) for r_ in range(3))
                mr2_j = mj * rj * rj
                turn_j = _world_inverse_inertia(qj, tuple(tuple(value / mr2_j for value in row) for row in _inverse3(shape_j)))
                live_pair = valid * (1.0 - armed_j)
                mu_p, zeta_p, roll_p = (mu * muj).sqrt(), (zeta * zetaj).sqrt(), (roll * rollj).sqrt()
                rbar_p = 0.5 * (radius + rj)

                def pair_point(reach, weight, n_vec, point):
                    """One contact at ``point``: force along ``n_vec`` (unit, pointing at this id), overlap ``reach``."""
                    arm_i = tuple(point[c] - (x, y, z)[c] for c in range(3))
                    arm_j = tuple(point[c] - centre_j[c] for c in range(3))
                    swing_j = _cross(wj, arm_j)
                    relative = (vx - vxj - swing_j[0], vy - vyj - swing_j[1], vz - vzj - swing_j[2])
                    bounded = _cap(reach, 6.0 * rbar_p)               # the walls' saturating overlap, so padding never overflows
                    force_p, torque_p = point_contact(bounded, weight, n_vec, relative, (wx, wy, wz), arm_i, mass, turn_i, omega, mu_p,
                                                      zeta_p, roll_p, rbar_p, hertz, coh, dt=dt, scales=FOUNTAIN_SCALES,
                                                      other=(1.0 / mj, arm_j, turn_j), other_spin=wj, tally=slot_tally)
                    # (the settle spring takes the contact point's relative velocity, opposite in the neighbour's lane at the same point)
                    blk[2] = blk[2] + total(as_float(reach > 0.0) * weight)
                    for k in range(3):
                        f_[k] = f_[k] + total(force_p[k])
                        q_[k] = q_[k] + total(torque_p[k])

                # HULL-HULL.  The contact normal is the separating-axis test's over the face normals of BOTH hulls (no edge-edge
                # axes): the axis of least overlap, turned to point at this id.  Every vertex of either hull that lies inside the
                # other (within a skin of HULL_CONTACT_SKIN mean radii) is a contact, its overlap measured ALONG that normal.
                # Measured on the first form (each vertex leaving by its nearest face): a cube set flush on a cube fell straight
                # through it, because its corners lie on the lower cube's side planes and so had zero overlap at every depth.
                # The axes are visited lower id's faces first, so both lanes of a pair choose the same axis on a tie and their
                # forces stay equal and opposite.
                lower_is_self = pid < j
                first = [(tuple(AbstractTensor.where(lower_is_self, own_n[c], other_n[c]) for c in range(3)),
                          AbstractTensor.where(lower_is_self, own_p, other_p))
                         for (own_n, _o1, own_p), (other_n, _o2, other_p) in zip(faces_i, faces_j)]
                second = [(tuple(AbstractTensor.where(lower_is_self, other_n[c], own_n[c]) for c in range(3)),
                           AbstractTensor.where(lower_is_self, other_p, own_p))
                          for (own_n, _o1, own_p), (other_n, _o2, other_p) in zip(faces_i, faces_j)]
                least, axis = None, None
                for candidate, real in first + second:
                    along_i = [_dot(candidate, point) for point, _p in points_i]
                    along_j = [_dot(candidate, point) for point, _p in points_j]
                    high_i, low_i = extent(along_i, points_i)
                    high_j, low_j = extent(along_j, points_j)
                    overlap = AbstractTensor.where(high_i - low_j < high_j - low_i, high_i - low_j, high_j - low_i)
                    overlap = AbstractTensor.where(real > 0.5, overlap, zero + 1.0e30)     # a padding plane is no axis
                    if least is None:
                        least, axis = overlap, candidate
                    else:
                        take = overlap < least
                        least = AbstractTensor.where(take, overlap, least)
                        axis = tuple(AbstractTensor.where(take, candidate[c], axis[c]) for c in range(3))
                toward = _dot(axis, (x - xj, y - yj, z - zj)) < 0.0
                normal = tuple(AbstractTensor.where(toward, zero - axis[c], axis[c]) for c in range(3))
                both = live_pair * carries_i * carries_j * as_float(least > 0.0)
                skin = HULL_CONTACT_SKIN * rbar_p
                # Each contact pushes along the normal of the FACE it presses: the neighbour's face best aligned with the axis for this
                # hull's vertices, this hull's face best aligned against it for the neighbour's vertices.  Measured on the form that pushed
                # every contact along the axis itself: a cube resting on a cube tilted 0.59 degrees, the axis became its own tilted bottom
                # face, and its corners on the lower cube's flat top were pushed sideways at 0.0103 of their load (sin 0.59 deg): it crept
                # at 1 mm/s.
                press_j = facing(faces_j, normal)
                press_i = facing(faces_i, tuple(zero - v for v in normal))
                for point, present in points_i:                    # this hull's vertices inside the neighbour's: out through its face
                    inside, _face = nearest_face(point, faces_j)
                    pair_point(press_j[1] - _dot(press_j[0], point), both * present * as_float(inside <= skin), press_j[0], point)
                for point, present in points_j:                    # the neighbour's vertices inside this hull: this id is pushed off them
                    inside, _face = nearest_face(point, faces_i)
                    pair_point(press_i[1] - _dot(press_i[0], point), both * present * as_float(inside <= skin),
                               tuple(zero - v for v in press_i[0]), point)
                depth, outward = nearest_face(centre_j, faces_i)  # a sphere neighbour against this hull
                pair_point(rj - depth, live_pair * carries_i * (1.0 - carries_j), tuple(zero - v for v in outward),
                           tuple(centre_j[c] - outward[c] * depth for c in range(3)))
                depth, outward = nearest_face((x, y, z), faces_j)  # this sphere against a hull neighbour
                pair_point(radius - depth, live_pair * (1.0 - carries_i) * carries_j, outward,
                           tuple((x, y, z)[c] - outward[c] * depth for c in range(3)))
                sphere_pair = sphere_pair * (1.0 - carries_i) * (1.0 - carries_j)
            force, torque = _contact(radius + rj - dist, sphere_pair, nrm, vr, spin_slip, wrel, kn, m_eff,
                                     (mu * muj).sqrt(), (zeta * zetaj).sqrt(), (roll * rollj).sqrt(), radius,
                                     radius * rj / (radius + rj), 0.5 * (radius + rj), hertz, coh, dt=dt, tally=slot_tally)
            blk[2] = blk[2] + total(as_float(radius + rj - dist > 0.0) * sphere_pair)              # a real contact closes the surface
            for k in range(3):
                f_[k] = f_[k] + total(force[k])
                q_[k] = q_[k] + total(torque[k])
            if slot_axis and tally is not None:
                for k, value in enumerate(slot_tally):
                    if not isinstance(value, float):
                        tally[k] = tally[k] + total(value)

        if pair_contacts:
            for dz in (-1.0, 0.0, 1.0):
                layer = cz + dz
                ok_z = as_float(layer >= 0.0) * as_float(layer <= lays - 1.0)
                layc = _cap_i(layer.clamp(0.0, 1.0e9), lays - 1.0)
                for dy in (-1.0, 0.0, 1.0):
                    row = cy + dy
                    ok = ok_z * as_float(row >= 0.0) * as_float(row <= rows - 1.0)
                    rowc = _cap_i(row.clamp(0.0, 1.0e9), rows - 1.0)
                    base = (layc * rows + rowc) * cols
                    c_lo = base + _cap_i((cx - 1.0).clamp(0.0, 1.0e9), cols - 1.0)
                    c_hi = base + _cap_i((cx + 1.0).clamp(0.0, 1.0e9), cols - 1.0)
                    ends = []
                    for target in (c_lo, c_hi + 1.0):
                        lo = cx * 0.0
                        hi = cx * 0.0 + float(n)
                        for _ in range(search_steps):
                            mid = ((lo + hi) * 0.5).floor()
                            probe = kc.index_select(0, mid.clamp(0.0, top))
                            run_live = as_float(lo < hi)
                            below = as_float(probe < target)
                            lo = AbstractTensor.where(run_live * below > 0.5, mid + 1.0, lo)
                            hi = AbstractTensor.where(run_live * (1.0 - below) > 0.5, mid, hi)
                        ends.append(lo)
                    walk(ends[0], ends[1], ok)
            if slot_axis:
                walk_slots()
        blocked, dropped, _contacts = blk
        radius, density, mass, mu, zeta, roll, radius0 = own[0]
        if pose:
            # this id's own tensor: its species' shape (I / (m r^2)) times its own mass and CURRENT radius squared, in body coordinates
            inertia_shape, body_inertia, inverse_body = own_pose_values()
            # the ONE scalar left: the rotational thermostat's noise amplitude takes the mean principal moment (exact for a body whose
            # tensor is isotropic: a sphere, a cube, a regular tetrahedron; for unequal moments the spin's temperature is not per axis)
            inertia = (body_inertia[0][0] + body_inertia[1][1] + body_inertia[2][2]) * (1.0 / 3.0)
        else:
            inertia = SPHERE_INERTIA * mass * radius * radius
        w_self = (wx, wy, wz)

        # ---- walls: the same contact against a body of infinite mass.  The basin outline is a polyline (each segment a wall
        # through the depth: the contact is with the nearest point of the segment, in the x-y plane); a segment's two
        # ends carry half a wall each where it meets the next segment (or is a free end), so a vertex is one wall
        kw = omega * omega * mass
        hull_arm = None                     # THE CORNER AXIS: every hull vertex of every species, shape (corners, n): its WORLD lever arm
        hull_carried = None                 # ... and the weight of its species (1 for this id's species, 0 for the others)
        sphere_share = None                 # with hulls: 1 for an id whose species stays a sphere, 0 for one that carries a hull
        if hulls is not None:
            rotation = _rotation(quat)
            turn_inverse = _world_inverse_inertia(quat, inverse_body)          # inverse(I_world): what a force at a lever arm turns the body by
            h1, h2, h3 = masks(_mix(pid, 1237.0, 5.0))
            of_species = (1.0 - h1 - h2 - h3, h1, h2, h3)
            corners = [(s, vertex) for s, hull in enumerate(hulls) if hull is not None for vertex in hull]
            carried_any = zero
            for s, hull in enumerate(hulls):
                if hull is not None:
                    carried_any = carried_any + of_species[s]
            sphere_share = 1.0 - carried_any
            corner = _axis_index(x, len(corners))
            local = [_axis_values(corner, [float(vertex[c]) for _s, vertex in corners]) for c in range(3)]
            # body coordinates in grain radii -> the world arm at this id's orientation and CURRENT radius, every corner at once
            hull_arm = tuple((rotation[k][0] * local[0] + rotation[k][1] * local[1] + rotation[k][2] * local[2]) * radius for k in range(3))
            for s in sorted({s for s, _v in corners}):
                one = _axis_values(corner, [1.0 if owner == s else 0.0 for owner, _v in corners])
                hull_carried = one * of_species[s] if hull_carried is None else hull_carried + one * of_species[s]

        def wall(dl, valid, n_vec, vel=None, spin=None, split=False):
            """The contact against a wall at rest -- or, with ``vel`` (the wall's surface velocity at the grain, subtracted) and ``spin`` (the grain's spin
            relative to the wall), against a moving one; ``split`` also returns the rolling couple."""
            vr = (vx, vy, vz) if vel is None else (vx - vel[0], vy - vel[1], vz - vel[2])
            sp = w_self if spin is None else spin
            if sphere_share is not None:
                # ---- a species with a HULL meets this wall with its hull's vertices (below), not with its sphere.
                # The wall is the plane through the grain that ``dl`` and ``n_vec`` describe: the centre is ``radius - dl`` from it, so
                # the vertex at lever arm ``arm`` overlaps it by ``dl - radius - n . arm``.  Its contact is ``point_contact``: the SAME
                # law at a lever arm, the one writer Studio's rigid subject uses too, evaluated ONCE over the corner axis; forces sum over
                # it; the integrator integrates.
                reach = dl - radius - _dot(n_vec, hull_arm)
                weight = valid * hull_carried
                corner_tally = None if tally is None else [0.0] * len(tally)
                force_v, torque_v = point_contact(reach, weight, n_vec, vr, sp, hull_arm, mass, turn_inverse, omega, mu, zeta, roll,
                                                  radius, hertz, coh, dt=dt, scales=FOUNTAIN_SCALES, tally=corner_tally)
                blk[2] = blk[2] + as_float(reach.clamp(0.0, 1.0e9) * weight > 0.0).sum(dim=0)
                for k in range(3):
                    f_[k] = f_[k] + _over_axis(force_v[k], weight)
                    q_[k] = q_[k] + _over_axis(torque_v[k], weight)
                if tally is not None:
                    for k, value in enumerate(corner_tally):
                        if not isinstance(value, float):
                            tally[k] = tally[k] + _over_axis(value, weight)
                valid = valid * sphere_share
            res = _contact(dl, valid, n_vec, vr, _cross((radius * sp[0], radius * sp[1], radius * sp[2]), n_vec),
                           sp, kw, mass, mu, zeta, roll, radius, radius, radius, hertz, coh, split, dt=dt, tally=tally)
            force, torque = res[0], res[1]
            blk[2] = blk[2] + as_float(dl.clamp(0.0, 1.0e9) * valid > 0.0)               # a wall touching the grain closes its surface too
            for k in range(3):
                f_[k] = f_[k] + force[k]
                q_[k] = q_[k] + torque[k]
            return res[0], res[2] if split else None
        if environment is not None:
            environment.contacts((x, y, z), radius, live, a, wall)
            sdf_gone = zero
        else:
            # THICK, SIDED, OVERLAPPING walls.  Each segment is a half-space bounded by its line, whose normal is the segment's LEFT
            # normal (the polyline runs with the chamber on its left): a grain on the wrong side of the line, however deep, is
            # pushed back toward the chamber by the same contact law (never a clamp or a teleport).  The overlap is bounded by a
            # THICKNESS of 6 radii (the penetration depth the spring feels saturates there: a bounded, stable force) and the
            # segment extends past each end by ``ext`` (a third of the half-width), its weight tapering linearly to 0 over that
            # margin, so neighbouring walls overlap at every vertex: a grain that outruns a corner is still met by one of the walls
            # and there is no half-weight seam.  A grain inside the chamber near a concave corner meets both walls, as it does
            # against a floor and a side wall.
            ext = 0.3 * half + 1.0e-6
            for k in range(NV - 1):
                ax, ay, bx, by = a[f"px{k}"], a[f"py{k}"], a[f"px{k + 1}"], a[f"py{k + 1}"]
                ex, ey = bx - ax, by - ay
                len2 = ex * ex + ey * ey
                seg_len = (len2 + 1.0e-12).sqrt()
                inv_len = 1.0 / seg_len
                nlx, nly = -ey * inv_len, ex * inv_len
                side_s = (x - ax) * nlx + (y - ay) * nly
                along = ((x - ax) * ex + (y - ay) * ey) * inv_len                 # distance along the segment from its start
                w_start = ((along + ext) * (1.0 / ext)).clamp(0.0, 1.0)
                w_end = ((seg_len + ext - along) * (1.0 / ext)).clamp(0.0, 1.0)
                share = as_float(len2 > 1.0e-8) * w_start * w_end
                wall(_cap(radius - side_s, 6.0 * radius), live * share, (zero + nlx, zero + nly, zero))
            wall(radius - (dh - z), live, (zero, zero, zero - 1.0))             # the front plexiglass (+z), its normal points at the grain: -z
            wall(radius - (z + dh), live, (zero, zero, zero + 1.0))             # the back plexiglass (-z)
            wall(radius - (lid - y), live, (zero, zero - 1.0, zero))            # the lid: a ceiling at the runtime height ``lid`` (far unless the page closes it)
            # the SDF walls (``sdf_on`` = 1): the SAME thick sided saturating contact against the composed analytic chamber SDF of the true 3-D solids.
            # Contact when d < radius, the penetration (radius - d) saturating at 6 radii, the force along the SDF's analytic gradient (into the
            # fluid): a grain on the wrong side of a wall is pushed back by a bounded force, never clamped or moved.  sdf_on = 0: the validity
            # weight is an exact zero, so every term is an exact zero (and the law is the old law bit for bit).
            if sdf:
                sdf_on = a["sdf_on"]
                d_sdf, sdf_nx, sdf_ny, sdf_nz = sdf_field(x, y, z, lambda k, field: a[f"q{k}{field}"])
                wall(_cap(radius - d_sdf, 6.0 * radius), live * sdf_on, (sdf_nx, sdf_ny, sdf_nz))
                sdf_gone = live * sdf_on * as_float(d_sdf < -radius)           # the grain centre is more than a radius on the wrong side
            else:
                sdf_gone = x * 0.0
        tb = zero
        if spring_slots:
            # Each undirected edge is supplied at both endpoints. The force is
            # central and equal/opposite, so contact forces produce the die's
            # rotation through the graph without a separate spin rule.
            for slot in range(spring_slots):
                j = a[f"spring_j{slot}"].clamp(0.0, top)
                group_j = a["spring_group"].index_select(0, j)
                same_group = as_float((a["spring_group"] - group_j).abs() < 0.5)
                edge = a[f"spring_on{slot}"] * (same_group + (1.0 - same_group) * a["spring_intergrain"])
                dx = x.index_select(0, j) - x
                dy = y.index_select(0, j) - y
                dz = z.index_select(0, j) - z
                length = (dx * dx + dy * dy + dz * dz + 1.0e-30).sqrt()
                radial = ((vx.index_select(0, j) - vx) * dx +
                          (vy.index_select(0, j) - vy) * dy +
                          (vz.index_select(0, j) - vz) * dz) / length
                magnitude = edge * (a[f"spring_k{slot}"] * (length - a[f"spring_rest{slot}"]) +
                                    a[f"spring_damp{slot}"] * radial) / length
                f_[0] = f_[0] + magnitude * dx
                f_[1] = f_[1] + magnitude * dy
                f_[2] = f_[2] + magnitude * dz
        if body:
            # ---- the HINGED BODY (waterwheel), the 2-D law's: a hub disc and ``body_np`` capsule paddles in the body frame (hinge ``body_x, body_y``,
            # angle ``bth``), extruded through the depth (the contact is in the x-y plane; its normal has no z part).  The N paddles are ONE
            # evaluation: the grain's angle in the body frame picks the nearest paddle axis (``round(phi N / 2 pi)``) and the capsule is evaluated in
            # that paddle's frame; its analytic gradient is rotated back.  The contact is the wall contact (the same ``_contact``) against a surface
            # moving at ``bom x r`` (the grain's spin taken relative to ``bom``); the body takes the equal and opposite force at the contact point
            # ``centre - n radius`` (the point this grain's own friction torque arm uses, so angular momentum about the hinge axis is conserved pair
            # by pair) and the reaction of the rolling couple.
            bth, bom = a["bth"], a["bom"]
            bnp = _max(a["body_np"], a["body_np"] * 0.0 + 1.0)
            dxb, dyb = x - a["body_x"], y - a["body_y"]
            rr = (dxb * dxb + dyb * dyb + 1.0e-12).sqrt()
            d_hub = rr - a["body_rh"]
            cb0, sb0 = bth.cos(), bth.sin()
            phi = (cb0 * dyb - sb0 * dxb).atan2(cb0 * dxb + sb0 * dyb + 1.0e-9)
            sector = (phi * (bnp * (1.0 / TAU)) + 0.5).floor()
            alpha = bth + sector * (TAU * (1.0 / bnp))
            ca, sa = alpha.cos(), alpha.sin()
            px_, py_ = ca * dxb + sa * dyb, ca * dyb - sa * dxb
            half_p = 0.5 * a["body_pl"]
            d_pad, pgx, pgy = _sdf_box2(px_ - half_p, py_, half_p, a["body_ht"], a["body_ht"])
            near_pad = d_pad < d_hub
            d_b = AbstractTensor.where(near_pad, d_pad, d_hub)
            nbx = AbstractTensor.where(near_pad, ca * pgx - sa * pgy, dxb / rr)
            nby = AbstractTensor.where(near_pad, sa * pgx + ca * pgy, dyb / rr)
            gap_b = _cap(radius - d_b, 6.0 * radius)
            gforce, gcouple = wall(gap_b, live, (nbx, nby, zero), vel=(zero - bom * dyb, bom * dxb, zero), spin=(wx, wy, wz - bom), split=True)
            arm_x, arm_y = dxb - nbx * radius, dyb - nby * radius
            tb = ((arm_y * gforce[0] - arm_x * gforce[1]) - gcouple[2]) * live
        # ---- the integrator: gravity (the runtime vector), the interstitial fluid, the forces above.  A pending id with a clear
        # slot is placed at the inlet with its launch velocity; one with a blocked slot waits for the next step.  The fluid's
        # drag (Stokes 6 pi mu r v and quadratic) is implicit, so any viscosity damps and none explodes.
        # what this id is at the inlet (derived HERE, after the walk: not held across its dispatches)
        x0, y0, z0 = _nozzle(pid, centre, e1, e2, d_in, bar_half, bar_z)
        u_theta = _mix(pid, 1759.0, 17.0) * 2.0 - 1.0
        theta = u_theta * spread
        speed = (0.9 + _mix(pid, 2203.0, 29.0) * 0.7) * nozzle_speed
        ct, st = theta.cos(), theta.sin()
        vx0 = speed * (d_in[0] * ct + e1[0] * st)
        vy0 = speed * (d_in[1] * ct + e1[1] * st)
        vz0 = speed * (d_in[2] * ct + e1[2] * st)
        just = pending * as_float(blocked < 0.5)
        place = just + arming
        buoy = 1.0 - fl_rho / density
        speed_now = (vx * vx + vy * vy + vz * vz).sqrt()
        kdrag = 4.5 * fl_mu / (density * radius * radius) + 0.176 * fl_rho / (density * radius) * speed_now
        damp = 1.0 / (1.0 + live * kdrag * dt)
        # THERMOSTAT (Langevin): a random force per component of variance 2 gamma m kT / dt, with gamma the drag rate just
        # added (fluctuation-dissipation), so the grain's velocity relaxes to a Maxwell distribution of temperature kT; the
        # factor sqrt(1 + gamma dt / 2) makes the implicit drag's stationary variance exactly kT / m.  The same for the spin
        # (its rate: the spin drag plus the fluid's rotational Stokes drag).  The noise is a pure hash of (id, step, component),
        # so a replay repeats it; at kT = 0 every term is an exact zero.
        gamma_r = spin_drag + 10.0 * fl_mu / (density * radius * radius)
        step_now = (age * (1.0 / dt) + 0.5).floor()
        f_amp = (2.0 * kdrag * mass * temp * (1.0 / dt)).sqrt() * (1.0 + 0.5 * kdrag * dt).sqrt()
        q_amp = (2.0 * gamma_r * inertia * temp * (1.0 / dt)).sqrt() * (1.0 + 0.5 * gamma_r * dt).sqrt()
        for k in range(3):
            f_[k] = f_[k] + f_amp * _noise(pid, step_now, k)
            q_[k] = q_[k] + q_amp * _noise(pid, step_now, 3 + k)
        # the CASE FRAME (the walls are static here; legacy z turns use case_omega/case_domega, with x/y components
        # available for a full 3-D turn): besides the rotated gravity a grain feels the centrifugal
        # w^2 (r - p) and Euler -dw x (r - p) accelerations, and its velocity turns by -2 w dt (Coriolis, an exact rotation, so any
        # rate is stable); its own z-spin gains -dw/dt.  The defaults (0) add exact zeros.
        # The turning case is capped at what the walls can hold: the centrifugal load of a grain at the far wall (w^2 R) must be
        # met by the contact spring (omega^2 x penetration), so w is limited to omega sqrt(0.5 r / R) for the grain's radius r and
        # the chamber's reach R (its half-diagonal), and the angular acceleration to omega^2 0.5 r / R (the Euler load).  Past
        # that the spring would let a grain through by its own explicit step; the page's rate is honoured up to the cap.
        half_height = 0.5 * rows * cell
        reach = (half * half + half_height * half_height).sqrt() + 1.0e-6
        w_cap = omega * (0.5 * radius * (1.0 / reach)).sqrt()
        a_cap = omega * omega * 0.5 * radius * (1.0 / reach)
        case_omega = -_cap(-_cap(a["case_omega"], w_cap), w_cap)
        case_domega = -_cap(-_cap(a["case_domega"], a_cap), a_cap)
        rel_x, rel_y = x - a["pivot_x"], y - a["pivot_y"]
        old_fict_x = case_omega * case_omega * rel_x + case_domega * rel_y
        old_fict_y = case_omega * case_omega * rel_y - case_domega * rel_x
        # A vector turn uses -Omega x (Omega x r) - alpha x r.  Its vector magnitude, rather than each component,
        # obeys the same contact-spring bound; the slab depth enters the farthest-wall reach.  The zero-x/y path keeps
        # the original z law bit for bit.
        vector_on = (zero + a["case_omega_x"].abs() + a["case_omega_y"].abs() + a["case_domega_x"].abs() + a["case_domega_y"].abs()) > 0.0
        reach3 = (half * half + half_height * half_height + dh * dh).sqrt() + 1.0e-6
        w_cap3 = omega * (0.5 * radius * (1.0 / reach3)).sqrt()
        a_cap3 = omega * omega * 0.5 * radius * (1.0 / reach3)
        raw_om = (a["case_omega_x"], a["case_omega_y"], a["case_omega"])
        raw_al = (a["case_domega_x"], a["case_domega_y"], a["case_domega"])
        om_mag = (_dot(raw_om, raw_om) + 1.0e-20).sqrt()
        al_mag = (_dot(raw_al, raw_al) + 1.0e-20).sqrt()
        om_scale = _cap(w_cap3 * (1.0 / om_mag), 1.0)
        al_scale = _cap(a_cap3 * (1.0 / al_mag), 1.0)
        om = tuple(v * om_scale for v in raw_om)
        al = tuple(v * al_scale for v in raw_al)
        om_eff_mag = (_dot(om, om) + 1.0e-20).sqrt()
        rel = (rel_x, rel_y, z - a["pivot_z"])
        cent = _cross(om, _cross(om, rel))
        euler = _cross(al, rel)
        fict_x = AbstractTensor.where(vector_on, -cent[0] - euler[0], old_fict_x)
        fict_y = AbstractTensor.where(vector_on, -cent[1] - euler[1], old_fict_y)
        fict_z = AbstractTensor.where(vector_on, -cent[2] - euler[2], zero)
        # Translating case frame: the housing is static here, while the
        # particles feel -dÃ‚Â²(case displacement)/dtÃ‚Â².  The same displaced-fluid
        # buoyancy factor as gravity applies to this inertial acceleration.
        shake_cap = omega * omega * 0.5 * radius
        shake_x = -_cap(-_cap(a["case_acc_x"], shake_cap), shake_cap)
        shake_y = -_cap(-_cap(a["case_acc_y"], shake_cap), shake_cap)
        shake_z = -_cap(-_cap(a["case_acc_z"], shake_cap), shake_cap)
        if pose:
            # ---- THE SETTLE SPRING (see ``POSE_STATE``): the grain against its anchor, in the plane across its summed contact push,
            # its pull (spring and dashpot together) capped at the grip its contacts are not already spending as friction.
            push_size = (tally[1] * tally[1] + tally[2] * tally[2] + tally[3] * tally[3] + 1.0e-30).sqrt()
            across = tuple(tally[1 + k] * (1.0 / push_size) for k in range(3))
            stretch = (x - anchor[0], y - anchor[1], z - anchor[2])
            stretch_n = _dot(stretch, across)
            stretch = tuple(stretch[k] - stretch_n * across[k] for k in range(3))
            # the slip of the grain's contact points relative to what it is pressed against (each contact point's relative velocity weighted by its normal
            # force): the dashpot damps that, and the anchor rides with the supports, so a moving support carries a held grain and the
            # two springs of a pair in contact are equal and opposite
            relative = tuple(tally[5 + k] * (1.0 / (tally[8] + 1.0e-30)) for k in range(3))
            velocity_n = _dot(relative, across)
            sliding = tuple(relative[k] - velocity_n * across[k] for k in range(3))
            # stiffness and damping are the CONTACTS' (their effective masses and damping ratios, weighted by the normal forces), not
            # this grain's own: a pair's two springs then match, so an isolated pair keeps its momentum whatever its masses
            pressed = 1.0 / (tally[8] + 1.0e-30)
            k_settle = omega * omega * tally[12] * pressed
            dashpot = 2.0 * omega * tally[13] * pressed
            pull = tuple(-k_settle * stretch[k] - dashpot * sliding[k] for k in range(3))
            pull_size = (_dot(pull, pull) + 1.0e-30).sqrt()
            grip = (tally[0] - tally[4]).clamp(0.0, 1.0e30)
            held = _cap(grip * (1.0 / pull_size), 1.0)                       # 1 while the grip holds; past it the pull is cut to the grip
            # it acts where friction acts, at the contacts: their mean point (weighted by the normal forces), so the spring also turns the
            # grain, and a pair's two springs, equal and opposite at the same point, keep the pair's angular momentum too
            contact_arm = tuple(tally[9 + k] * (1.0 / (tally[8] + 1.0e-30)) for k in range(3))
            applied = tuple(live * a["settle_spring"] * held * pull[k] for k in range(3))
            twist = _cross(contact_arm, applied)
            for k in range(3):
                f_[k] = f_[k] + applied[k]
                q_[k] = q_[k] + twist[k]
            # past the grip the anchor slides after the grain, kept at the stretch the grip can hold
            stretch_size = (_dot(stretch, stretch) + 1.0e-30).sqrt()
            kept_stretch = _cap(grip * (1.0 / (k_settle + 1.0e-30)), stretch_size) * (1.0 / stretch_size)
            # the stretch the next step starts from: the kept stretch advanced by the contacts' relative velocity.  The anchor is set from
            # the grain's NEW position below, so the stretch advances by exactly that, opposite in the two lanes of a pair.  (Advanced by the
            # grain's velocity at the step's start, the anchor lagged the position by (v_next - v) dt = a dt^2, which differs between two
            # grains of different masses: an isolated unequal pair leaked 1e-4 of its momentum, measured compiled, 2026-12-30.)
            stretch_next = tuple(stretch[k] * kept_stretch + relative[k] * dt for k in range(3))
            # ---- THE HELD TURN (see ``POSE_STATE``): the grain's twist against what it is pressed against, across the summed push, held by
            # a couple capped at the rolling resistance the contacts are not already spending; the same steps as the settle spring's
            twist_n = _dot(twist_state, across)
            bent = tuple(twist_state[k] - twist_n * across[k] for k in range(3))
            rolling = tuple(tally[16 + k] * pressed for k in range(3))
            rolling_n = _dot(rolling, across)
            rolling = tuple(rolling[k] - rolling_n * across[k] for k in range(3))
            k_turn = omega * omega * tally[19] * pressed
            # its dashpot removes at most ``friction_share`` of the relative spin per step, as the rolling damper's stick limit does.  At
            # the full 2 zeta omega it removed 0.78 per step, on top of the corners' rolling dampers (0.6) and the settle spring's dashpot
            # on the contact point a turning hull slides (about 1.2): over 2, so the explicit step reversed the spin every step instead
            # of damping it (measured compiled, 2026-12-31: a cube under a cube chattered at +-0.19 rad/s, its tilt still)
            turn_dashpot = _cap(2.0 * omega * tally[20] * pressed, (FOUNTAIN_SCALES.friction_share / dt) * tally[19] * pressed)
            unbend = tuple(-k_turn * bent[k] - turn_dashpot * rolling[k] for k in range(3))
            unbend_size = (_dot(unbend, unbend) + 1.0e-30).sqrt()
            turn_grip = (tally[14] - tally[15]).clamp(0.0, 1.0e30)
            turn_held = _cap(turn_grip * (1.0 / unbend_size), 1.0)
            for k in range(3):
                q_[k] = q_[k] + live * a["settle_turn"] * turn_held * unbend[k]
            bent_size = (_dot(bent, bent) + 1.0e-30).sqrt()
            kept_bent = _cap(turn_grip * (1.0 / (k_turn + 1.0e-30)), bent_size) * (1.0 / bent_size)
            twist_next_raw = tuple(bent[k] * kept_bent + rolling[k] * dt for k in range(3))
        vx_a = (vx + live * (f_[0] / mass + grav[0] * buoy + fict_x - shake_x * buoy) * dt) * damp
        vy_a = (vy + live * (f_[1] / mass + grav[1] * buoy + fict_y - shake_y * buoy) * dt) * damp
        turn = (case_omega * dt) * -2.0
        c_turn, s_turn = turn.cos(), turn.sin()
        vx_c = AbstractTensor.where(live > 0.5, vx_a * c_turn - vy_a * s_turn, vx_a)
        vy_c = AbstractTensor.where(live > 0.5, vx_a * s_turn + vy_a * c_turn, vy_a)
        vxn = AbstractTensor.where(just > 0.5, vx0, vx_c)
        vyn = AbstractTensor.where(just > 0.5, vy0, AbstractTensor.where(arming > 0.5, vy * 0.0 + ARMED, vy_c))
        vz_a = (vz + live * (f_[2] / mass + grav[2] * buoy + fict_z - shake_z * buoy) * dt) * damp
        # Rodrigues' exact Coriolis rotation about the full case angular vector; legacy z rotations retain their
        # original arithmetic.  omega=0 gives the identity because both cross products are zero.
        axis = tuple(v * (1.0 / om_eff_mag) for v in om)
        turn3 = om_eff_mag * (-2.0 * dt)
        c3, s3 = turn3.cos(), turn3.sin()
        va = (vx_a, vy_a, vz_a)
        cross_v = _cross(axis, va)
        along = _dot(axis, va) * (1.0 - c3)
        rotated = tuple(va[k] * c3 + cross_v[k] * s3 + axis[k] * along for k in range(3))
        vx_c = AbstractTensor.where(vector_on, AbstractTensor.where(live > 0.5, rotated[0], vx_a), vx_c)
        vy_c = AbstractTensor.where(vector_on, AbstractTensor.where(live > 0.5, rotated[1], vy_a), vy_c)
        vz_c = AbstractTensor.where(vector_on, AbstractTensor.where(live > 0.5, rotated[2], vz_a), vz_a)
        vzn = AbstractTensor.where(just > 0.5, vz0, vz_c)
        sdamp = (1.0 - just) / (1.0 + live * gamma_r * dt)
        if pose:
            # ---- the POSE VARIANT's torque update: the summed contact torque through the grain's own tensor in the world frame,
            # ``R inverse(I_body) R^T``, where the sphere law divides by its one scalar.  Then the quaternion turns by the new spin and the
            # world angular momentum is kept across that turn (``advance_orientation``, Studio's).  Only a live grain turns; a grain placed
            # this step (or armed) is unrotated, as its spin is zero.
            spin_rate = _matvec(_world_inverse_inertia(quat, inverse_body), (q_[0], q_[1], q_[2]))
            wxn = (wx + live * (spin_rate[0] - AbstractTensor.where(vector_on, al[0], zero)) * dt) * sdamp
            wyn = (wy + live * (spin_rate[1] - AbstractTensor.where(vector_on, al[1], zero)) * dt) * sdamp
            wzn = (wz + live * (spin_rate[2] - AbstractTensor.where(vector_on, al[2], case_domega)) * dt) * sdamp
            turned, kept = advance_orientation(quat, (wxn, wyn, wzn), inverse_body, dt=dt, body_inertia=body_inertia)
            unrotated = (zero, zero, zero, zero + 1.0)
            quat_next = tuple(AbstractTensor.where(place > 0.5, unrotated[k], AbstractTensor.where(live > 0.5, turned[k], quat[k]))
                              for k in range(4))
            wxn = AbstractTensor.where(live > 0.5, kept[0], wxn)
            wyn = AbstractTensor.where(live > 0.5, kept[1], wyn)
            wzn = AbstractTensor.where(live > 0.5, kept[2], wzn)
        else:
            wxn = (wx + live * (q_[0] / inertia - AbstractTensor.where(vector_on, al[0], zero)) * dt) * sdamp
            wyn = (wy + live * (q_[1] / inertia - AbstractTensor.where(vector_on, al[1], zero)) * dt) * sdamp
            wzn = (wz + live * (q_[2] / inertia - AbstractTensor.where(vector_on, al[2], case_domega)) * dt) * sdamp
        xn = AbstractTensor.where(place > 0.5, x0, x + live * vxn * dt)
        yn = AbstractTensor.where(place > 0.5, y0, y + live * vyn * dt)
        zn = AbstractTensor.where(place > 0.5, z0, z + live * vzn * dt)
        if pose:
            anchor_next = tuple(AbstractTensor.where(place > 0.5, (x0, y0, z0)[k],
                                                     AbstractTensor.where(live > 0.5, (xn, yn, zn)[k] - stretch_next[k], anchor[k]))
                                for k in range(3))
            twist_next = tuple(AbstractTensor.where(place > 0.5, zero, AbstractTensor.where(live > 0.5, twist_next_raw[k], twist_state[k]))
                               for k in range(3))
        age_next = age + dt
        # ---- ORBEEZ: a swelling species takes up solvent through its OPEN surface.  A grain's surface is closed by what it touches (the
        # grains and walls in contact, ``FULL_COORDINATION`` closing it entirely), so its radius grows at ``swell`` x its initial radius per
        # second times the exposed fraction times the solvent present (the fluid's: 0 in air), up to ``swmax`` x the initial radius.  The
        # mass follows the volume (density constant), through ``current``.  A pure function of the state: deterministic.  With swell = 0
        # (the default) every term is an exact zero and the radius is the species radius, bit for bit.
        g1, g2, g3 = masks(_mix(pid, 1237.0, 5.0))
        swell = pick(table("swell"), g1, g2, g3)
        swmax = pick(table("swmax"), g1, g2, g3)
        exposure = (1.0 - blk[2] * (1.0 / FULL_COORDINATION)).clamp(0.0, 1.0)
        grown = _cap(rs + live * (swell * radius0 * exposure * solvent) * dt, radius0 * swmax)
        rs_next = AbstractTensor.where(place > 0.5, radius0, grown)
        # ---- colour from the angle of the launch vector.  theta_c is a hashed launch angle (+-0.7 rad, whatever the cone):
        # the hue turns four times as fast as it so the fan spans most of the wheel: trig = atan2, rotation = the
        # double-angle formulas applied twice to cos/sin (no atan2).
        theta_c = u_theta * 0.7
        cth = theta_c.cos()
        sth = theta_c.sin()
        c2 = cth * cth - sth * sth
        s2 = 2.0 * cth * sth
        c = c2 * c2 - s2 * s2
        sn = 2.0 * c2 * s2
        hue = sth.atan2(cth) * (4.0 / TAU) + 0.5
        root3 = 0.5773502691896258
        rot_r = (c * (2.0 / 3.0)) * 0.85 + 0.5
        rot_g = (c * (-1.0 / 3.0) + sn * root3) * 0.85 + 0.5
        rot_b = (c * (-1.0 / 3.0) - sn * root3) * 0.85 + 0.5
        # mode 2: TIME STRATA -- hue turns ``strata`` times over the emission (a runtime uniform), so the settled pile is
        # layered by the order its grains arrived (ids are emitted in order)
        m2 = as_float(mode > 1.5)
        hue = hue + m2 * (pid * (strata * (1.0 / float(active))) - hue)
        m = as_float(mode > 0.5) * (1.0 - m2)
        hue_r = _ramp(hue, 0.0)
        hue_g = _ramp(hue, 2.0 / 3.0)
        hue_b = _ramp(hue, 1.0 / 3.0)
        base_r = hue_r + m * (rot_r.clamp(0.0, 1.0) - hue_r)
        base_g = hue_g + m * (rot_g.clamp(0.0, 1.0) - hue_g)
        base_b = hue_b + m * (rot_b.clamp(0.0, 1.0) - hue_b)
        keep = 1.0 - use_image
        cr = base_r * keep + ir * use_image
        cg = base_g * keep + ig * use_image
        cb = base_b * keep + ib * use_image
        # ---- CONSERVATION COUNTERS and ENERGY of the state just computed.  Every id is in exactly one class:
        # nan (not finite), parked (the zero state), outside (past a wall, the plexiglass or under the floor) or live.
        finite = as_float(xn.abs() < 1.0e30) * as_float(yn.abs() < 1.0e30) * as_float(zn.abs() < 1.0e30) \
            * as_float(vxn.abs() < 1.0e30) * as_float(vyn.abs() < 1.0e30) * as_float(vzn.abs() < 1.0e30) \
            * as_float(wxn.abs() < 1.0e30) * as_float(wyn.abs() < 1.0e30) * as_float(wzn.abs() < 1.0e30)
        if pose:
            for component in quat_next:
                finite = finite * as_float(component.abs() < 1.0e30)
        placed = finite * as_float((xn.abs() + yn.abs() + zn.abs()) >= 1.0e-30) * as_float(vyn >= ARMED * 0.5)
        if environment is None:
            past_x, past_y, past_z = as_float(xn.abs() > half + radius), as_float(yn < -radius), as_float(zn.abs() > dh + radius)
            inside_box = (1.0 - past_x) * (1.0 - past_y) * (1.0 - past_z) * (1.0 - sdf_gone)
            c_out_x, c_out_y, c_out_z, c_sdf = placed * past_x, placed * past_y, placed * past_z, placed * sdf_gone
        else:
            inside_box = environment.contains((xn, yn, zn), radius, a)
            c_out_x = c_out_y = c_out_z = c_sdf = vxn * 0.0
        outside = placed * (1.0 - inside_box)
        c_nan = 1.0 - finite
        c_parked = finite * (1.0 - placed)
        c_out = outside
        c_live = placed - outside
        v2 = AbstractTensor.where(placed > 0.5, vxn * vxn + vyn * vyn + vzn * vzn, vxn * 0.0)
        if pose:
            # rotational energy through the tensor in the world frame of the NEW orientation: w . (R I_body R^T) w / 2
            spin_n = (wxn, wyn, wzn)
            turned_inertia = _world_inverse_inertia(quat_next, body_inertia)          # (the helper rotates any body tensor)
            ke = 0.5 * mass * v2 + AbstractTensor.where(placed > 0.5, 0.5 * _dot(spin_n, _matvec(turned_inertia, spin_n)), vxn * 0.0)
        else:
            ke = 0.5 * mass * v2 + AbstractTensor.where(placed > 0.5, 0.5 * inertia * (wxn * wxn + wyn * wyn + wzn * wzn), vxn * 0.0)
        c_drop = dropped
        # ---- fixed-order reduction (Hillis-Steele): after the shifts 1, 2, 4 .. element 0 holds the total,
        # always as the same tree of additions, so native, wasm and WebGPU add in one order
        for shift in scan_shifts:
            gate = as_float(pid + float(shift) < float(n))
            partner = (pid + float(shift)).clamp(0.0, top_i)
            ke = ke + ke.index_select(0, partner) * gate
            if body:
                tb = tb + tb.index_select(0, partner) * gate
            c_nan = c_nan + c_nan.index_select(0, partner) * gate
            c_parked = c_parked + c_parked.index_select(0, partner) * gate
            c_out = c_out + c_out.index_select(0, partner) * gate
            c_live = c_live + c_live.index_select(0, partner) * gate
            c_drop = c_drop + c_drop.index_select(0, partner) * gate
            c_out_x = c_out_x + c_out_x.index_select(0, partner) * gate
            c_out_y = c_out_y + c_out_y.index_select(0, partner) * gate
            c_out_z = c_out_z + c_out_z.index_select(0, partner) * gate
            c_sdf = c_sdf + c_sdf.index_select(0, partner) * gate
            v2 = v2 + (v2.index_select(0, partner) * gate - v2).clamp(0.0, 1.0e30)
        if body:
            # ---- the BODY's step, in engine_toy's order (DrivetrainSolver): the applied torques first (the grains' reaction, from the reduction's
            # element 0; ``body_tau``, an absolute torque a machine-sim coupling writes; ``body_alpha`` x I, the motor as an acceleration),
            # ``omega += torque / I dt``; then the hinge, a ``rotational-bearing`` edge to the frame (omega = 0), solved as
            # ``rotational_friction.friction_impulse`` does: the viscous drag ``gam I |omega|`` capped at sticking (it never reverses omega).
            inertia_b = a["body_i"]
            tau_c = tb.index_select(0, pid * 0.0)
            om1 = a["bom"] + (tau_c + a["body_tau"] + a["body_alpha"] * inertia_b) * (1.0 / inertia_b) * dt
            mag = _min(a["body_gam"] * inertia_b * om1.abs() * dt, om1.abs() * inertia_b)
            om2 = om1 - _sgn(om1) * mag * (1.0 / inertia_b)
            th1 = a["bth"] + om2 * dt
            th2 = th1 - TAU * (th1 * (1.0 / TAU) + 0.5).floor()
            return (xn, yn, zn, vxn, vyn, vzn, wxn, wyn, wzn, age_next, rs_next) + (quat_next + anchor_next + twist_next if pose else ()) + (
                th2, om2, cr, cg, cb, radius, act,
                ke, v2, c_nan, c_out, c_parked, c_live, c_drop, c_out_x, c_out_y, c_out_z, c_sdf, th2, om2, tau_c)
        return (xn, yn, zn, vxn, vyn, vzn, wxn, wyn, wzn, age_next, rs_next) + (quat_next + anchor_next + twist_next if pose else ()) + (
            cr, cg, cb, radius, act,
            ke, v2, c_nan, c_out, c_parked, c_live, c_drop, c_out_x, c_out_y, c_out_z, c_sdf)

    return fountain_step


# ------------------------------------------------------------------- columns
def _f32(a) -> np.ndarray:
    """Rounded through float32: the page's buffers and the reference see one value."""
    return np.asarray(a, dtype=np.float32).astype(np.float64)


def initial_columns(n: int, *, mix: float = 0.5, mode: int = 0, use_image: float = 0.0, active: int | None = None,
                    aspect: float | None = None, strata: float = STRATA, params: dict | None = None,
                    shape: str = "box", inlet: str = "fountain", pose: bool = False, inertia_shapes=None) -> dict[str, np.ndarray]:
    """Round zero for ``n`` ids: the state is zero, ``pid`` is the iota and the image colours are zero.
    Nothing else is per-id.  The chamber is that of ``active`` ids (default ``n``) at ``aspect``.  ``pose``: the pose variant's
    columns too (the quaternions zero, as every parked column is; ``inertia_shapes`` as ``pose_uniforms`` takes them)."""
    zeros = np.zeros(n)
    columns = {name: zeros.copy() for name in STATE + (POSE_STATE if pose else ()) + (BODY_STATE if shape in BODY_SHAPES else ()) + ("ir", "ig", "ib")}
    if pose:
        columns.update({name: np.float64(value) for name, value in pose_uniforms(inertia_shapes).items()})
    elif inertia_shapes is not None:
        raise ValueError("inertia shapes belong to the pose variant (pose=True)")
    columns["pid"] = np.arange(n, dtype=np.float64)
    columns.update(uniforms(n=int(active or n), mode=mode, use_image=use_image, mix=mix, aspect=aspect, strata=strata,
                            params=params, shape=shape, inlet=inlet))
    return columns


def fit_extent(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rest positions -> image coordinates ``(u across, v down)``: the pile's own
    bounding box is the picture frame.  The page's runtime applies the same rule."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    u = (x - x.min()) / max(float(x.max() - x.min()), 1e-12)
    v = 1.0 - (y - y.min()) / max(float(y.max() - y.min()), 1e-12)
    return _f32(u), _f32(v)


def sample_raster(raster: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Nearest-pixel sample of an ``(h, w, 3)`` uint8 raster at frame fractions
    (``u`` across, ``v`` down), as float64 in [0, 1] (``byte / 255``, float32
    rounded).  The page's ``sampleRasterAt`` is the same formula."""
    h, w = raster.shape[:2]
    px = np.clip((np.asarray(u) * w).astype(np.int64), 0, w - 1)
    py = np.clip((np.asarray(v) * h).astype(np.int64), 0, h - 1)
    return _f32(raster[py, px, :3] / 255.0)


class SettleDetector:
    """The settle rule over a series of diagnostics sampled every ``SETTLE['sample']`` steps: ``push`` returns the step S
    that completes the hold, else ``None``."""

    def __init__(self, active: int, pad: int, params: dict | None = None):
        self.p, self.active, self.pad, self.peak, self.quiet = params or SETTLE, int(active), int(pad), 0.0, 0

    def push(self, step: int, ke: float, vmax2: float, n_parked: float) -> int | None:
        self.peak = max(self.peak, ke)
        emitted = n_parked <= self.pad - self.active
        quiet = (emitted and ke <= self.p["ke_per_id"] * self.active and ke <= self.p["relative"] * self.peak
                 and math.sqrt(vmax2) <= self.p["speed"])
        self.quiet = self.quiet + 1 if quiet else 0
        return step if self.quiet >= self.p["hold_samples"] else None


def settle_step(series: dict[str, np.ndarray], active: int, pad: int, params: dict | None = None) -> int | None:
    """S for a per-step series of the diagnostics (``series[name][k]`` after step ``k + 1``)."""
    p = params or SETTLE
    detector = SettleDetector(active, pad, p)
    for step in range(p["sample"], len(series["ke"]) + 1, p["sample"]):
        found = detector.push(step, float(series["ke"][step - 1]), float(series["vmax2"][step - 1]), float(series["n_parked"][step - 1]))
        if found is not None:
            return found
    return None


# ------------------------------------------------------------------- piece
class FountainPiece(LawPiece):
    """The fountain law as a ``LawPiece`` (the repository's law-product machinery)."""

    entry = "fountain_step"
    argument_names = ARGUMENTS
    output_names = OUTPUTS

    def __init__(self, batch: int, active: int | None = None):
        super().__init__(batch)
        # ``LawPiece`` files its native product under entry + source digest + argument list;
        # the law and its shapes depend on the id count and the active count.
        self.entry = f"fountain_step_{int(batch)}_{int(active or batch)}"


def make_piece(n: int, active: int | None = None, body: bool = False, pose: bool = False, hulls=None) -> FountainPiece:
    """A ``FountainPiece`` whose law is ``make_law(n, active)`` (``body``: the hinged-body variant; ``pose``: the pose variant; each with its own
    argument list).  ``hulls``: the pose variant's hull per species; they need the flat law (no SDF walls)."""
    _state, arguments, outputs = law_layout(body, pose)

    class Sized(FountainPiece):
        law = staticmethod(make_law(n, active, body=body, pose=pose) if hulls is None
                           else make_law(n, active, sdf=False, pose=pose, hulls=hulls))
        argument_names = arguments
        output_names = outputs
    piece = Sized(n, active)
    if body:
        piece.entry += "_body"
    if pose:
        piece.entry += "_pose"
    if hulls is not None:                                        # the vertices are constants of the law: a product is filed under them
        piece.entry += "_hull" + hashlib.sha256(repr(hull_table(hulls)).encode("utf-8")).hexdigest()[:8]
    return piece


def run_frames(piece: LawPiece, columns: dict[str, np.ndarray], steps: int) -> dict[str, np.ndarray]:
    """Advance ``steps`` fixed steps through ``piece`` (its compiled product
    when compiled, otherwise the AbstractTensor law); returns the final state,
    the colour columns and ``rad``."""
    body = "bth" in columns                                      # the hinged-body variant carries its two state columns
    pose = "qw" in columns                                       # the pose variant carries each grain's quaternion
    names, args, outs = law_layout(body, pose)
    state = {name: np.array(columns[name], dtype=np.float64) for name in names}
    extra = {}
    for _ in range(int(steps)):
        outputs = piece(*[state[n] if n in state else columns[n] for n in args])
        produced = dict(zip(outs, outputs))
        for name in names:
            state[name] = produced[name + "_next"]
        extra = {name: produced[name] for name in ("cr", "cg", "cb", "rad", "shown") + DIAGNOSTICS + (BODY_DIAGNOSTICS if body else ())}
    return {**state, **extra}


# -------------------------------------------------------------------- game
#: size tag -> (active ids, sort length).  ``small`` is the wasm demonstration; the rest are the
#: ladder the page offers (4096 .. 10M).  The sort length is the next power of two.
SIZES = {
    "one": (1, 2),
    "small": (256, 256), "4k": (4096, 4096), "16k": (16384, 16384), "64k": (65536, 65536),
    "256k": (262144, 262144), "1M": (1048576, 1048576), "4M": (4194304, 4194304),
    "10M": (10_000_000, 10_000_000),
}
DEFAULT_SIZE = "4k"
N_FULL = SIZES[DEFAULT_SIZE][0]
N_SMALL = SIZES["small"][0]
#: The free board the game occupies in the main scene (board units); the world window of the
#: default size is mapped onto it, and the page maps the other sizes' windows the same way.
BOARD = board_size(basin(N_FULL)["view"])


#: The compiler's arena for this law (``fountain3d_build``: 14 feeds + 23 outputs + the reduction's 14 = 51 slots, 204 B/id; a test holds it equal to the
#: generated program's), stacked into at most 7 lane bindings beside the uniform head.  The z grid adds no per-id column: the cell index is rebuilt
#: from the state, so the volume costs what the slab did; the orbeez radius ``rs`` is the one state column added since (2 slots: its feed and its
#: output, 49 -> 51).  A binding is ``ceil(51 / 7) = 8`` slots of ``n`` floats at the sizes where the class-limit split does not apply: 10M ids need
#: 320 MB per binding (280 MB before ``rs``), over the 240 MB ``maxStorageBufferBindingSize`` class limit (the runtime refuses a device that
#: cannot hold it, with the reason on screen; the size control says what 10M needs).  Seven lanes cannot absorb the slot (7 x 7 = 49).
ARENA_SLOTS = 51
STORAGE_LANES = 7
BINDING_CLASS_LIMIT = 240e6
BINDING_SPLIT_BYTES = int(BINDING_CLASS_LIMIT)               # the generator splits a binding at the class limit (not 256 MiB)


def binding_bytes(n: int) -> float:
    """The bytes of one storage binding of the generated program at ``n`` ids (``emit_tensor_program_passes``'s stacking)."""
    per = max(BINDING_SPLIT_BYTES // (4 * int(n)), -(-ARENA_SLOTS // STORAGE_LANES))
    return float(min(per, ARENA_SLOTS) * int(n) * 4)


def measured_temperature(diag) -> float:
    """kT measured from the law's diagnostics: the kinetic + rotational energy over the live grains' six degrees of freedom
    (each holds kT / 2), so ``ke = 3 n_live kT``."""
    return float(diag["ke"]) / (3.0 * max(float(diag["n_live"]), 1.0))


def __getattr__(name):
    """The server side (``FountainGame``, the page's option lists) lives in ``fountain_game``, which the compiled products'
    digest does not include: an edit to the page's controls never re-keys the law.  Names the law does not define are
    looked up there, so ``fountain.FountainGame`` keeps working."""
    import importlib
    try:
        return getattr(importlib.import_module("meowdoku.fountain_game"), name)
    except AttributeError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
