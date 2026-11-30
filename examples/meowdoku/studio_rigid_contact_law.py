"""Contact-point wrench for a moving Studio solid against an authored surface.

The full scene BVH and exact moving mesh choose contacts. This scalar SymPy law
turns one admitted contact into an impulse on the solid and an equal opposite
reaction on the contacted body. It never chooses a proxy shape or integrates a
pose. A solver must consume every manifold contact and feed its updated velocity
into the next contact before accepting a frame.
"""
from __future__ import annotations

import sympy as sp

from src.compiler.symbolic_equation_compiler import compile_symbolic_program


AXES = "xyz"
INPUT_NAMES = (
    *(f"velocity_{axis}" for axis in AXES),
    *(f"angular_velocity_{axis}" for axis in AXES),
    *(f"normal_{axis}" for axis in AXES),
    *(f"arm_{axis}" for axis in AXES),
    *(f"inverse_inertia_{row}{col}" for row in AXES for col in AXES),
    "inverse_mass", "penetration", "stiffness", "damping",
    "restitution", "friction", "dt", "contact_active",
)
OUTPUT_NAMES = (
    *(f"impulse_{axis}" for axis in AXES),
    *(f"reaction_{axis}" for axis in AXES),
    *(f"angular_impulse_{axis}" for axis in AXES),
    "normal_impulse", "tangent_impulse", "normal_effective_mass",
)


def rigid_contact_equations():
    """Semi-implicit compliant normal plus Coulomb tangential impulse.

    The scene owns the contact normal. Positive penetration means the exact
    moving surface crossed that scene surface. The stiffness and damping are
    physical contact values, separate from Phong roughness. Inverse inertia is
    the current world-frame tensor; the contact arm is from the body's COM.
    """
    s = {name: sp.Symbol(name, real=True) for name in INPUT_NAMES}
    vector = lambda prefix: sp.Matrix([s[f"{prefix}_{axis}"] for axis in AXES])
    velocity, omega, normal, arm = (vector(name) for name in
                                    ("velocity", "angular_velocity", "normal", "arm"))
    inverse_inertia = sp.Matrix(3, 3, lambda i, j: s[f"inverse_inertia_{AXES[i]}{AXES[j]}"])
    at_contact = velocity + omega.cross(arm)
    vn = at_contact.dot(normal)
    closing = sp.Max(-vn, 0)
    normal_arm = arm.cross(normal)
    inverse_normal_mass = s["inverse_mass"] + normal_arm.dot(inverse_inertia * normal_arm)
    # Restitution acts on closing speed. The material spring acts on actual
    # overlap and is integrated over this dt; damping is contact-local.
    normal_impulse = s["contact_active"] * sp.Max(
        (1 + s["restitution"]) * closing / inverse_normal_mass +
        s["dt"] * (s["stiffness"] * sp.Max(s["penetration"], 0) +
                   s["damping"] * closing), 0)
    tangent = at_contact - vn * normal
    tangent_speed = sp.sqrt(tangent.dot(tangent) + sp.Float("1e-30"))
    tangent_direction = tangent / tangent_speed
    tangent_arm = arm.cross(tangent_direction)
    inverse_tangent_mass = s["inverse_mass"] + tangent_arm.dot(inverse_inertia * tangent_arm)
    tangent_impulse = s["contact_active"] * sp.Min(
        tangent_speed / inverse_tangent_mass, s["friction"] * normal_impulse)
    impulse = normal_impulse * normal - tangent_impulse * tangent_direction
    angular_impulse = arm.cross(impulse)
    outputs = {
        **{f"impulse_{axis}": impulse[i] for i, axis in enumerate(AXES)},
        **{f"reaction_{axis}": -impulse[i] for i, axis in enumerate(AXES)},
        **{f"angular_impulse_{axis}": angular_impulse[i] for i, axis in enumerate(AXES)},
        "normal_impulse": normal_impulse,
        "tangent_impulse": tangent_impulse,
        "normal_effective_mass": 1 / inverse_normal_mass,
    }
    return tuple(sp.Eq(sp.Symbol(name), outputs[name], evaluate=False)
                 for name in OUTPUT_NAMES), s


def compile_rigid_contact_step():
    return compile_symbolic_program(rigid_contact_equations,
                                    name="studio_rigid_contact_step")
