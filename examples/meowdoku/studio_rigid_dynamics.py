"""Rigid-body contact law shared by Studio subjects and fountain grains.

The caller supplies contact points on the authored hull and their scene normals.
This law advances one pose per body.  It never advances hull vertices separately:
each contact point writes a force at its lever arm through the fountain's contact
law (``fountain3d.point_contact``); the forces and torques sum, and one integrator
step integrates them.  No contact changes a velocity or a position on the spot.
All arithmetic below is AbstractTensor arithmetic and can be lowered by Turing.
"""

from __future__ import annotations

from src.common.tensors import AbstractTensor


#: What the contact law needs beyond friction and restitution, as named columns of a Studio law.  EVERY scaling constant the law uses is one
#: of them and is required: a Studio law has no built-in value for any (the fountain's are board-unit constants of its own law).
#: ``contact_frequency`` (rad/s) is the spring, ``omega`` in ``kn = omega^2 m_eff``; ``body_radius`` the body's radius (rolling contact, the
#: Hertz and adhesion ranges); ``contact_hertz`` and ``contact_cohesion`` the two blends (0 switches each off); the rest are
#: ``fountain3d.ContactScales``, in the same order.
CONTACT_SCALE_NAMES = ("contact_slip_speed", "contact_spin_reference", "contact_hertz_reference", "contact_cohesion_range",
                       "contact_friction_share", "contact_cohesion_gravity")
#: ``physics_scale`` is the OPTIONAL PHYSICS SCALE of a Studio subject (1 = none): the physical world is that many times the Studio's
#: lengths, so a big world's motion can be staged in the small space the lights and camera work in.  See ``rigid_force_step``.
CONTACT_NAMES = ("contact_frequency", "rolling_resistance", "body_radius", "contact_hertz", "contact_cohesion") + CONTACT_SCALE_NAMES + (
    "physics_scale",)


def contact_arguments(a):
    """The keyword arguments of ``rigid_force_step`` that a Studio law's named columns ``a`` hold (all of ``CONTACT_NAMES``)."""
    from meowdoku.fountain3d import ContactScales
    return {"contact_frequency": a["contact_frequency"], "rolling_resistance": a["rolling_resistance"], "contact_radius": a["body_radius"],
            "hertz": a["contact_hertz"], "cohesion": a["contact_cohesion"],
            "scales": ContactScales(*(a[name] for name in CONTACT_SCALE_NAMES)), "physics_scale": a["physics_scale"]}


class RigidContactProgram:
    """Batched rigid step stage using the Studio compiler's named-column ABI.

    Contact columns must be refreshed by the collision stage at each physics
    step. The body pose and all material/mass columns are owned by the caller's
    Studio capture; this stage provides no replacement scene or mass model.
    """
    state_names = ("x", "y", "z", "qx", "qy", "qz", "qw",
                   "vx", "vy", "vz", "wx", "wy", "wz")
    constant_names = (("inverse_mass",) + tuple(f"inverse_inertia_{i}{j}" for i in range(3) for j in range(3))
                      + ("friction", "restitution") + CONTACT_NAMES)
    uniform_names = ("grav_x", "grav_y", "grav_z")
    runtime_input_names = uniform_names
    iota_names = ()
    diagnostic_names = ()
    output_names = tuple(f"{name}_next" for name in state_names)

    def __init__(self, contact_count=4):
        if type(contact_count) is not int or not 1 <= contact_count <= 8:
            raise ValueError("rigid step requires 1..8 manifold slots")
        self.contact_count = contact_count
        self.dynamic_input_names = tuple(f"contact_{slot}_{name}" for slot in range(contact_count)
            for name in ("x", "y", "z", "nx", "ny", "nz", "depth", "active"))
        self.input_names = self.dynamic_input_names
        self.arguments = self.state_names + self.constant_names + self.uniform_names + self.input_names

    def law(self, pad, active, *, dt):
        if pad != active:
            raise ValueError("rigid stage requires exact active body lanes")
        def step(*values):
            a = dict(zip(self.arguments, values, strict=True))
            contacts = tuple((tuple(a[f"contact_{s}_{k}"] for k in ("x", "y", "z")),
                tuple(a[f"contact_{s}_{k}"] for k in ("nx", "ny", "nz")),
                a[f"contact_{s}_depth"], a[f"contact_{s}_active"]) for s in range(self.contact_count))
            result = rigid_force_step(tuple(a[k] for k in ("x", "y", "z")),
                tuple(a[k] for k in ("qx", "qy", "qz", "qw")),
                tuple(a[k] for k in ("vx", "vy", "vz")), tuple(a[k] for k in ("wx", "wy", "wz")),
                a["inverse_mass"], tuple(tuple(a[f"inverse_inertia_{i}{j}"] for j in range(3)) for i in range(3)),
                contacts, dt=dt, gravity=tuple(a[k] for k in self.uniform_names),
                friction=a["friction"], restitution=a["restitution"], **contact_arguments(a))
            return tuple(component for vector in result for component in vector)
        return step


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _matvec(m, v):
    return (_dot(m[0], v), _dot(m[1], v), _dot(m[2], v))


def _transpose3(m):
    return ((m[0][0], m[1][0], m[2][0]),
            (m[0][1], m[1][1], m[2][1]),
            (m[0][2], m[1][2], m[2][2]))


def _matmul3(a, b):
    # Fixed tensor components retain literal row/column identities in the
    # source ABI; all entries are still live AbstractTensor operands.
    columns = _transpose3(b)
    return ((_dot(a[0], columns[0]), _dot(a[0], columns[1]), _dot(a[0], columns[2])),
            (_dot(a[1], columns[0]), _dot(a[1], columns[1]), _dot(a[1], columns[2])),
            (_dot(a[2], columns[0]), _dot(a[2], columns[1]), _dot(a[2], columns[2])))


def _inverse3(m):
    """Inverse of a 3x3 tensor: its cofactors transposed, over its determinant.

    Taken in the law from the tensor it multiplies, so the pair agrees to the
    working precision. A tensor and an inverse rounded separately to f32
    differ from a true pair by a fixed factor (1.5e-8 for the sphere's 0.4
    and 2.5), and a pose step that multiplies by one and then the other gains
    that much angular momentum every step.
    """
    (a, b, c), (d, e, f), (g, h, i) = m
    row0 = (e*i - f*h, c*h - b*i, b*f - c*e)
    row1 = (f*g - d*i, a*i - c*g, c*d - a*f)
    row2 = (d*h - e*g, b*g - a*h, a*e - b*d)
    determinant = a*row0[0] + b*row1[0] + c*row2[0]
    return (tuple(value / determinant for value in row0),
            tuple(value / determinant for value in row1),
            tuple(value / determinant for value in row2))


def _rotation(q):
    x, y, z, w = q
    two = 2.0
    return ((1.0 - two * (y*y + z*z), two * (x*y - z*w), two * (x*z + y*w)),
            (two * (x*y + z*w), 1.0 - two * (x*x + z*z), two * (y*z - x*w)),
            (two * (x*z - y*w), two * (y*z + x*w), 1.0 - two * (x*x + y*y)))


def _world_inverse_inertia(q, inverse_body):
    rotation = _rotation(q)
    return _matmul3(_matmul3(rotation, inverse_body), _transpose3(rotation))


def hull_plane_contacts(position, orientation, vertices, normal, offset, *, margin=0.00001):
    """Four distributed hull contacts with an inward-facing scene plane.

    Vertices are immutable body coordinates relative to Studio's centre of
    mass. All coordinates may be tensor columns, batching independent bodies.
    The first point is deepest; further points maximize distance from points
    already selected, preserving the footprint of a face resting on a plane.
    This primitive is for an admitted plane; finite surface boundaries must
    be handled by the scene's narrow phase before using it.
    """
    if len(vertices) < 4 or margin < 0:
        raise ValueError("a convex hull and nonnegative contact margin are required")
    rotation = _rotation(orientation)
    points = [tuple(position[k] + _dot(rotation[k], vertex) for k in range(3))
              for vertex in vertices]
    depth = [offset - _dot(point, normal) for point in points]
    zero = position[0] * 0.0
    available = [d >= -margin for d in depth]
    selected = []
    distances = [zero for _ in points]
    for slot in range(min(4, len(points))):
        best_score = zero - 1.0e30
        best_index = zero - 1.0
        best_point = (zero, zero, zero)
        best_depth = zero
        for index, point in enumerate(points):
            score = depth[index] if slot == 0 else distances[index]
            take = available[index] & (score > best_score)
            best_score = AbstractTensor.where(take, score, best_score)
            best_index = AbstractTensor.where(take, zero + float(index), best_index)
            best_point = tuple(AbstractTensor.where(take, point[k], best_point[k]) for k in range(3))
            best_depth = AbstractTensor.where(take, depth[index], best_depth)
        active = AbstractTensor.where(best_index >= 0.0, zero + 1.0, zero)
        selected.append((best_point, normal, best_depth, active))
        for index, point in enumerate(points):
            available[index] = available[index] & (best_index != float(index))
            delta = tuple(point[k] - best_point[k] for k in range(3))
            distance = _dot(delta, delta)
            distances[index] = distance if slot == 0 else AbstractTensor.where(
                distance < distances[index], distance, distances[index])
    return tuple(selected)


def restitution_damping_ratio(restitution):
    """The damping ratio of the spring and dashpot that gives back ``restitution`` of a closing speed (what the contact law calls ``zeta``)."""
    log_e = restitution.clamp(1e-6, 1.0).log()
    return -log_e / (log_e * log_e + 9.869604401089358).sqrt()


def rigid_force_step(position, orientation, velocity, omega, inverse_mass, inverse_body_inertia, contacts, *, dt, gravity,
                     friction, restitution, contact_frequency, rolling_resistance, contact_radius, hertz, cohesion, scales,
                     physics_scale, body_inertia=None, contact_points_relative=False):
    """One step of one rigid body: its contacts write forces, then the integrator integrates them.

    Each contact is ``(point, normal, penetration, active)``, with scalar
    AbstractTensor coordinates and a normal pointing into the moving body.
    Every contact is ``fountain3d.point_contact``: the fountain's contact and
    friction law at the point's lever arm, the same writer the fountain's hull
    grains use.  Their forces and torques sum; no contact moves state and their
    order does not matter.  Then, in the fountain integrator's order: the
    velocity takes the force and gravity, the position the new velocity, the
    spin the torque through the world inverse inertia, and the pose turns
    (``advance_orientation``).
    ``contact_points_relative`` accepts world-oriented COM-relative points,
    avoiding cancellation when millimetre contacts sit metres from the origin.
    ``scales`` is a ``fountain3d.ContactScales``; every field is the caller's.
    ``contact_frequency`` is held to the explicit step's bound, the fountain's
    ``OMEGA_MAX`` at its ``DT``, scaled to this ``dt``.

    ``physics_scale`` s (1 = none) makes the physical world s times the
    coordinates this step works in.  Write the physical lengths X = s x.  The
    contact law per unit mass is the same in x: a point's effective mass over
    the body's mass, the spring ``omega^2 x overlap``, the dashpot and every
    angle carry no length scale.  Three terms do: gravity is an acceleration,
    so g becomes g / s; the slip speed over which friction saturates is a
    speed, so it becomes ``vref / s``; and the cohesion's gravity becomes
    ``gravity / s``.  Nothing else changes, and s = 1 divides by one.
    """
    from meowdoku.fountain3d import DT, OMEGA_MAX, point_contact
    if not 0 < dt <= 1.0 or not 1 <= len(contacts) <= 8:
        raise ValueError("rigid step needs a bounded timestep and contact manifold")
    gravity = tuple(component / physics_scale for component in gravity)
    scales = scales._replace(vref=scales.vref / physics_scale, gravity=scales.gravity / physics_scale)
    turn_inverse = _world_inverse_inertia(orientation, inverse_body_inertia)
    mass = 1.0 / inverse_mass
    zeta = restitution_damping_ratio(restitution)
    frequency = contact_frequency.clamp(1.0e-6, OMEGA_MAX * DT / dt)
    zero = position[0] * 0.0
    force = [zero, zero, zero]
    torque = [zero, zero, zero]
    for point, normal, penetration, active in contacts:
        arm = point if contact_points_relative else tuple(point[i] - position[i] for i in range(3))
        pushed, turned = point_contact(penetration, active, normal, velocity, omega, arm, mass, turn_inverse, frequency, friction, zeta,
                                       rolling_resistance, contact_radius, hertz, cohesion, dt=dt, scales=scales)
        for i in range(3):
            force[i] = force[i] + pushed[i]
            torque[i] = torque[i] + turned[i]
    # ---- the integrator: the only place state moves
    velocity = tuple(velocity[i] + (force[i] * inverse_mass + gravity[i]) * dt for i in range(3))
    position = tuple(position[i] + velocity[i] * dt for i in range(3))
    spin_rate = _matvec(turn_inverse, torque)
    omega = tuple(omega[i] + spin_rate[i] * dt for i in range(3))
    orientation, omega = advance_orientation(orientation, omega, inverse_body_inertia,
                                             dt=dt, body_inertia=body_inertia)
    return position, orientation, velocity, omega


def advance_orientation(orientation, omega, inverse_body_inertia, *, dt, body_inertia=None):
    """Turn one pose by its world angular velocity for ``dt``: (orientation, omega).

    The one writer of a rigid pose's quaternion. ``rigid_force_step`` ends
    with it, and the fountain law's pose variant (``fountain3d.make_law(...,
    pose=True)``) calls it after its own integrator has updated ``omega`` from
    the summed contact torques.
    """
    qx, qy, qz, qw = orientation
    wx, wy, wz = omega
    derivative = (wx*qw + wy*qz - wz*qy,
                  wy*qw + wz*qx - wx*qz,
                  wz*qw + wx*qy - wy*qx,
                  -wx*qx - wy*qy - wz*qz)
    orientation = tuple(orientation[i] + 0.5 * dt * derivative[i] for i in range(4))
    length = (sum(component * component for component in orientation) + 1.0e-30).sqrt()
    orientation = tuple(component / length for component in orientation)
    if body_inertia is not None:
        # Contacts changed world angular momentum using the old orientation.
        # Retain that momentum as the body frame rotates, rather than holding
        # world omega fixed for a subject with unequal principal moments.
        world_inertia=_world_inverse_inertia((qx,qy,qz,qw),body_inertia)
        momentum=_matvec(world_inertia,omega)
        omega=_matvec(_world_inverse_inertia(orientation,inverse_body_inertia),momentum)
    return orientation, omega
