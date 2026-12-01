"""Rigid-body contact law shared by Studio subjects and fountain grains.

The caller supplies contact points on the authored hull and their scene normals.
This law advances one pose per body.  It never advances hull vertices separately:
each point's lever arm contributes to the same linear/angular impulse solve.
All arithmetic below is AbstractTensor arithmetic and can be lowered by Turing.
"""

from __future__ import annotations

from src.common.tensors import AbstractTensor


class RigidContactProgram:
    """Batched rigid solve stage using the Studio compiler's named-column ABI.

    Contact columns must be refreshed by the collision stage at each physics
    step. The body pose and all material/mass columns are owned by the caller's
    Studio capture; this stage provides no replacement scene or mass model.
    """
    state_names = ("x", "y", "z", "qx", "qy", "qz", "qw",
                   "vx", "vy", "vz", "wx", "wy", "wz")
    constant_names = ("inverse_mass",) + tuple(f"inverse_inertia_{i}{j}" for i in range(3) for j in range(3)) + ("friction", "restitution")
    uniform_names = ("grav_x", "grav_y", "grav_z")
    runtime_input_names = uniform_names
    iota_names = ()
    diagnostic_names = ()
    output_names = tuple(f"{name}_next" for name in state_names)

    def __init__(self, contact_count=4, *, iterations=4):
        if type(contact_count) is not int or not 1 <= contact_count <= 8:
            raise ValueError("rigid solve requires 1..8 manifold slots")
        self.contact_count = contact_count
        self.iterations = iterations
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
            result = rigid_contact_step(tuple(a[k] for k in ("x", "y", "z")),
                tuple(a[k] for k in ("qx", "qy", "qz", "qw")),
                tuple(a[k] for k in ("vx", "vy", "vz")), tuple(a[k] for k in ("wx", "wy", "wz")),
                a["inverse_mass"], tuple(tuple(a[f"inverse_inertia_{i}{j}"] for j in range(3)) for i in range(3)),
                contacts, dt=dt, gravity=tuple(a[k] for k in self.uniform_names),
                friction=a["friction"], restitution=a["restitution"], iterations=self.iterations)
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


def rigid_contact_step(position, orientation, velocity, omega, inverse_mass,
                       inverse_body_inertia, contacts, *, dt, gravity, friction,
                       restitution, iterations=4, contact_frequency=None,
                       rolling_resistance=0.0, contact_radius=None, body_inertia=None,
                       contact_points_relative=False):
    """Sequential impulses for one rigid body against a fixed contact manifold.

    Each contact is ``(point, normal, penetration, active)``, with scalar
    AbstractTensor coordinates and a normal pointing into the moving body.
    Contact generation may be batched separately; this small ordered manifold
    solves without a cross-lane reduction or one particle per hull vertex.
    ``contact_points_relative`` accepts world-oriented COM-relative points,
    avoiding cancellation when millimetre contacts sit metres from the origin.
    """
    if not 0 < dt <= 1.0 or not 1 <= iterations <= 32 or not 1 <= len(contacts) <= 8:
        raise ValueError("rigid step needs a bounded timestep and contact manifold")
    inverse_inertia = _world_inverse_inertia(orientation, inverse_body_inertia)
    velocity = tuple(velocity[i] + gravity[i] * dt for i in range(3))
    prepared = []
    for point, normal, penetration, active in contacts:
        arm = point if contact_points_relative else tuple(point[i] - position[i] for i in range(3))
        normal_arm = _cross(arm, normal)
        normal_mass = (inverse_mass + _dot(normal, _cross(
            _matvec(inverse_inertia, normal_arm), arm))).clamp(1.0e-15, 1.0e30)
        zero = penetration * 0.0
        bias = (penetration.clamp(0.0, 0.02) * (0.15 / dt)).clamp(0.0, 2.0)
        compliance=zero
        if contact_frequency is not None:
            # Implicit spring/dashpot contact. Studio's omega is in rad/s;
            # K is inverse effective mass at this particular lever arm.
            log_e=restitution.clamp(1e-6,1.0).log()
            damping=-log_e/(log_e*log_e+9.869604401089358).sqrt()
            frequency=contact_frequency.clamp(1e-6,1e12)
            denominator=frequency*(2.0*damping+dt*frequency)
            compliance=normal_mass/(dt*denominator)
            bias=(penetration.clamp(0.0,0.02)*frequency*frequency/denominator).clamp(0.0,2.0)
        contact_velocity = tuple(velocity[i] + _cross(omega, arm)[i] for i in range(3))
        initial_closing = _dot(contact_velocity, normal)
        bounce = AbstractTensor.where(initial_closing < -0.2, -restitution * initial_closing, zero)
        if contact_frequency is not None:bounce=zero
        prepared.append((arm, normal, active, normal_mass+compliance, bias + bounce, zero,compliance))
    normal_impulses = [row[5] for row in prepared]
    tangent_impulses = [(row[5], row[5], row[5]) for row in prepared]
    for _ in range(iterations):
        for slot, (arm, normal, active, normal_mass, target, zero,compliance) in enumerate(prepared):
            contact_velocity = tuple(velocity[i] + _cross(omega, arm)[i] for i in range(3))
            closing = _dot(contact_velocity, normal)
            proposed = (target - closing - compliance*normal_impulses[slot]) / normal_mass
            new_normal = (normal_impulses[slot] + proposed * active).clamp(0.0, 1.0e30)
            delta_normal = new_normal - normal_impulses[slot]
            normal_impulses[slot] = new_normal
            impulse = tuple(delta_normal * normal[i] for i in range(3))
            velocity = tuple(velocity[i] + impulse[i] * inverse_mass for i in range(3))
            angular = _matvec(inverse_inertia, _cross(arm, impulse))
            omega = tuple(omega[i] + angular[i] for i in range(3))

            contact_velocity = tuple(velocity[i] + _cross(omega, arm)[i] for i in range(3))
            normal_speed = _dot(contact_velocity, normal)
            slip = tuple(contact_velocity[i] - normal_speed * normal[i] for i in range(3))
            speed = (_dot(slip, slip) + 1.0e-30).sqrt()
            tangent = tuple(-slip[i] / speed for i in range(3))
            tangent_arm = _cross(arm, tangent)
            tangent_mass = (inverse_mass + _dot(tangent, _cross(
                _matvec(inverse_inertia, tangent_arm), arm))).clamp(1.0e-15, 1.0e30)
            trial = speed / tangent_mass
            # A manifold slot is a resident tuple row in the source compiler.
            # Its three vector columns are fixed; only the contact slot is a
            # dynamic index. Keep those column identities explicit.
            previous = tangent_impulses[slot]
            candidate = (previous[0] + trial * tangent[0],
                         previous[1] + trial * tangent[1],
                         previous[2] + trial * tangent[2])
            candidate_length = (_dot(candidate, candidate) + 1.0e-30).sqrt()
            limit = friction * new_normal
            scale = (limit / candidate_length).clamp(0.0, 1.0)
            accepted = tuple(candidate[i] * scale * active for i in range(3))
            tangent_impulse = (accepted[0] - previous[0],
                               accepted[1] - previous[1],
                               accepted[2] - previous[2])
            tangent_impulses[slot] = accepted
            velocity = tuple(velocity[i] + tangent_impulse[i] * inverse_mass for i in range(3))
            angular = _matvec(inverse_inertia, _cross(arm, tangent_impulse))
            omega = tuple(omega[i] + angular[i] for i in range(3))

    if contact_radius is not None:
        speed=(_dot(omega,omega)+1e-30).sqrt()
        axis=tuple(component/speed for component in omega)
        inverse_response=_dot(axis,_matvec(inverse_inertia,axis)).clamp(1e-15,1e30)
        stop=speed/inverse_response
        limit=rolling_resistance*contact_radius*sum(normal_impulses)
        amount=AbstractTensor.where(limit<stop,limit,stop)
        angular=_matvec(inverse_inertia,tuple(-amount*component for component in axis))
        omega=tuple(omega[i]+angular[i] for i in range(3))
    position = tuple(position[i] + velocity[i] * dt for i in range(3))
    orientation, omega = advance_orientation(orientation, omega, inverse_body_inertia,
                                             dt=dt, body_inertia=body_inertia)
    return position, orientation, velocity, omega


def advance_orientation(orientation, omega, inverse_body_inertia, *, dt, body_inertia=None):
    """Turn one pose by its world angular velocity for ``dt``: (orientation, omega).

    The one writer of a rigid pose's quaternion. ``rigid_contact_step`` ends
    with it, and the fountain law's pose variant (``fountain3d.make_law(...,
    pose=True)``) calls it after its own integrator has updated ``omega`` from
    the summed contact torques. The operations and their order are the ones
    ``rigid_contact_step`` held inline, so a traced Studio law is unchanged.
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
