"""Rigid contact lever arms change spin without deforming the hull.

Studio's rigid step is on the force route: every contact writes a force at its lever arm through the fountain's contact law
(``fountain3d.point_contact``), the forces sum, and the integrator integrates them (``rigid_force_step``)."""

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]

from src.common.tensors import AbstractTensor as T
from src.common.tensors import numpy_backend  # noqa: F401
from meowdoku import fountain3d as F
from meowdoku.studio_mesh_environment import STUDIO_CONTACT
from meowdoku.studio_rigid_dynamics import CONTACT_NAMES, CONTACT_SCALE_NAMES, rigid_force_step, hull_plane_contacts


def test_rigid_program_uses_studio_builder_with_batched_authoritative_pose():
    from meowdoku.studio_rigid_dynamics import RigidContactProgram
    from meowdoku import studio_physics_build as build
    law = RigidContactProgram(4)
    assert set(CONTACT_NAMES) <= set(law.constant_names) and set(CONTACT_SCALE_NAMES) <= set(CONTACT_NAMES)
    product, program, outputs, ids = build.passes(law, pad=2, active=2, dt=1/720)
    assert product.complete
    assert len(outputs) == 13
    for name in ("qx", "qy", "qz", "qw", "inverse_mass", "inverse_inertia_12", "contact_0_x", "contact_frequency", "contact_slip_speed"):
        assert ids[name] in product.feed_slots
    assert len(product.output_slots) >= 13
    assert build.law_contract(law)["state_names"] == law.state_names


def test_studio_supplies_every_scaling_constant_of_the_contact_law():
    """No scaling constant of the contact law is left to the fountain's built-in value on Studio's route: each is a named uniform."""
    assert set(F.ContactScales._fields) == {"vref", "wref", "hertz_ref", "coh_range", "friction_share", "gravity"}
    assert len(CONTACT_SCALE_NAMES) == len(F.ContactScales._fields)
    assert set(CONTACT_SCALE_NAMES) | {"contact_hertz", "contact_cohesion"} == set(STUDIO_CONTACT)
    assert all(type(value) is float and np.isfinite(value) for value in STUDIO_CONTACT.values())
    assert all(STUDIO_CONTACT[name] > 0 for name in CONTACT_SCALE_NAMES)


def _tensor(value):
    return T.get_tensor(np.asarray([value], dtype=np.float32))


def _contact_law(frequency, *, rolling=0.0, radius=.5, physics_scale=1.0, tensor=None):
    """Studio's contact columns for ``rigid_force_step``: its spring, its body radius, every scaling constant, the physics scale."""
    tensor = tensor or _tensor
    return dict(contact_frequency=tensor(frequency), rolling_resistance=tensor(rolling), contact_radius=tensor(radius),
                hertz=tensor(STUDIO_CONTACT["contact_hertz"]), cohesion=tensor(STUDIO_CONTACT["contact_cohesion"]),
                scales=F.ContactScales(*(tensor(STUDIO_CONTACT[name]) for name in CONTACT_SCALE_NAMES)),
                physics_scale=tensor(physics_scale))


def test_the_optional_physics_scale_stages_a_world_that_many_times_larger():
    """A cube dropped with physics scale 3 moves, in Studio's coordinates, exactly as a cube three times the size does in its own
    (unscaled) world, divided by three: the same orientations and spins, a third of the positions and speeds."""
    f64 = lambda value: T.get_tensor(np.asarray([value], dtype=np.float64))
    scale = 3.0

    def drop(size, physics_scale, steps=90):
        vertices = tuple(tuple(map(f64, p)) for p in [(x, y, z) for x in (-size, size) for y in (-size, size) for z in (-size, size)])
        p = tuple(map(f64, (0, 2.2 * size, 0))); q = tuple(map(f64, (0, 0, np.sin(.3), np.cos(.3))))
        v = tuple(map(f64, (3 * size, 0, 0))); w = tuple(map(f64, (0, 0, 0)))
        inverse = tuple(tuple(f64(1.5 / size ** 2 if i == j else 0) for j in range(3)) for i in range(3))      # unit mass: I = m (2 size)^2 / 6
        for _ in range(steps):
            contacts = hull_plane_contacts(p, q, vertices, tuple(map(f64, (0, 1, 0))), f64(0), margin=1e-3 * size)
            p, q, v, w = rigid_force_step(p, q, v, w, f64(1), inverse, contacts, dt=1/720, gravity=(0, -9.81, 0),
                friction=f64(.6), restitution=f64(.1),
                **_contact_law(300.0, radius=size * 3 ** .5, physics_scale=physics_scale, tensor=f64))
        return tuple(np.array([c.data.item() for c in vector]) for vector in (p, q, v, w))

    staged, large = drop(.01, scale), drop(.01 * scale, 1.0)
    assert np.linalg.norm(staged[3]) > 1                                             # it has struck the floor and is turning
    np.testing.assert_allclose(staged[0] * scale, large[0], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(staged[1], large[1], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(staged[2] * scale, large[2], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(staged[3], large[3], rtol=1e-9, atol=1e-12)
    unscaled = drop(.01, 1.0)
    assert abs(unscaled[0][1] - staged[0][1]) > 1e-4                                 # and the scale does change the motion


def _values(result):
    return tuple(tuple(float(np.asarray(component.data).item()) for component in vector) for vector in result)


def _step(point, *, friction=0.0):
    """One step of a unit body at rest whose contact point (COM-relative) is 1 mm into a floor."""
    p = tuple(map(_tensor, (0.0, .5, 0.0)))
    q = tuple(map(_tensor, (0.0, 0.0, 0.0, 1.0)))
    v = tuple(map(_tensor, (0.0, 0.0, 0.0)))
    w = tuple(map(_tensor, (0.0, 0.0, 0.0)))
    inertia = tuple(tuple(_tensor(float(i == j)) for j in range(3)) for i in range(3))
    contacts = ((tuple(map(_tensor, point)), tuple(map(_tensor, (0.0, 1.0, 0.0))), _tensor(0.001), _tensor(1.0)),)
    return _values(rigid_force_step(p, q, v, w, _tensor(1.0), inertia, contacts, dt=.001, gravity=(0, 0, 0),
                                    friction=_tensor(friction), restitution=_tensor(.5), contact_points_relative=True,
                                    **_contact_law(100.0)))


def test_centered_contact_pushes_without_torque():
    position, q, velocity, omega = _step((0.0, 0.0, 0.0))
    np.testing.assert_allclose(velocity[1], 100.0 ** 2 * .001 * .001, rtol=1e-5)     # omega^2 m x overlap x dt: one wall's spring
    np.testing.assert_allclose(omega, (0, 0, 0), atol=1e-9)
    np.testing.assert_allclose(np.linalg.norm(q), 1.0, atol=1e-6)


def test_offset_contact_turns_the_body_and_its_spring_is_the_points_effective_mass():
    _, _, centered, _ = _step((0.0, 0.0, 0.0))
    _, _, velocity, omega = _step((.25, 0.0, 0.0))
    assert omega[2] > 0                                                              # the normal force at a lever arm is a torque
    # 1/m_eff = 1/m + (arm x n) . I^-1 (arm x n) = 1 + .25^2: the point's spring is that much softer than the centre's
    np.testing.assert_allclose(velocity[1], centered[1] / (1 + .25 ** 2), rtol=1e-5)
    np.testing.assert_allclose(omega[2], .25 * velocity[1], rtol=1e-5)               # torque = arm x force, unit inertia


def test_studio_contact_frequency_and_rolling_resistance_affect_the_law():
    p=tuple(map(_tensor,(0,.5,0)));q=tuple(map(_tensor,(0,0,0,1)))
    v=tuple(map(_tensor,(0,0,0)));w=tuple(map(_tensor,(2,0,0)))                      # rolling about x on a floor whose normal is y
    inertia=tuple(tuple(_tensor(float(i==j)) for j in range(3)) for i in range(3))
    contacts=((tuple(map(_tensor,(0,0,0))),tuple(map(_tensor,(0,1,0))),_tensor(.001),_tensor(1)),)
    def step(frequency,rolling):
        return rigid_force_step(p,q,v,w,_tensor(1),inertia,contacts,dt=.001,gravity=(0,-9.81,0),
            friction=_tensor(0),restitution=_tensor(.1),contact_points_relative=True,**_contact_law(frequency,rolling=rolling))
    soft,stiff=step(50,0),step(500,0)
    assert stiff[2][1].data.item()>soft[2][1].data.item()
    resisted=step(500,.5)
    assert 0<resisted[3][0].data.item()<stiff[3][0].data.item()


def test_the_contact_frequency_is_held_to_the_explicit_steps_bound():
    p=tuple(map(_tensor,(0,.5,0)));q=tuple(map(_tensor,(0,0,0,1)));still=tuple(map(_tensor,(0,0,0)))
    inertia=tuple(tuple(_tensor(float(i==j)) for j in range(3)) for i in range(3))
    contacts=((still,tuple(map(_tensor,(0,1,0))),_tensor(.001),_tensor(1)),)
    def push(frequency):
        return rigid_force_step(p,q,still,still,_tensor(1),inertia,contacts,dt=1/720,gravity=(0,0,0),friction=_tensor(0),
            restitution=_tensor(.1),contact_points_relative=True,**_contact_law(frequency))[2][1].data.item()
    bound=F.OMEGA_MAX*F.DT*720
    np.testing.assert_allclose(push(10*bound),push(bound),rtol=1e-6)
    assert push(bound)>push(.5*bound)


def test_unequal_inertia_carries_world_angular_momentum_through_rotation():
    from meowdoku.studio_rigid_dynamics import _rotation
    p=tuple(map(_tensor,(0,0,0)));q=tuple(map(_tensor,(0,0,0,1)))
    v=p;w=tuple(map(_tensor,(1,2,3)))
    body=np.diag([2.,3.,4.])
    inv=tuple(tuple(_tensor(value) for value in row) for row in np.linalg.inv(body))
    contacts=((p,p,_tensor(0),_tensor(0)),)
    _,qn,_,wn=rigid_force_step(p,q,v,w,_tensor(1),inv,contacts,dt=.001,gravity=(0,0,0),
        friction=_tensor(0),restitution=_tensor(.5),body_inertia=body.tolist(),**_contact_law(100.0))
    rotation=np.array([[c.data.item() for c in row] for row in _rotation(qn)])
    observed=rotation@body@rotation.T@np.array([c.data.item() for c in wn])
    np.testing.assert_allclose(observed,body@np.array([1.,2.,3.]),rtol=2e-6,atol=1e-6)


def test_cube_tumbles_and_settles_on_its_face_without_deforming():
    """The cube, drop and tolerances the sequential-impulse step was held to; the response is now forces through the contact law.
    Its energy (kinetic + rotational + weight x height) never rises above its start."""
    vertices = tuple(tuple(map(_tensor, p)) for p in
                     [(x, y, z) for x in (-.01, .01) for y in (-.01, .01) for z in (-.01, .01)])
    p = tuple(map(_tensor, (0, .035, 0)))
    q = tuple(map(_tensor, (0, 0, np.sin(.3), np.cos(.3))))
    v = tuple(map(_tensor, (.03, 0, 0)))
    w = tuple(map(_tensor, (0, 0, 0)))
    inertia = tuple(tuple(_tensor(15000.0 if i == j else 0) for j in range(3)) for i in range(3))
    frequency = 300.0                                                                # rest depth g / omega^2 = 0.11 mm

    def energy():
        linear, spin = (np.array([c.data.item() for c in vector]) for vector in (v, w))
        return .5 * linear @ linear + .5 * spin @ spin / 15000.0 + 9.81 * p[1].data.item()

    start, peak_spin, peak_energy = energy(), 0, 0
    for _ in range(720):
        contacts = hull_plane_contacts(p, q, vertices, tuple(map(_tensor, (0, 1, 0))), _tensor(0))
        p, q, v, w = rigid_force_step(p, q, v, w, _tensor(1), inertia, contacts,
            dt=1/720, gravity=(0, -9.81, 0), friction=_tensor(.6), restitution=_tensor(.1),
            **_contact_law(frequency, radius=.01 * 3 ** .5))
        peak_spin = max(peak_spin, abs(float(w[2].data.item())))
        peak_energy = max(peak_energy, energy())
    assert peak_spin > 1, "off-centre impact must rotate the actual rigid hull"
    assert abs(float(p[1].data.item()) - .01) < .0002
    np.testing.assert_allclose(.01 - float(p[1].data.item()), 9.81 / frequency ** 2, rtol=1e-2)   # four corners carry it as ONE wall
    assert np.linalg.norm([c.data.item() for c in v]) < 1e-6
    assert np.linalg.norm([c.data.item() for c in w]) < 1e-6
    assert peak_energy <= start * (1 + 1e-6)


def test_face_contacts_span_the_cube_footprint():
    vertices = tuple(tuple(map(_tensor, p)) for p in
                     [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    contacts = hull_plane_contacts(tuple(map(_tensor, (0, 1, 0))), tuple(map(_tensor, (0, 0, 0, 1))),
                                  vertices, tuple(map(_tensor, (0, 1, 0))), _tensor(0))
    points = {tuple(float(c.data.item()) for c in point) for point, _, _, active in contacts if active.data.item()}
    assert points == {(x, 0, z) for x in (-1, 1) for z in (-1, 1)}


def _traced_contact_law(scalar):
    """The contact columns as traced scalar inputs, in ``CONTACT_NAMES`` order."""
    from meowdoku.studio_rigid_dynamics import contact_arguments
    return contact_arguments({name: scalar() for name in CONTACT_NAMES})


def test_contact_forces_lower_through_turing_to_webgpu():
    from src.common.tensors.accelerator_backends.ssa_backend import SSATensorOperations, SSATensorProgram
    from src.compiler import ssa_webgpu_backend as webgpu
    from src.compiler.work_contract import PRESETS, scoped_work_contract
    from meowdoku.fountain3d_build import WGSL_CONTRACT

    with scoped_work_contract(PRESETS[WGSL_CONTRACT]):
        program = SSATensorProgram("studio_rigid_contact")
        scalar = lambda: SSATensorOperations.input(program, ())
        position = tuple(scalar() for _ in range(3))
        orientation = tuple(scalar() for _ in range(4))
        velocity = tuple(scalar() for _ in range(3))
        omega = tuple(scalar() for _ in range(3))
        inverse_mass = scalar()
        inverse_inertia = tuple(tuple(scalar() for _ in range(3)) for _ in range(3))
        friction, restitution = scalar(), scalar()
        contact_law = _traced_contact_law(scalar)
        with program.activate():
            zero = position[0] * 0.0
            vertices = tuple(tuple(zero + c for c in p) for p in
                             [(x, y, z) for x in (-.01, .01) for y in (-.01, .01) for z in (-.01, .01)])
            contacts = hull_plane_contacts(position, orientation, vertices, (zero, zero + 1, zero), zero)
            result = rigid_force_step(position, orientation, velocity, omega,
                                      inverse_mass, inverse_inertia, contacts,
                                      dt=1/360, gravity=(0, -9.81, 0),
                                      friction=friction, restitution=restitution, **contact_law)
        outputs = [value.data.value for group in result for value in group]
        product = webgpu.emit_tensor_program_passes(program.module, "studio_rigid_contact", outputs, count=1)
    assert product.complete, [shortfall.format() for shortfall in product.shortfalls]
    assert product.entries and "@compute" in product.source


def test_native_webgpu_cube_settles_on_finite_triangle_and_misses_its_edge():
    import pytest
    pytest.importorskip('wgpu')
    from src.common.tensors.accelerator_backends.ssa_backend import SSATensorOperations, SSATensorProgram
    from src.compiler import ssa_webgpu_backend as webgpu
    from src.compiler.work_contract import PRESETS, scoped_work_contract
    from meowdoku.fountain3d_build import WGSL_CONTRACT
    from meowdoku.studio_rigid_dynamics import _rotation, _matvec
    from meowdoku.studio_rigid_collision import convex_triangle_contacts
    from tests.test_meowdoku_studio_rigid_collision import VERTICES, FACES, EDGES
    from tests.webgpu_execution import execute_tensor_product

    with scoped_work_contract(PRESETS[WGSL_CONTRACT]):
        program = SSATensorProgram('rigid_finite_surface')
        state = [SSATensorOperations.input(program, (2,)) for _ in range(13)]
        p, q, v, w = state[:3], state[3:7], state[7:10], state[10:13]
        with program.activate():
            zero = p[0]*0
            rotation = _rotation(q)
            vertices = []
            for vertex in VERTICES:
                offset = _matvec(rotation, tuple(zero+c*.01 for c in vertex))
                vertices.append(tuple(p[k]+offset[k] for k in range(3)))
            triangle = tuple(tuple(zero+c for c in point) for point in
                             ((-.2,0,-.2),(.2,0,-.2),(0,0,.2)))
            contacts = convex_triangle_contacts(vertices, FACES, EDGES, triangle)
            inverse = tuple(tuple(zero+(15000 if i==j else 0) for j in range(3)) for i in range(3))
            contact_law = dict(contact_frequency=zero+300, rolling_resistance=zero, contact_radius=zero+.01*3**.5,
                hertz=zero+STUDIO_CONTACT["contact_hertz"], cohesion=zero+STUDIO_CONTACT["contact_cohesion"],
                scales=F.ContactScales(*(zero+STUDIO_CONTACT[name] for name in CONTACT_SCALE_NAMES)),physics_scale=zero+1)
            result = rigid_force_step(p,q,v,w,zero+1,inverse,contacts,dt=1/720,
                gravity=(0,-9.81,0),friction=zero+.6,restitution=zero+.1,**contact_law)
        outputs = [c.data.value for row in result for c in row]
        product = webgpu.emit_tensor_program_passes(program.module, 'rigid_finite_surface', outputs, count=2)
    assert product.complete, product.shortfalls
    initial = [0,.035,0,0,0,np.sin(.3),np.cos(.3),.03,0,0,0,0,0]
    values = [[x,x] for x in initial]
    values[0][1] = .5  # Beyond the finite source triangle, so no phantom floor.
    feeds = [c.data.value.id for c in state]
    output_ids = [c.id for c in outputs]
    final = np.asarray(execute_tensor_product(product,feeds,output_ids,values,steps=720,
                        feedback=zip(output_ids,feeds)))
    assert abs(final[1,0]-.01)<.0002
    assert np.linalg.norm(final[7:10,0])<.01
    assert np.linalg.norm(final[10:13,0])<.1
    assert abs(final[5,0]-initial[5])>.05, 'off-centre contact must rotate the hull'
    np.testing.assert_allclose(np.linalg.norm(final[3:7],axis=0),1,atol=2e-6)
    assert final[1,1]<-4, 'finite triangle must not become an infinite floor'
