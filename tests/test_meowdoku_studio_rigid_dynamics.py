"""Rigid contact lever arms change spin without deforming the hull."""

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]

from src.common.tensors import AbstractTensor as T
from src.common.tensors import numpy_backend  # noqa: F401
from meowdoku.studio_rigid_dynamics import rigid_contact_step, hull_plane_contacts


def test_rigid_program_uses_studio_builder_with_batched_authoritative_pose():
    from meowdoku.studio_rigid_dynamics import RigidContactProgram
    from meowdoku import studio_physics_build as build
    law = RigidContactProgram(4, iterations=2)
    product, program, outputs, ids = build.passes(law, pad=2, active=2, dt=1/720)
    assert product.complete
    assert len(outputs) == 13
    for name in ("qx", "qy", "qz", "qw", "inverse_mass", "inverse_inertia_12", "contact_0_x"):
        assert ids[name] in product.feed_slots
    assert len(product.output_slots) >= 13
    assert build.law_contract(law)["state_names"] == law.state_names


def _tensor(value):
    return T.get_tensor(np.asarray([value], dtype=np.float32))


def _step(point, *, friction=0.0):
    p = tuple(map(_tensor, (0.0, .5, 0.0)))
    q = tuple(map(_tensor, (0.0, 0.0, 0.0, 1.0)))
    v = tuple(map(_tensor, (0.0, -1.0, 0.0)))
    w = tuple(map(_tensor, (0.0, 0.0, 0.0)))
    inertia = tuple(tuple(_tensor(float(i == j)) for j in range(3)) for i in range(3))
    contacts = ((tuple(map(_tensor, point)), tuple(map(_tensor, (0.0, 1.0, 0.0))),
                 _tensor(0.0), _tensor(1.0)),)
    result = rigid_contact_step(p, q, v, w, _tensor(1.0), inertia, contacts,
                                dt=.01, gravity=(0, 0, 0), friction=_tensor(friction),
                                restitution=_tensor(.5))
    return tuple(tuple(float(np.asarray(component.data).item()) for component in vector)
                 for vector in result)


def test_centered_contact_bounces_without_torque():
    position, q, velocity, omega = _step((0.0, 0.0, 0.0))
    assert velocity[1] > .4
    np.testing.assert_allclose(omega, (0, 0, 0), atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(q), 1.0, atol=1e-6)


def test_offset_contact_transfers_normal_impulse_into_rotation():
    _, _, velocity, omega = _step((.25, 0.0, 0.0))
    assert velocity[1] > -1
    assert omega[2] > .1


def test_studio_contact_frequency_and_rolling_resistance_affect_the_law():
    p=tuple(map(_tensor,(0,.5,0)));q=tuple(map(_tensor,(0,0,0,1)))
    v=tuple(map(_tensor,(0,0,0)));w=tuple(map(_tensor,(0,2,0)))
    inertia=tuple(tuple(_tensor(float(i==j)) for j in range(3)) for i in range(3))
    contacts=((tuple(map(_tensor,(0,0,0))),tuple(map(_tensor,(0,1,0))),_tensor(.001),_tensor(1)),)
    def step(frequency,rolling):
        return rigid_contact_step(p,q,v,w,_tensor(1),inertia,contacts,dt=.001,gravity=(0,-9.81,0),
            friction=_tensor(0),restitution=_tensor(.1),contact_frequency=_tensor(frequency),
            rolling_resistance=_tensor(rolling),contact_radius=_tensor(.5))
    soft,stiff=step(50,0),step(500,0)
    assert stiff[2][1].data.item()>soft[2][1].data.item()
    resisted=step(500,.5)
    assert 0<resisted[3][1].data.item()<stiff[3][1].data.item()


def test_unequal_inertia_carries_world_angular_momentum_through_rotation():
    from meowdoku.studio_rigid_dynamics import _rotation
    p=tuple(map(_tensor,(0,0,0)));q=tuple(map(_tensor,(0,0,0,1)))
    v=p;w=tuple(map(_tensor,(1,2,3)))
    body=np.diag([2.,3.,4.])
    inv=tuple(tuple(_tensor(value) for value in row) for row in np.linalg.inv(body))
    contacts=((p,p,_tensor(0),_tensor(0)),)
    _,qn,_,wn=rigid_contact_step(p,q,v,w,_tensor(1),inv,contacts,dt=.001,gravity=(0,0,0),
        friction=_tensor(0),restitution=_tensor(0),body_inertia=body.tolist())
    rotation=np.array([[c.data.item() for c in row] for row in _rotation(qn)])
    observed=rotation@body@rotation.T@np.array([c.data.item() for c in wn])
    np.testing.assert_allclose(observed,body@np.array([1.,2.,3.]),rtol=2e-6,atol=1e-6)


def test_cube_tumbles_and_settles_on_its_face_without_deforming():
    vertices = tuple(tuple(map(_tensor, p)) for p in
                     [(x, y, z) for x in (-.01, .01) for y in (-.01, .01) for z in (-.01, .01)])
    p = tuple(map(_tensor, (0, .035, 0)))
    q = tuple(map(_tensor, (0, 0, np.sin(.3), np.cos(.3))))
    v = tuple(map(_tensor, (.03, 0, 0)))
    w = tuple(map(_tensor, (0, 0, 0)))
    inertia = tuple(tuple(_tensor(15000.0 if i == j else 0) for j in range(3)) for i in range(3))
    peak_spin = 0
    for _ in range(720):
        contacts = hull_plane_contacts(p, q, vertices, tuple(map(_tensor, (0, 1, 0))), _tensor(0))
        p, q, v, w = rigid_contact_step(p, q, v, w, _tensor(1), inertia, contacts,
            dt=1/720, gravity=(0, -9.81, 0), friction=_tensor(.6), restitution=_tensor(.1), iterations=8)
        peak_spin = max(peak_spin, abs(float(w[2].data.item())))
    assert peak_spin > 1, "off-centre impact must rotate the actual rigid hull"
    assert abs(float(p[1].data.item()) - .01) < .0002
    assert np.linalg.norm([c.data.item() for c in v]) < .01
    assert np.linalg.norm([c.data.item() for c in w]) < .1


def test_face_contacts_span_the_cube_footprint():
    vertices = tuple(tuple(map(_tensor, p)) for p in
                     [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    contacts = hull_plane_contacts(tuple(map(_tensor, (0, 1, 0))), tuple(map(_tensor, (0, 0, 0, 1))),
                                  vertices, tuple(map(_tensor, (0, 1, 0))), _tensor(0))
    points = {tuple(float(c.data.item()) for c in point) for point, _, _, active in contacts if active.data.item()}
    assert points == {(x, 0, z) for x in (-1, 1) for z in (-1, 1)}


def test_contact_impulse_lowers_through_turing_to_webgpu():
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
        with program.activate():
            zero = position[0] * 0.0
            vertices = tuple(tuple(zero + c for c in p) for p in
                             [(x, y, z) for x in (-.01, .01) for y in (-.01, .01) for z in (-.01, .01)])
            contacts = hull_plane_contacts(position, orientation, vertices, (zero, zero + 1, zero), zero)
            result = rigid_contact_step(position, orientation, velocity, omega,
                                        inverse_mass, inverse_inertia, contacts,
                                        dt=1/360, gravity=(0, -9.81, 0),
                                        friction=friction, restitution=restitution, iterations=2)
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
            result = rigid_contact_step(p,q,v,w,zero+1,inverse,contacts,dt=1/720,
                gravity=(0,-9.81,0),friction=zero+.6,restitution=zero+.1,iterations=8)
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
