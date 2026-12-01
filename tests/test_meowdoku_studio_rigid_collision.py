"""Finite scene triangles do not become phantom infinite floors."""
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'examples')]
from src.common.tensors import AbstractTensor as T
from src.common.tensors import numpy_backend  # noqa
from meowdoku.studio_rigid_collision import convex_triangle_sat, convex_triangle_contacts

VERTICES=((-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1))
FACES=((0,1,2),(4,7,6),(0,4,5),(3,2,6),(0,3,7),(1,5,6))
EDGES=((0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7))


def test_convex_feature_reduction_preserves_exact_faces_and_real_ridges():
    from scipy.spatial import ConvexHull
    from meowdoku.studio_rigid_collision import convex_contact_features
    points=np.asarray(VERTICES,np.float32)
    triangles=ConvexHull(points).simplices.tolist()
    faces,edges=convex_contact_features(points,triangles)
    assert len(triangles)==12 and len(faces)==6 and len(edges)==12
    assert set(edges)=={tuple(sorted(edge)) for edge in EDGES}
    # A one-ULP fold is a real feature. No angle/tolerance threshold may
    # silently flatten it to make a detailed hull cheaper to compile.
    points[6,1]=np.nextafter(points[6,1],np.float32(np.inf))
    folded=ConvexHull(points).simplices.tolist()
    fold_faces,fold_edges=convex_contact_features(points,folded)
    assert len(fold_faces)>6 and len(fold_edges)>12


def test_reduced_hull_keeps_finite_triangle_sat_and_contact_footprints():
    from scipy.spatial import ConvexHull
    from meowdoku.studio_rigid_collision import convex_contact_features
    faces,edges=convex_contact_features(VERTICES,ConvexHull(VERTICES).simplices.tolist())
    triangles=np.asarray([[[-4,.9,-4],[4,.9,-4],[0,.9,4]],
                          [[2,.9,2],[3,.9,2],[2,.9,3]],
                          [[-.2,.9,-.2],[.2,.9,-.2],[0,.9,.2]],
                          [[2.2,0,0],[0,2.2,0],[2.2,2.2,0]]],np.float32)
    vertices=tuple(tuple(T.get_tensor(np.full(4,x,np.float32)) for x in p) for p in VERTICES)
    triangle=tuple(tuple(T.get_tensor(triangles[:,i,k]) for k in range(3)) for i in range(3))
    hit,_,_=convex_triangle_sat(vertices,faces,edges,triangle)
    np.testing.assert_array_equal(hit.data,[True,False,True,False])
    contacts=convex_triangle_contacts(vertices,faces,edges,triangle)
    active=np.asarray([row[3].data for row in contacts])
    np.testing.assert_array_equal(active.sum(axis=0),[4,0,3,0])
    for point,normal,depth,on in contacts:
        for lane in (0,2):
            if on.data[lane]:
                assert abs(point[1].data[lane]-1)<1e-6
                assert abs(depth.data[lane]-.1)<1e-6


def _contacts(triangle):
    tensor=lambda p:tuple(T.get_tensor(np.asarray([v],dtype=np.float32)) for v in p)
    result=convex_triangle_contacts(tuple(map(tensor,VERTICES)),FACES,EDGES,tuple(map(tensor,triangle)),tolerance=1e-5)
    return [(tuple(float(v.data[0]) for v in point),float(depth.data[0]))
            for point,normal,depth,active in result if active.data[0]]


def test_face_manifold_preserves_square_support_and_no_duplicate_impulses():
    contacts=_contacts(((-4,.9,-4),(4,.9,-4),(0,.9,4)))
    assert len(contacts)==4
    assert {tuple(round(c,5) for c in p) for p,d in contacts}=={(x,1,z) for x in (-1,1) for z in (-1,1)}
    np.testing.assert_allclose([d for p,d in contacts],.1,atol=1e-6)


def test_small_surface_inside_face_generates_contacts_without_hull_vertices():
    contacts=_contacts(((-.2,.9,-.2),(.2,.9,-.2),(0,.9,.2)))
    assert len(contacts)==3
    np.testing.assert_allclose(sorted(p for p,d in contacts),[(-.2,1,-.2),(0,1,.2),(.2,1,-.2)],atol=1e-6)


def test_crossing_edges_generate_finite_contact_footprint():
    # All triangle vertices are outside the cube, all cube top vertices outside
    # the thin triangle. The overlap polygon therefore needs edge crossings.
    contacts=_contacts(((-2,.9,-.1),(2,.9,-.1),(0,.9,.1)))
    assert len(contacts)==4
    assert all(abs(p[0])<=1.00001 and abs(p[2])<=.10001 for p,d in contacts)
    assert max(p[0] for p,d in contacts)-min(p[0] for p,d in contacts)>1.9
    assert not _contacts(((2,.9,2),(3,.9,2),(2,.9,3)))


def test_slightly_tilted_die_keeps_all_corners_across_table_seam():
    # Reproduces the actual Studio tabletop contact after a live native step.
    # One triangle's SAT edge axis is almost vertical. Face clipping must use
    # the actual table plane, not that different edge-support plane.
    from meowdoku.studio_rigid_dynamics import _rotation
    tensor=lambda x:T.get_tensor(np.array([x],np.float32))
    q=tuple(map(tensor,(-.00010461208876,-.00069068768062,.00003138771717,.99999970197678)))
    rotation=np.array([[v.data[0] for v in row] for row in _rotation(q)])
    points=np.array(VERTICES,np.float32)*np.float32(.01/np.sqrt(3))@rotation.T
    vertices=tuple(tuple(tensor(x) for x in point) for point in points)
    a=(-1.2192316055,-.005574941635,-.60969150066)
    b=(-1.2192316055,-.005574941635,.60950851440)
    c=(1.21916842460,-.005574941635,.60950851440)
    d=(1.21916842460,-.005574941635,-.60969150066)
    observed=[]
    for triangle in ((a,b,c),(a,c,d)):
        rows=convex_triangle_contacts(vertices,FACES,EDGES,tuple(tuple(tensor(x) for x in p) for p in triangle))
        for point,normal,depth,active in rows:
            if active.data[0]:
                np.testing.assert_array_equal([x.data[0] for x in normal],[0,1,0])
                observed.append(np.array([x.data[0] for x in point]))
    for corner in points[[0,1,4,5]]:
        assert min(np.linalg.norm(corner-p) for p in observed)<1e-7


def test_only_real_coplanar_shared_edges_lose_ridge_contacts():
    from types import SimpleNamespace
    from meowdoku.studio_mesh_environment import coplanar_internal_edges
    points=[(-1,0,-1),(-1,0,1),(1,0,1),(1,0,-1)]
    def part(body,triangles,vertices=points):
        return SimpleNamespace(body_id=body,vertices=vertices,triangles=triangles)
    np.testing.assert_array_equal(coplanar_internal_edges([part('table',[(0,1,2),(0,2,3)])]),[4,1])
    np.testing.assert_array_equal(coplanar_internal_edges([part('table',[(0,1,2)]),part('table',[(0,2,3)])]),[4,1])
    for parts in ([part('a',[(0,1,2)]),part('b',[(0,2,3)])],
                  [part('table',[(0,1,2),(0,2,3)],points[:3]+[(1,1,-1)])],
                  [part('table',[(0,1,2),(0,1,2)])],
                  [part('table',[(0,1,2),(0,2,3),(0,1,2)])]):
        assert not np.any(coplanar_internal_edges(parts))


def test_internal_diagonal_retains_face_contacts_during_a_larger_tilt():
    from meowdoku.studio_rigid_dynamics import _rotation
    tensor=lambda x:T.get_tensor(np.array([x],np.float32))
    rotation=np.array([[v.data[0] for v in row] for row in _rotation(tuple(map(tensor,(.01,0,0,np.sqrt(1-.01**2)))))])
    points=np.array(VERTICES,np.float32)*.01@rotation.T
    vertices=tuple(tuple(tensor(x) for x in point) for point in points)
    a,b,c,d=((-1,-.009,-.5),(-1,-.009,.5),(1,-.009,.5),(1,-.009,-.5))
    observed=[]
    for triangle,seams in (((a,b,c),(False,False,True)),((a,c,d),(True,False,False))):
        rows=convex_triangle_contacts(vertices,FACES,EDGES,tuple(tuple(tensor(x) for x in p) for p in triangle),
            internal_edges=tuple(T.get_tensor(np.array([v],np.bool_)) for v in seams))
        for point,normal,depth,active in rows:
            if active.data[0]:
                np.testing.assert_array_equal([x.data[0] for x in normal],[0,1,0])
                observed.append(np.array([x.data[0] for x in point]))
    for corner in points[[0,1,4,5]]:
        assert min(np.linalg.norm(corner-p) for p in observed)<1e-7


def test_contact_patch_discards_interiors_but_keeps_outer_corners_and_other_planes():
    from meowdoku.studio_rigid_collision import contact_triangle_covers
    tensor=lambda x:T.get_tensor(np.array([x],np.float32))
    vector=lambda p:tuple(map(tensor,p))
    normal=vector((0,1,0))
    rows=[(vector(p),normal,tensor(.001),tensor(1)) for p in ((0,0,0),(1,0,0),(0,0,1))]
    for p,expected in (((.2,.1,.2),True),((.5,0,.5),True),((1,0,1),False),((-.1,0,0),False)):
        assert bool(contact_triangle_covers(vector(p),normal,*rows).data[0]) is expected
    assert not contact_triangle_covers(vector((.2,0,.2)),vector((0,0,1)),*rows).data[0]
    rows[2]=(vector((.5,0,0)),normal,tensor(.001),tensor(1))
    assert not contact_triangle_covers(vector((.2,0,0)),normal,*rows).data[0]

def test_batched_triangle_extent_and_plane_penetration():
    # Lane 0 intersects top .1m of cube; lane 1 is coplanar but off its edge;
    # lane 2 is above the cube; lane 3 requires an edge-cross axis (all face
    # axis intervals overlap, but its x+y>=2.2 misses the cube's x+y<=2).
    triangles=np.asarray([[[-3,.9,-3],[3,.9,-3],[0,.9,3]],
                          [[2,.9,2],[3,.9,2],[2,.9,3]],
                          [[-3,1.1,-3],[3,1.1,-3],[0,1.1,3]],
                          [[2.2,0,0],[0,2.2,0],[2.2,2.2,0]]],dtype=np.float32)
    vertices=tuple(tuple(T.get_tensor(np.full(4,c,dtype=np.float32)) for c in p) for p in VERTICES)
    tri=tuple(tuple(T.get_tensor(triangles[:,i,k]) for k in range(3)) for i in range(3))
    hit,normal,depth=convex_triangle_sat(vertices,FACES,EDGES,tri)
    np.testing.assert_array_equal(hit.data,[True,False,False,False])
    np.testing.assert_allclose(depth.data[0],.1,atol=1e-6)
    np.testing.assert_allclose([c.data[0] for c in normal],[0,-1,0],atol=1e-6)


def test_inward_room_contact_keeps_its_side_after_crossing_and_finite_extent():
    # A 11.54 mm cube can cross a thin floor within one discrete contact
    # interval. The actual room floor owns an inward side even then.
    centers=np.array([[0,.004,0],[0,-.004,0],[0,-.012,0],[10,-.012,0]],np.float32)
    vertices=tuple(tuple(T.get_tensor(centers[:,k]+p[k]*.00577) for k in range(3)) for p in VERTICES)
    triangle=tuple(tuple(T.get_tensor(np.full(4,x,np.float32)) for x in p)
                   for p in ((-4,0,-4),(0,0,4),(4,0,-4)))
    inward=T.get_tensor(np.ones(4,dtype=np.bool_))
    ordinary=convex_triangle_contacts(vertices,FACES,EDGES,triangle)
    np.testing.assert_array_equal(ordinary[0][1][1].data[:2],[1,-1])
    assert ordinary[0][3].data[2]==0
    contacts=convex_triangle_contacts(vertices,FACES,EDGES,triangle,inward=inward)
    for _,normal,_,active in contacts:
        np.testing.assert_array_equal(normal[1].data[:3],1)
        np.testing.assert_array_equal(active.data[:3],1)
        assert active.data[3]==0, 'finite room triangle must not invent lateral contact'
    np.testing.assert_allclose(contacts[0][2].data[:3],[.00177,.00977,.01777],atol=1e-7)

def _compile_manifold():
    from src.common.tensors.accelerator_backends.ssa_backend import SSATensorOperations, SSATensorProgram
    from src.compiler import ssa_webgpu_backend as webgpu
    from src.compiler.work_contract import PRESETS, scoped_work_contract
    from meowdoku.fountain3d_build import WGSL_CONTRACT
    with scoped_work_contract(PRESETS[WGSL_CONTRACT]):
        p=SSATensorProgram('rigid_triangle')
        vertices=tuple(tuple(SSATensorOperations.input(p,(2,)) for _ in range(3)) for _ in VERTICES)
        triangle=tuple(tuple(SSATensorOperations.input(p,(2,)) for _ in range(3)) for _ in range(3))
        with p.activate():
            contacts=convex_triangle_contacts(vertices,FACES,EDGES,triangle)
        outputs=[c.data.value for point,normal,depth,enabled in contacts for c in (*point,*normal,depth,enabled)]
        product=webgpu.emit_tensor_program_passes(p.module,'rigid_triangle',outputs,count=2)
    assert product.complete, [s.format() for s in product.shortfalls]
    return product,[c.data.value.id for p in (*vertices,*triangle) for c in p],[c.id for c in outputs]


def test_triangle_narrow_phase_lowers_through_turing():
    _compile_manifold()


def test_native_webgpu_manifold_matches_finite_face_contact():
    from tests.webgpu_execution import execute_tensor_product
    product,feeds,outputs=_compile_manifold()
    triangles=np.asarray([[[-4,.9,-4],[4,.9,-4],[0,.9,4]],
                          [[2,.9,2],[3,.9,2],[2,.9,3]]],np.float32)
    values=[[float(c)]*2 for p in VERTICES for c in p]
    values.extend(triangles[:,i,k] for i in range(3) for k in range(3))
    result=execute_tensor_product(product,feeds,outputs,values)
    contacts=np.asarray(result).reshape((4,8,2))
    np.testing.assert_array_equal(contacts[:,7,0],1)
    np.testing.assert_array_equal(contacts[:,7,1],0)
    np.testing.assert_allclose(contacts[:,6,0],.1,atol=1e-6)
    observed={tuple(np.round(row[:3,0],5)) for row in contacts}
    assert observed=={(x,1,z) for x in (-1,1) for z in (-1,1)}
