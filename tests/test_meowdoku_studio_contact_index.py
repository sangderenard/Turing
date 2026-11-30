"""Exact static scene broadphase coverage for die-to-environment contact."""
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'examples'))
from meowdoku.studio_contact_index import ContactTriangleIndex,first_contact_leaf_tensor,contact_leaf_step_tensor
from src.common.tensors import AbstractTensor as T
from src.common.tensors import numpy_backend as _numpy_backend  # register numeric reference backend


def _packet(triangles):
    vertices=[point for triangle in triangles for point in triangle]
    return {"parts":[{"id":"scene","bodyId":"terrain-1","contactGroup":"terrain","vertices":vertices,
                      "triangles":[[3*i,3*i+1,3*i+2] for i in range(len(triangles))],
                      "sourceTriangleIds":[f"scene:{i}" for i in range(len(triangles))]}]}


def test_stackless_contact_index_never_drops_a_triangle_within_contact_radius():
    rng=np.random.default_rng(27)
    triangles=[]
    for x in range(20):
        for z in range(20):
            triangles.append([[x,0,z],[x+.8,0,z],[x,0,z+.8]])
    index=ContactTriangleIndex.from_packet(_packet(triangles))
    assert len(index.triangles)==400
    assert sorted(index.leaf_ids)==list(range(400))
    assert index.nodes[0].escape==len(index.nodes)
    for i,triangle in enumerate(triangles):
        for _ in range(2):
            weights=rng.dirichlet([1,1,1])
            on=np.asarray(triangle).T @ weights
            offset=rng.normal(size=3)
            offset*=.03/np.linalg.norm(offset)
            assert i in index.candidates(on+offset,.04)
    assert index.candidates((1000,1000,1000),.04)==()
    assert len(index.candidates((10.2,.01,10.2),.04))<8


def test_contact_index_preserves_authoring_order_and_rejects_duplicate_ids():
    packet=_packet([[[0,0,0],[1,0,0],[0,1,0]],
                    [[0,0,2],[1,0,2],[0,1,2]]])
    index=ContactTriangleIndex.from_packet(packet,leaf_size=1)
    assert index.candidates((.2,.2,.01),.02)==(0,)
    assert index.source_ids==('scene:0','scene:1')
    assert index.groups==('terrain','terrain')
    assert index.owners==('terrain-1','terrain-1')
    assert index.candidates((.2,.2,.01),.02,groups={'terrain'})==(0,)
    assert index.candidates((.2,.2,.01),.02,exclude_owner='terrain-1')==()
    packet['parts'][0]['sourceTriangleIds'][1]='scene:0'
    import pytest
    with pytest.raises(ValueError,match='distinct'):
        ContactTriangleIndex.from_packet(packet)


def test_abstract_tensor_walk_enumerates_only_nearby_environment_leaves_and_lowers_to_webgpu():
    from src.common.tensors.accelerator_backends.ssa_backend import SSATensorOperations,SSATensorProgram
    from src.compiler import ssa_webgpu_backend as webgpu
    from src.compiler.work_contract import PRESETS,scoped_work_contract

    triangles=[[[i*2.,0,0],[i*2.+.5,0,0],[i*2.,.5,0]] for i in range(5)]
    index=ContactTriangleIndex.from_packet(_packet(triangles),leaf_size=1)
    pad=16
    columns=index.tensor_columns(pad)
    query=np.asarray([[.1,.1,.01],[4.1,.1,.01],[100,100,100],[.1,.1,0]],np.float32)
    points=tuple(T.get_tensor(query[:,k]) for k in range(3))
    feeds={name:T.get_tensor(value) for name,value in columns.items()}
    start=T.get_tensor(np.zeros(4,np.float32))
    found=[]
    for _ in range(len(index.nodes)+1):
        leaf,start=first_contact_leaf_tensor(points,.02,start,feeds,len(index.nodes),len(index.nodes))
        found.append(np.asarray(leaf.data))
        if np.all(np.asarray(start.data)>=len(index.nodes)):break
    for lane,point in enumerate(query):
        observed=[index.leaf_ids[index.nodes[int(row[lane])].first] for row in found if row[lane]>=0]
        assert tuple(sorted(observed))==index.candidates(point,.02)

    with scoped_work_contract(PRESETS['fast']):
        program=SSATensorProgram('studio_contact_bvh')
        p=tuple(SSATensorOperations.input(program,(pad,)) for _ in range(3))
        radius=SSATensorOperations.input(program,())
        begin=SSATensorOperations.input(program,(pad,))
        named={name:SSATensorOperations.input(program,(pad,)) for name in columns}
        with program.activate():
            outputs=first_contact_leaf_tensor(p,radius,begin,named,len(index.nodes),len(index.nodes))
        product=webgpu.emit_tensor_program_passes(program.module,'studio_contact_bvh',
            [v.data.value for v in outputs],count=pad)
    assert product.complete,[shortfall.format() for shortfall in product.shortfalls]


def test_compiled_leaf_step_selects_nearest_source_triangle_across_leaves():
    from meowdoku.studio_contacts import closest_triangle
    from src.common.tensors.accelerator_backends.ssa_backend import SSATensorOperations,SSATensorProgram
    from src.compiler import ssa_webgpu_backend as webgpu
    from src.compiler.work_contract import PRESETS,scoped_work_contract

    source=[[[0,0,0],[1,0,0],[0,0,1]],
            [[0,.1,0],[1,.1,0],[0,.1,1]],
            [[3,0,0],[4,0,0],[3,0,1]]]
    index=ContactTriangleIndex.from_packet(_packet(source),leaf_size=1)
    pad=8
    query=np.asarray([[.2,.08,.2],[.2,.02,.2],[3.2,.02,.2],[20,20,20],
                      [.4,.05,.4],[.5,.1,.2],[0,0,0],[3.2,.06,.2]],np.float32)
    point=tuple(T.get_tensor(query[:,k]) for k in range(3))
    node_columns={name:T.get_tensor(value) for name,value in index.tensor_columns(pad).items()}
    triangle_columns={name:T.get_tensor(value) for name,value in index.tensor_triangle_columns(pad).items()}
    at=T.get_tensor(np.zeros(pad,np.float32))
    best=T.get_tensor(np.full(pad,1e30,np.float32))
    normal=tuple(T.get_tensor(np.zeros(pad,np.float32)) for _ in range(3))
    source_id=T.get_tensor(np.full(pad,1e30,np.float32))
    for _ in range(len(index.nodes)+1):
        at,best,normal,source_id=contact_leaf_step_tensor(
            point,.12,at,best,normal,source_id,node_columns,triangle_columns,len(index.nodes),len(index.nodes))
        if np.all(np.asarray(at.data)>=len(index.nodes)):break
    assert np.all(np.asarray(at.data)>=len(index.nodes))
    for lane,p in enumerate(query):
        expected=[]
        for i in index.candidates(p,.12):
            tri=index.triangles[i]
            result=closest_triangle(tuple(T.get_tensor(np.float32(v)) for v in p),
                                    *(tuple(T.get_tensor(np.float32(v)) for v in vertex) for vertex in tri))
            if np.asarray(result[3].data).item()>0:
                expected.append((np.asarray(result[0].data).item(),i))
        if expected:
            distance,ident=min(expected)
            assert np.isclose(np.asarray(best.data)[lane],distance,atol=1e-5)
            assert int(np.asarray(source_id.data)[lane])==ident
        else:
            assert np.asarray(best.data)[lane]>1e29

    with scoped_work_contract(PRESETS['fast']):
        program=SSATensorProgram('studio_contact_leaf_step')
        p=tuple(SSATensorOperations.input(program,(pad,)) for _ in range(3))
        radius=SSATensorOperations.input(program,())
        begin=SSATensorOperations.input(program,(pad,))
        distance=SSATensorOperations.input(program,(pad,))
        direction=tuple(SSATensorOperations.input(program,(pad,)) for _ in range(3))
        source=SSATensorOperations.input(program,(pad,))
        nodes={name:SSATensorOperations.input(program,(pad,)) for name in index.tensor_columns(pad)}
        triangles={name:SSATensorOperations.input(program,(pad,)) for name in index.tensor_triangle_columns(pad)}
        with program.activate():
            outputs=contact_leaf_step_tensor(p,radius,begin,distance,direction,source,
                                             nodes,triangles,len(index.nodes),len(index.nodes))
        product=webgpu.emit_tensor_program_passes(program.module,'studio_contact_leaf_step',
            [v.data.value for v in (outputs[0],outputs[1],*outputs[2],outputs[3])],count=pad)
    assert product.complete,[shortfall.format() for shortfall in product.shortfalls]
