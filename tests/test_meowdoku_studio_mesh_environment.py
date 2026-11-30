"""Full existing particle law with opt-in native mesh-feature environment."""
import copy
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"examples")]
from meowdoku import fountain3d as F,studio_physics_build as B
from meowdoku.studio_environment import StudioEnvironment,SCHEMA
from meowdoku.studio_mesh_environment import StudioMeshEnvironment,CONTACT_MODEL
from meowdoku.studio_mesh_bake import StudioMeshBake
from src.common.tensors import AbstractTensor as T


def test_general_source_surface_uses_one_nearest_contact_across_overlapping_parts():
    from meowdoku.studio_mesh_environment import StudioTriangleSoupEnvironment,SOUP_CONTACT_MODEL

    packet={'schema':SCHEMA,'contact_model':SOUP_CONTACT_MODEL,
        'room':{'low':[-1,-1,-1],'high':[1,1,1]},'parts':[
        {'id':'floor','bodyId':'shared','vertices':[[0,0,0],[1,0,0],[0,0,1]],
         'triangles':[[0,1,2],[0,0,0]],'materialIds':[1,1],
         'sourceTriangleIds':['floor:0','floor:degenerate']},
        {'id':'crossing','bodyId':'shared','vertices':[[.5,-1,0],[.5,1,0],[.5,0,1]],
         'triangles':[[0,1,2]],'materialIds':[2],'sourceTriangleIds':['crossing:0']}]}
    env=StudioTriangleSoupEnvironment(packet)
    tensor=lambda value:T.get_tensor(np.asarray([value],dtype=np.float32))
    uniforms={name:tensor(value) for name,value in env.uniforms().items()}
    contacts=[]
    env.contacts(tuple(map(tensor,[.2,.1,.2])),tensor(.2),tensor(1),uniforms,
                 lambda depth,live,normal:contacts.append((float(depth.data[0]),float(live.data[0]),
                                                            tuple(float(v.data[0]) for v in normal))))
    assert len(contacts)==7  # Six real room planes, then one source surface.
    assert contacts[-1][0]==pytest.approx(.1,abs=2e-7)
    assert contacts[-1][1]==1
    assert contacts[-1][2]==pytest.approx((0,1,0),abs=2e-7)


def test_indexed_source_contact_feeds_the_same_fountain_wall_force():
    from meowdoku.studio_mesh_environment import StudioTriangleSoupEnvironment,SOUP_CONTACT_MODEL,INDEXED_CONTACT_FEEDS

    source={'schema':SCHEMA,'contact_model':SOUP_CONTACT_MODEL,
        'room':{'low':[-1,.001,-1],'high':[1,1,1]},'parts':[
        {'id':'floor','bodyId':'terrain','vertices':[[0,.2,0],[1,.2,0],[0,.2,1]],
         'triangles':[[0,1,2]],'materialIds':[1],'sourceTriangleIds':['floor:0']}]}
    exact=StudioTriangleSoupEnvironment(source)
    indexed=StudioTriangleSoupEnvironment(source,indexed_contact=True)
    assert indexed.dynamic_input_names==INDEXED_CONTACT_FEEDS
    assert all(name in indexed.input_names for name in INDEXED_CONTACT_FEEDS)
    assert not any(name.startswith('part_') for name in indexed.input_names)
    base=columns(exact,(.2,.205,.2))
    near=columns(indexed,(.2,.205,.2))
    near.update(scene_contact_distance=np.asarray([.005,1e30],np.float32),
                scene_contact_nx=np.zeros(2,np.float32),
                scene_contact_ny=np.asarray([1,0],np.float32),
                scene_contact_nz=np.zeros(2,np.float32))
    a=step(exact,base);b=step(indexed,near)
    for name in F.OUTPUTS:
        np.testing.assert_allclose(a[name],b[name],rtol=2e-5,atol=1e-7,err_msg=name)
    product,_,_,ids=B.passes(indexed,pad=2,active=1)
    assert product.complete and ids['scene_contact_distance'] in product.feed_slots


def packet(corner=False):
    vertices=[[0,.2,-.2],[0,.2,.2],[.2,.2,.2],[.2,.2,-.2]]
    triangles=[[0,1,2],[0,2,3]]
    if corner:
        vertices.extend([[0,.4,-.2],[0,.4,.2]])
        triangles.extend([[1,0,4],[1,4,5]])
    return {"schema":SCHEMA,"contact_model":CONTACT_MODEL,"frame":{"unitM":.01,"originM":[0,.05,0]},
        "room":{"low":[-.5,.001,-.5],"high":[.5,1,.5]},
        "parts":[{"id":"surface","bodyId":"surface","closed":False,"convex":not corner,
            "vertices":vertices,"triangles":triangles,"materialIds":[3]*len(triangles),
            "sourceTriangleIds":[f"surface:{i}" for i in range(len(triangles))]}]}


def columns(environment,p=(.1,.209,0)):
    values=F.initial_columns(2,active=1)
    values.update(environment.uniforms());values.update(environment.grid_uniforms(.01))
    for k,v in zip("xyz",p):values[k][0]=v
    values["age"][:]=1;values["rs"][0]=.01
    for k in ("grav_x","grav_y","grav_z","fl_rho","fl_mu","spin_drag","temp","emit_rate"):
        values[k]=F._f32(0)
    for i in range(4):values[f"r{i}"]=F._f32(.01);values[f"swell{i}"]=F._f32(0)
    return values


def step(env,c):
    produced=env.law(2,1)(*(T.get_tensor(np.asarray(c[k],dtype=np.float32)) for k in env.arguments))
    return {name:np.asarray(v.data) for name,v in zip(F.OUTPUTS,produced)}


def test_full_law_keeps_two_real_corner_contacts_and_no_old_chamber():
    env=StudioMeshEnvironment(packet(True));c=columns(env,(.009,.209,0));out=step(env,c)
    assert out["vx_next"][0]>0 and out["vy_next"][0]>0
    assert out["n_out"][0]==0 and out["n_nan"][0]==0 and out["n_live"][0]==1
    changed=dict(c);changed["lid"]=F._f32(-1000);changed["sdf_on"]=F._f32(1)
    again=step(env,changed)
    for name in F.OUTPUTS:np.testing.assert_array_equal(out[name],again[name])


def test_native_feature_seam_matches_existing_single_sheet_force():
    source=packet();features=StudioMeshEnvironment(source)
    legacy=copy.deepcopy(source);legacy.pop("contact_model");convex=StudioEnvironment(legacy)
    for p in ((.1,.209,0),(.11,.209,0)):
        a=step(features,columns(features,p));b=step(convex,columns(convex,p))
        for name in F.OUTPUTS:np.testing.assert_allclose(a[name],b[name],rtol=2e-5,atol=1e-7,err_msg=name)


def test_mutated_bake_uniforms_are_not_silently_admitted():
    env=StudioMeshEnvironment(packet());values=columns(env)
    values["studio_p0_v0_y"]=F._f32(.201)
    out=step(env,values)
    assert out["n_out"][0]>0


def test_model_topology_and_geometry_identity_are_explicit():
    source=packet();env=B.environment_for(source)
    assert isinstance(env,StudioMeshEnvironment)
    changed=copy.deepcopy(source);changed["parts"][0]["vertices"][0][1]+=.0001
    assert B.digest(env,2,1)!=B.digest(B.environment_for(changed),2,1)
    repeated=copy.deepcopy(source);repeated["parts"].append({**repeated["parts"][0],"id":"second"})
    with pytest.raises(ValueError,match="intersect|unique"):
        B.environment_for(repeated)
    with pytest.raises(ValueError,match="unsupported"):
        B.environment_for({**source,"contact_model":"proxy"})


def test_full_feature_particle_product_uses_existing_translator(tmp_path):
    manifest=B.build(packet(),tmp_path,radius=.01,pad=2,active=1,wasm=False)
    rec=manifest["sizes"]["studio"]
    assert (tmp_path/rec["wgsl"]).is_file()
    assert rec["wgsl_abi"]["dispatches"]>0
    assert manifest["geometry_contract"]["contact_model"]==CONTACT_MODEL
    assert manifest["geometry_contract"]["boundaries"][0]["sourceTriangleIds"]==["surface:0","surface:1"]
    assert set(F.STATE)<=set(rec["wgsl_abi"]["feed_slots"])
    assert "studio_p0_v0_y" in rec["wgsl_abi"]["uniform_index"]


def test_studio_law_traces_the_fountain_spring_graph_with_scene_contacts():
    source=packet();env=StudioMeshEnvironment(source)
    program,outputs,bindings=B.trace(env,pad=2,active=2,spring_slots=1)
    names=env.arguments_with_springs(1)
    assert tuple(bindings)==names
    assert len(outputs)==len(F.OUTPUTS)
    for name in ("spring_group","spring_j0","spring_rest0","spring_k0","spring_damp0","spring_on0"):
        assert bindings[name].shape==(2,)
    assert bindings["spring_intergrain"].shape==()


def test_native_product_carries_exact_surface_spring_feeds(tmp_path):
    vertices=((0,0,0),(.01,0,0),(0,.01,0),(0,0,.01))
    triangles=((0,2,1),(0,1,3),(0,3,2),(1,2,3))
    faces=[[*[vertices[i] for i in tri],0] for tri in triangles]
    mesh=StudioMeshBake.from_faces(faces,source_ids=[f"die:{i}" for i in range(4)],frame_id="test-die")
    surface=mesh.indexed_surface(identity_scale=.01)
    state={name:np.zeros(4,dtype=np.float32) for name in F.STATE}
    for i,p in enumerate(surface.vertices):
        state['x'][i]=p[0];state['y'][i]=p[1]+.5;state['z'][i]=p[2]
    state['age'][:]=1;state['rs'][:]=.001
    source={"schema":SCHEMA,"room":{"low":[-.5,.001,-.5],"high":[.5,1,.5]},"parts":[]}
    manifest=B.build(source,tmp_path,radius=.001,pad=4,active=4,wasm=False,
                     spring_surface=surface,spring_stiffness=1e-5,spring_damping=0,
                     spring_density=1,initial_state=state)
    rec=manifest["sizes"]["studio"]
    assert manifest["law"]["pair_contacts"] is False
    assert manifest["law"]["spring_slots"]==3
    assert manifest["spring_graph"]["nodes"]==4
    assert manifest["spring_graph"]["sourceTriangleIds"]==[f"die:{i}" for i in range(4)]
    assert manifest["spring_graph"]["triangles"]==[list(triangle) for triangle in surface.triangles]
    assert set(manifest["law"]["static_feeds"])==set(manifest["initial_named_f32"])
    assert set(manifest["initial_state_f32"])==set(F.STATE)
    assert set(manifest["law"]["static_feeds"])<=set(rec["wgsl_abi"]["feed_slots"])
    assert rec["uniforms"]["spring_intergrain"]==0
    assert all(rec["uniforms"][f"rho{i}"]==1 for i in range(4))
    assert rec["wgsl_abi"]["dispatches"]<8
    resolution=manifest["contact_resolution"]
    assert resolution["spring_omega"]*resolution["dt"]<=F.OMEGA_MAX*F.DT
    assert resolution["spring_damping_rate"]*resolution["dt"]<=1


def test_graph_material_reduces_the_native_step_before_force_integration():
    base=B.physical_step(.001)
    step=B.spring_step(base,.001,1200,.5,3)
    assert step["dt"]<base["dt"]
    assert step["spring_omega"]*step["dt"]<=F.OMEGA_MAX*F.DT
    assert step["spring_damping_rate"]*step["dt"]<=1


def test_same_body_disjoint_open_boundaries_are_proved_not_relabelled():
    source=packet();second=copy.deepcopy(source["parts"][0]);second["id"]="emitter"
    second["vertices"]=[[x,y+.1,z] for x,y,z in second["vertices"]]
    source["parts"].append(second)
    env=StudioMeshEnvironment(source)
    assert len(env.parts)==2 and len({p.body_id for p in env.parts})==1
    proof=env.geometry_contract["disjointBodyBoundaries"][0]
    assert proof["partIds"]==["surface","emitter"] and proof["embedding"]["geometric_embedding"]


def test_nested_closed_component_cannot_be_called_disjoint_exterior():
    import importlib.util
    spec=importlib.util.spec_from_file_location("studio_manifold_fixture",ROOT/"tests/test_meowdoku_studio_mesh_manifold.py")
    fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)
    cube=fixture.cube
    def record(scale,ident):
        vertices=[];lookup={};triangles=[]
        for tri in cube():
            ids=[]
            for p in tri:
                p=tuple(v*scale for v in p)
                if p not in lookup:lookup[p]=len(vertices);vertices.append(p)
                ids.append(lookup[p])
            triangles.append(ids)
        return {"id":ident,"bodyId":"same","closed":True,"vertices":vertices,"triangles":triangles,
            "materialIds":[0]*len(triangles),"sourceTriangleIds":[f"{ident}:{i}" for i in range(len(triangles))],
            "embeddedBoundaryEvidence":"test:verified-convex-cuboid"}
    source=packet();source["parts"]=[record(.1,"outer"),record(.05,"inner")]
    with pytest.raises(ValueError,match="inside|uncertified"):
        StudioMeshEnvironment(source)
