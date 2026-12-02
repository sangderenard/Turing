"""Actual JS capture -> immutable SI bake -> native admission, CPU only."""
import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"examples")]
from meowdoku.studio_scene_prepare import StudioVisibleBake,StudioSceneAdmissionError


@pytest.fixture(scope="module")
def capture():
    if not shutil.which("node"):
        pytest.skip("Node is required for actual Studio builder capture")
    script="""
      import {packStudioScene} from './examples/meowdoku/web/marble_studio_scene.js';
      import {studioRoomFaces,studioRoomBounds} from './examples/meowdoku/web/marble_room.js';
      import {studioTableFaces,defaultStudioTable} from './examples/meowdoku/web/marble_studio_table.js';
      const parts=[];const collect=prefix=>p=>parts.push({...p,id:prefix+'/'+p.id});
      const room=studioRoomBounds(3,3);
      studioRoomFaces({scale:3,floorDrop:3,material:()=>0,onSurface:collect('room')});
      // This fixture tests the original five-part clear-glass slab, not
      // today's authoring defaults (milk glass with an additional skirt).
      const table={...defaultStudioTable(),material:'marble_clear_glass',
        width:5.2,length:3,height:3.02,skirt:{enabled:false,material:'black_felt'}};
      studioTableFaces(table,{marble_clear_glass:0},room.floorY,collect('table'));
      const subject={id:'subject',radius:1,position:[0,0,0],
        model:[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1],faces:[parts[0].faces[0]],
        motion:{mode:'off',velocityM:[0,0,0],angularVelocity:[0,0,0],age:0}};
      console.log(JSON.stringify({revision:7,state:packStudioScene({channel:'studio',unitM:.01,
        rayOriginM:[0,0,.18],room,parts,subject,pbr:{stride:16,data:Array(16).fill(0)},
        camera:{view:[1,2,3]},authoring:{object:{design:{'base-shape':'marble'}}}})}));
    """
    return json.loads(subprocess.run(["node","--input-type=module","-e",script],cwd=ROOT,
                                    check=True,text=True,capture_output=True).stdout)


def test_real_room_table_capture_preserves_every_triangle_and_native_ray_frame(capture):
    source=copy.deepcopy(capture);bake=StudioVisibleBake.from_capture(source)
    assert bake.revision==7
    assert len(bake.mesh.triangles)==len(capture["state"]["ray"]["material_ids"])
    first=capture["state"]["parts"][0]["faces"][0][0]
    assert bake.mesh.triangles[0][0]==tuple(x*.01+bake.origin_m[i] for i,x in enumerate(first))
    assert bake.mesh.material_ids==tuple(capture["state"]["ray"]["material_ids"])
    assert bake.subject_center_m==bake.origin_m
    assert len([p for p in bake.parts if p.body_id=="table"])==5
    room=[p for p in bake.parts if p.construction=="inward-room-plane"]
    bake._verify_room(room)
    source["state"]["parts"][0]["faces"][0][0][0]=100
    assert bake.capture_json==StudioVisibleBake.from_capture(capture).capture_json
    assert bake.mesh.triangles[0][0][0]!=1


def test_contact_group_and_body_owner_follow_exact_scene_triangles(capture):
    changed=copy.deepcopy(capture)
    table=next(part for part in changed['state']['parts'] if part['id'].startswith('table/'))
    table['contactGroup']='terrain'
    packet=StudioVisibleBake.from_capture(changed).scene_triangle_packet()
    record=next(part for part in packet['parts'] if part['id']==table['id'])
    assert record['contactGroup']=='terrain'
    assert record['bodyId']==table['bodyId']
    assert len(record['sourceTriangleIds'])==len(table['faces'])


def test_rigid_scene_index_includes_authored_room_and_nearby_surfaces(capture):
    import numpy as np
    from meowdoku.studio_contact_index import ContactTriangleIndex
    bake=StudioVisibleBake.from_capture(capture)
    packet=bake.scene_triangle_packet(include_room=True)
    index=ContactTriangleIndex.from_packet(packet)
    assert index.source_ids==bake.mesh.source_ids
    np.testing.assert_array_equal(index.triangles,np.asarray(bake.mesh.triangles,dtype=np.float32))
    assert len(index.triangles)==len(capture['state']['ray']['material_ids'])
    for source in (p for p in bake.parts if p.construction=='inward-room-plane'):
        triangle_id=source.source_indices[0]
        point=np.mean(index.triangles[triangle_id],axis=0)
        selected=index.candidates(point,0)
        assert triangle_id in selected
        assert len(selected)<len(index.triangles)
        assert index.owners[triangle_id]==source.body_id


def test_rigid_properties_reuse_studio_mass_and_transport_offset_center(capture):
    import numpy as np
    source=copy.deepcopy(capture)
    subject=source['state']['subject']
    subject['mechanics']={'mass':{'massKg':.02,'centerM':[.001,0,0],
        'inertiaKgM2':[[2e-6,1e-7,0],[1e-7,3e-6,0],[0,0,4e-6]],
        'massExact':True,'validForRoll':False},
        'contact':{'friction':.35,'restitution':.2,'frequency':150,'rollingResistance':0}}
    subject['motion']['angularVelocity']=[0,0,2]
    bake=StudioVisibleBake.from_capture(source)
    body=bake.rigid_body_properties()
    assert body['massKg']==.02 and body['inverseMass']==50
    np.testing.assert_allclose(body['velocityM'],[0,.002,0])
    np.testing.assert_allclose(body['positionM'],np.asarray(bake.subject_center_m)+[.001,0,0])
    np.testing.assert_allclose(np.asarray(body['inverseInertia'])@body['inertiaKgM2'],np.eye(3),atol=1e-14)
    source['state']['subject']['mechanics']['mass']['inertiaKgM2'][0][0]=-1
    with pytest.raises(ValueError,match='positive definite'):
        StudioVisibleBake.from_capture(source).rigid_body_properties()


def test_displayed_bevelled_d20_keeps_exact_subject_and_full_scene(capture):
    script="""
      import fs from 'node:fs';
      import {diceSolid} from './examples/meowdoku/web/dice_mesh.js';
      import {packStudioScene} from './examples/meowdoku/web/marble_studio_scene.js';
      const c=JSON.parse(fs.readFileSync(0,'utf8')),s=c.state;
      const die=diceSolid('d20',{shellMaterial:0,markMaterial:0,subdivisions:12,bevelRadius:.04});
      s.authoring.object.design['base-shape']='d20';
      console.log(JSON.stringify({revision:c.revision,state:packStudioScene({channel:'studio',
        unitM:s.frame.unitM,rayOriginM:s.frame.rayOriginM,room:s.room,parts:s.parts,
        subject:{...s.subject,faces:die.glass,phong:{interiorCount:0,glassCount:die.glass.length,bubbles:[]}},pbr:{stride:16,data:s.ray.pbr},
        camera:s.camera,authoring:s.authoring})}));
    """
    die=json.loads(subprocess.run(["node","--input-type=module","-e",script],cwd=ROOT,
                                  input=json.dumps(capture),check=True,text=True,capture_output=True).stdout)
    bake=StudioVisibleBake.from_capture(die)
    assert bake.subject_kind=="d20"
    assert len(bake.mesh.triangles)==len(capture["state"]["ray"]["material_ids"])
    assert len(bake.subject_mesh.triangles)==len(die["state"]["subject"]["faces"])
    assert len(bake.subject_mesh.triangles)>1000
    source=die["state"]["subject"]["faces"][0]
    assert bake.subject_mesh.triangles[0][0]==tuple(v*bake.radius_m for v in source[0])
    assert bake.subject_mesh.material_ids[0]==source[3]
    graph=bake.subject_mesh.indexed_surface(identity_scale=bake.radius_m)
    assert len(graph.triangles)==len(bake.subject_mesh.triangles)
    assert len(graph.edges)>len(graph.vertices)
    assert graph.max_identification_offset<=bake.radius_m*1e-12
    scene=bake.scene_feature_packet()
    assert scene["sourceCaptureDigest"]==bake.capture_digest
    assert {part["bodyId"] for part in scene["parts"]}=={"table"}
    with pytest.raises(ValueError,match="spherical law"):
        bake.feature_packet()


def test_displayed_d20_refuses_vertex_particle_product(capture, tmp_path):
    from meowdoku.studio_scene_prepare import build_visible_scene
    script="""
      import fs from 'node:fs';
      import {diceSolid} from './examples/meowdoku/web/dice_mesh.js';
      import {packStudioScene} from './examples/meowdoku/web/marble_studio_scene.js';
      const c=JSON.parse(fs.readFileSync(0,'utf8')),s=c.state;
      const die=diceSolid('d20',{shellMaterial:0,markMaterial:0,subdivisions:12,bevelRadius:.04});
      s.authoring.object.design['base-shape']='d20';
      console.log(JSON.stringify({revision:c.revision,state:packStudioScene({channel:'studio',
        unitM:s.frame.unitM,rayOriginM:s.frame.rayOriginM,room:s.room,parts:s.parts,
        subject:{...s.subject,faces:die.glass,phong:{interiorCount:0,glassCount:die.glass.length,bubbles:[]}},pbr:{stride:16,data:s.ray.pbr},
        camera:s.camera,authoring:s.authoring})}));
    """
    die=json.loads(subprocess.run(["node","--input-type=module","-e",script],cwd=ROOT,
        input=json.dumps(capture),check=True,text=True,capture_output=True).stdout)
    with pytest.raises(ValueError,match="no positive calculated mass"):
        build_visible_scene(die,tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("whole_studio",[False,True],ids=["finite-triangle","studio-room-table"])
def test_studio_request_builds_rigid_die_product_in_existing_pipeline(tmp_path,whole_studio):
    from meowdoku.studio_scene_prepare import build_visible_scene
    script="""
      import {packStudioScene} from './examples/meowdoku/web/marble_studio_scene.js';
      import {diceSolid} from './examples/meowdoku/web/dice_mesh.js';
      import {marbleMass} from './examples/meowdoku/web/marble_mass.js';
      const die=diceSolid('d6',{shellMaterial:0,subdivisions:12});
      const mass=marbleMass(die,{radiusM:.01,densityByRole:{shell:2500}});
      const n=[[0,1,0],[0,1,0],[0,1,0]];
      const floor=[[-4,0,-4],[0,0,4],[4,0,-4],0,n];
      const whole=process.argv[1]==='true';
      const {studioRoomFaces,studioRoomBounds}=await import('./examples/meowdoku/web/marble_room.js');
      const {studioTableFaces,defaultStudioTable}=await import('./examples/meowdoku/web/marble_studio_table.js');
      const room=whole?studioRoomBounds(3,3):null;
      const parts=[];
      if(whole) {
        studioRoomFaces({scale:3,floorDrop:3,material:()=>0,onSurface:p=>parts.push({...p,id:'room/'+p.id})});
        studioTableFaces(defaultStudioTable(),{marble_milk_glass:0,black_felt:0},room.floorY,
          p=>parts.push({...p,id:'table/'+p.id}));
      } else parts.push({id:'floor',bodyId:'environment',closed:false,convex:true,faces:[floor]});
      console.log(JSON.stringify({revision:8,state:packStudioScene({channel:'studio',unitM:.01,rayOriginM:[0,0,.18],room,parts,
        subject:{id:'subject',faces:die.glass,radius:1,
          model:[1,0,0,0,0,1,0,0,0,0,1,0,0,2,0,1],
          phong:{interiorCount:0,glassCount:die.glass.length},
          motion:{mode:'off',velocityM:[.01,-.1,0],angularVelocity:[0,0,1],age:0},
          mechanics:{mass,contact:{friction:.6,restitution:.1,frequency:150,rollingResistance:0}}},
        pbr:{stride:16,data:Array(16).fill(0)},camera:{fovDegrees:45},
        authoring:{object:{design:{'base-shape':'d6'}}}})}));
    """
    source=json.loads(subprocess.run(["node","--input-type=module","-e",script,str(whole_studio).lower()],cwd=ROOT,
        check=True,text=True,capture_output=True).stdout)
    product=build_visible_scene(source,tmp_path)
    manifest=product["manifest"]
    assert product["receipt"]["subjectMotionModel"]=="single-rigid-body-v1"
    assert manifest["sizes"]["studio"]["n"]==1 and manifest["sizes"]["studio"]["pad"]==max(2,len(source["state"]["ray"]["material_ids"]))
    assert manifest["law"]["state"]==["x","y","z","qx","qy","qz","qw","vx","vy","vz","wx","wy","wz"]
    assert manifest["law"]["pair_contacts"] is False
    assert manifest['sizes']['studio']['memory']['display_ids']==1
    assert len(manifest["rigid_body"]["hull"]["vertices"])==8
    assert len(manifest["rigid_body"]["hull"]["triangles"])==12
    assert len(manifest["rigid_body"]["hull"]["contactFaces"])==6
    assert len(manifest["rigid_body"]["hull"]["contactEdges"])==12
    assert manifest["rigid_body"]["hull"]["contactFeatureRule"]=="exact-native-f32-coplanar-planes"
    assert manifest["rigid_body"]["massKg"]==source["state"]["subject"]["mechanics"]["mass"]["massKg"]
    expected=[f"{part['id']}:{i}" for part in source['state']['parts'] for i in range(len(part['faces']))]
    assert [ident for part in product['rigid_scene']['parts'] for ident in part['sourceTriangleIds']]==expected
    (tmp_path/"bundle.json").write_text(json.dumps({"schema":"turing.studio-scene-physics-product.v1",
        "receipt":product["receipt"],"manifestUrl":"https://example.test/"+product["receipt"]["manifest"],
        "files":{name:(product["directory"]/name).read_text() for name in product["receipt"]["files"]}}))
    script="""
      import fs from 'node:fs';
      import {admitStudioCompiledCandidate} from './examples/meowdoku/web/marble_studio_native.js';
      const b=JSON.parse(fs.readFileSync(process.argv[1],'utf8'));
      const capture=JSON.parse(b.files[b.receipt.capture]);
      capture.state.subject.motion.velocityM[2]=-0; // JSON transports this as 0.
      const admitted=await admitStudioCompiledCandidate(capture,b);
      if(!admitted.spec.start.state_f32.qw)throw new Error('Missing compiled orientation seed');
    """
    subprocess.run(["node","--input-type=module","-e",script,str(tmp_path/"bundle.json")],cwd=ROOT,
        check=True,text=True,capture_output=True)
    # Execute the exact page artifact and its uniform ABI, rather than a
    # separately compiled contact fixture. This is the same artifact admitted
    # by Studio above, with authoritative quaternion feedback every step.
    import numpy as np
    from types import SimpleNamespace
    from tests.webgpu_execution import execute_tensor_product
    record=manifest["sizes"]["studio"]
    gpu=SimpleNamespace(**record["wgsl_abi"],source=(product["directory"]/record["wgsl"]).read_text())
    state={name:np.zeros(record["pad"],dtype=np.float32) for name in manifest["law"]["state"]}
    for k,name in enumerate(('x','y','z')):state[name][0]=manifest['rigid_body']['positionM'][k]
    state['qz'][0]=np.sin(.3);state['qw'][0]=np.cos(.3);state['vy'][0]=-.1;state['wz'][0]=1
    names=list(state);outputs=[name+'_next' for name in names]
    import base64
    static={name:np.frombuffer(base64.b64decode(encoded),dtype='<f4')
            for name,encoded in manifest['initial_named_f32'].items()}
    result=execute_tensor_product(gpu,names+list(static),outputs,list(state.values())+list(static.values()),steps=240,
        feedback=tuple(zip(outputs,names)),uniforms=record['uniforms'])
    observed=dict(zip(names,result))
    top=max(v[1] for p in product['rigid_scene']['parts'] if p['bodyId']==('table' if whole_studio else 'environment') for v in p['vertices'])
    assert top+.005<observed['y'][0]<top+.012
    assert abs(observed['qw'][0]-np.cos(.3))>.001
    assert abs(np.linalg.norm([observed[name][0] for name in ('qx','qy','qz','qw')])-1)<1e-5
    assert all(np.all(column[1:]==0) for column in result)
    print({"triangles":len(expected),"shader_bytes":len(gpu.source),"dispatches":len(gpu.entries),"final_y":float(observed["y"][0])})
    if whole_studio:
        # The rendered room is an admitted inward boundary. Crossing its
        # floor must not flip the contact normal or make the wall disappear.
        for column in state.values():column.fill(0)
        floor=product['rigid_scene']['room']['low'][1]
        state['y'][0]=floor-.012;state['qw'][0]=1;state['vy'][0]=-6
        recovered=execute_tensor_product(gpu,names+list(static),outputs,list(state.values())+list(static.values()),steps=240,
            feedback=tuple(zip(outputs,names)),uniforms=record['uniforms'])
        assert floor+.004<float(recovered[1][0])<floor+.02
        assert all(np.isfinite(column).all() for column in recovered)


def test_d20_open_interior_stays_rendered_while_closed_exterior_owns_contacts(capture):
    script="""
      import fs from 'node:fs';
      import {diceSolid} from './examples/meowdoku/web/dice_mesh.js';
      import {packStudioScene} from './examples/meowdoku/web/marble_studio_scene.js';
      const c=JSON.parse(fs.readFileSync(0,'utf8')),s=c.state;
      const die=diceSolid('d20',{shellMaterial:0,markMaterial:0,subdivisions:12,bevelRadius:.04});
      const n=[0,0,1],inside=[[[0,0,0],[.1,0,0],[0,.1,0],0,[n,n,n]]];
      s.authoring.object.design['base-shape']='d20';
      console.log(JSON.stringify({revision:c.revision,state:packStudioScene({channel:'studio',
        unitM:s.frame.unitM,rayOriginM:s.frame.rayOriginM,room:s.room,parts:s.parts,
        subject:{...s.subject,faces:[...inside,...die.glass],
          phong:{interiorCount:1,glassCount:die.glass.length,bubbles:[]}},
        pbr:{stride:16,data:s.ray.pbr},camera:s.camera,authoring:s.authoring})}));
    """
    die=json.loads(subprocess.run(["node","--input-type=module","-e",script],cwd=ROOT,
        input=json.dumps(capture),check=True,text=True,capture_output=True).stdout)
    bake=StudioVisibleBake.from_capture(die)
    with pytest.raises(ValueError,match="paired outward"):
        bake.subject_mesh.indexed_surface(identity_scale=bake.radius_m)


def test_compound_refusal_returns_source_parts_not_partial_geometry(capture):
    bake=StudioVisibleBake.from_capture(capture)
    with pytest.raises(StudioSceneAdmissionError) as raised:
        bake.convex_packet()
    blockers=raised.value.blockers
    assert any(b["part_id"]=="table" and len(b["source_parts"])==5 for b in blockers)
    assert not any(b["part_id"]=="room" for b in blockers)


def test_real_room_table_capture_enters_full_native_feature_environment(capture):
    from meowdoku.studio_mesh_environment import StudioMeshEnvironment
    from src.common.tensors import AbstractTensor as T
    import numpy as np
    bake=StudioVisibleBake.from_capture(capture)
    packet=bake.feature_packet();env=StudioMeshEnvironment(packet)
    assert len(env.parts)==1 and env.parts[0].body_id=="table"
    assert packet["sourceCaptureDigest"]==bake.capture_digest
    provenance=packet["parts"][0]["sourceProvenance"]
    assert provenance["construction"]=="exact-existing-plane-arrangement"
    assert len(provenance["internalInterfaces"])==4
    scalar=lambda v:T.get_tensor(np.asarray(v,dtype=np.float32))
    uniforms={k:scalar(v) for k,v in env.uniforms().items()}
    # The displayed centre remains exactly the existing metre transform. The
    # actual native table top is just below it by the same physical radius.
    p=tuple(scalar([v]) for v in bake.subject_center_m)
    validity=env.contains(p,scalar([bake.radius_m]),uniforms)
    assert np.asarray(validity.data).item()==1


def test_general_source_triangle_packet_retains_complete_rendered_scene(capture):
    from meowdoku.studio_mesh_environment import StudioTriangleSoupEnvironment,SOUP_CONTACT_MODEL
    bake=StudioVisibleBake.from_capture(capture)
    packet=bake.scene_triangle_packet()
    env=StudioTriangleSoupEnvironment(packet)
    assert packet['contact_model']==SOUP_CONTACT_MODEL
    expected={bake.mesh.source_ids[i] for part in bake.parts
              if part.construction!='inward-room-plane' for i in part.source_indices}
    actual={source for part in packet['parts'] for source in part['sourceTriangleIds']}
    assert actual==expected
    assert len(actual)==sum(len(part['triangles']) for part in packet['parts'])
    assert {part.body_id for part in env.parts}=={'table'}


def test_roomless_imported_scene_uses_its_actual_faces_without_room_forces(capture):
    from meowdoku.studio_mesh_environment import StudioTriangleSoupEnvironment
    script="""
      import fs from 'node:fs';
      import {packStudioScene} from './examples/meowdoku/web/marble_studio_scene.js';
      const c=JSON.parse(fs.readFileSync(0,'utf8')),s=c.state;
      console.log(JSON.stringify({revision:c.revision,state:packStudioScene({channel:'studio',
        unitM:s.frame.unitM,rayOriginM:s.frame.rayOriginM,room:null,
        parts:s.parts.filter(p=>p.construction!=='inward-room-plane'),subject:s.subject,
        pbr:{stride:16,data:s.ray.pbr},camera:s.camera,authoring:s.authoring})}));
    """
    roomless=json.loads(subprocess.run(["node","--input-type=module","-e",script],cwd=ROOT,
        input=json.dumps(capture),check=True,text=True,capture_output=True).stdout)
    bake=StudioVisibleBake.from_capture(roomless)
    packet=bake.scene_triangle_packet()
    env=StudioTriangleSoupEnvironment(packet)
    assert bake.room is None and packet['room'] is None and env.bounds is None
    assert not any(name.startswith('studio_room_') for name in env.input_names)
    assert len(packet['parts'])==len(roomless['state']['parts'])
    assert sum(len(p['triangles']) for p in packet['parts'])==len(bake.mesh.triangles)
    assert set(env.uniforms())==set(env.input_names)


def test_default_felt_skirt_has_one_closed_native_table_boundary(capture):
    script="""
      import fs from 'node:fs';
      import {packStudioScene} from './examples/meowdoku/web/marble_studio_scene.js';
      import {defaultStudioTable,studioTableFaces} from './examples/meowdoku/web/marble_studio_table.js';
      const c=JSON.parse(fs.readFileSync(0,'utf8')),s=c.state;
      const parts=s.parts.filter(part=>part.bodyId!=='table');
      studioTableFaces(defaultStudioTable(),{marble_milk_glass:0,black_felt:0},s.room.floorY,
        part=>parts.push({...part,id:'table/'+part.id}));
      console.log(JSON.stringify({revision:c.revision,state:packStudioScene({channel:'studio',
        unitM:s.frame.unitM,rayOriginM:s.frame.rayOriginM,room:s.room,parts,
        subject:s.subject,pbr:{stride:16,data:s.ray.pbr},camera:s.camera,authoring:s.authoring})}));
    """
    changed=json.loads(subprocess.run(["node","--input-type=module","-e",script],cwd=ROOT,
                                      input=json.dumps(capture),check=True,text=True,capture_output=True).stdout)
    bake=StudioVisibleBake.from_capture(changed)
    packet=bake.scene_feature_packet()
    table=next(part for part in packet["parts"] if part["bodyId"]=="table")
    assert table["closed"] is True
    assert len(table["sourceProvenance"]["sourcePartIds"])==9
    assert len(table["sourceProvenance"]["internalInterfaces"])>4


def test_actual_rotated_gobo_enters_feature_packet_with_independent_embedding_proof(capture):
    script="""
      import fs from 'node:fs';
      import {packStudioScene} from './examples/meowdoku/web/marble_studio_scene.js';
      import {studioGoboFaces} from './examples/meowdoku/web/marble_studio_gobos.js';
      const c=JSON.parse(fs.readFileSync(0,'utf8')),s=c.state,parts=s.parts;
      studioGoboFaces({version:1,gobos:[{id:7,enabled:true,shape:'ellipse',width:2,height:3,
        x:2,y:1,z:0,pitch:23,yaw:-67,roll:121,front:'white',back:'white'}]},
        {white:0},p=>parts.push({...p,id:'gobo/'+p.id}));
      console.log(JSON.stringify({revision:c.revision,state:packStudioScene({...s,unitM:s.frame.unitM,
        rayOriginM:s.frame.rayOriginM,parts,pbr:{stride:16,data:s.ray.pbr}})}));
    """
    changed=json.loads(subprocess.run(["node","--input-type=module","-e",script],cwd=ROOT,input=json.dumps(capture),
                                      check=True,text=True,capture_output=True).stdout)
    snapshot=StudioVisibleBake.from_capture(changed);packet=snapshot.feature_packet()
    gobo=next(p for p in packet["parts"] if p["bodyId"]=="gobo-7")
    assert len(gobo["triangles"])==192
    assert gobo["embeddedBoundaryEvidence"].startswith("turing.native-f32-embedding:")
    assert gobo["sourceProvenance"]["maxCoordinateRounding"]>0
    assert gobo["sourceTriangleIds"]==[f"gobo/7:{i}" for i in range(192)]
    assert gobo["sourceProvenance"]["embeddingProof"]["geometric_embedding"] is True


def test_ray_material_vertex_or_identity_drift_refuses_before_bake(capture):
    for change in (
        lambda c:c["state"]["ray"]["vertices"].__setitem__(0,123),
        lambda c:c["state"]["ray"]["material_ids"].__setitem__(0,1),
        lambda c:c["state"]["triangleSources"][0].__setitem__("bodyId","replacement"),
    ):
        changed=copy.deepcopy(capture);change(changed)
        with pytest.raises(ValueError,match="identities differ"):
            StudioVisibleBake.from_capture(changed)


def test_scene_revision_frame_and_profile_remain_bound(capture):
    original=StudioVisibleBake.from_capture(capture)
    changed=copy.deepcopy(capture);changed["revision"]+=1
    other=StudioVisibleBake.from_capture(changed)
    assert other.capture_digest!=original.capture_digest
    assert other.mesh.digest==original.mesh.digest
    changed=copy.deepcopy(capture);changed["state"]["channel"]="exposure"
    with pytest.raises(ValueError,match="not Exposure"):
        StudioVisibleBake.from_capture(changed)
    changed=copy.deepcopy(capture);changed["state"]["room"]=None
    with pytest.raises(ValueError,match="room faces require"):
        StudioVisibleBake.from_capture(changed).scene_triangle_packet()
    with pytest.raises(ValueError,match="capacity"):
        StudioVisibleBake.from_capture(capture,max_triangles=20)


def test_room_missing_duplicate_or_reversed_faces_cannot_invent_full_container(capture):
    bake=StudioVisibleBake.from_capture(capture)
    room=[p for p in bake.parts if p.construction=="inward-room-plane"]
    with pytest.raises(ValueError,match="missing|unmatched|cover"):
        bake._verify_room(room[:-1])
    with pytest.raises(ValueError,match="duplicate"):
        bake._verify_room(room+room[:1])
