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
    with pytest.raises(ValueError,match="requires a rigid hull solver"):
        build_visible_scene(die,tmp_path)
    assert not list(tmp_path.iterdir())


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
