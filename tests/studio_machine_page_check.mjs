// A machine page's camera: front-parallel (looks straight along -Z), placed up
// and across by `oblique`, its distance solved so the machine fills the frame
// less `pad`, and shifted (rise, cross) to centre it; the layout crops to the
// machine and maps OBJ regions through the importer's box exactly.
import assert from 'node:assert/strict';
const {validateMachinePage,machinePageCamera,machinePageLayout}=await import('../examples/meowdoku/web/studio_machine_page.js');
const lo=[-0.7,-1,-0.9],hi=[0.7,-0.3,0.9];
const corners=[];for(const x of [lo[0],hi[0]])for(const y of [lo[1],hi[1]])for(const z of [lo[2],hi[2]])corners.push([x,y,z]);
const faces=[[corners[0],corners[1],corners[2]],[corners[5],corners[6],corners[7]],[corners[3],corners[4],corners[1]]];
const scene={bounds:{width:1.4,height:0.7,depth:1.8},frame:{center:[0,-0.65,0]},faces,place:p=>p,
  geometryBounds:{min:[...lo],max:[...hi]}};
const page=validateMachinePage({oblique:[0.25,0.2],pad:0.05,margin:0,regions:[{id:'k',role:'control',points_m:[[10,20,30],[20,30,40]]}],
  obj_bounds_m:{min:[0,10,20],max:[140,80,200]}});
const unitM=.3048,objectCenter=[0,0,.18],aspect=4/3;
const camera={photographic:{lens:'custom',focal_mm:150,f_number:16,focus_mm:1000,back:{key:'large_4x5'}}};
const {camera:c,shift,distance_m}=machinePageCamera({camera,scene,unitM,objectCenter,aspect,page});
{const d=c.target_m.map((v,i)=>v-c.eye_m[i]);assert.ok(Math.abs(d[0])<1e-12&&Math.abs(d[1])<1e-12&&d[2]<0,'the film is parallel to the front');}
assert.ok(shift.every(v=>Math.abs(v)<=1)&&shift[0]<0&&shift[1]<0,'rise and cross bring the machine back to centre');
assert.ok(Math.abs(c.focus_distance_m-distance_m)<1e-12&&c.camera_back.key==='large_4x5'&&c.focal_length_m===.15);
const eye=c.eye_m.map((v,i)=>(v-objectCenter[i])/unitM),tv=Math.tan(c.fov_degrees*Math.PI/360),th=tv*aspect;
assert.ok(Math.abs((eye[0]-0)/(distance_m/unitM)-0.25)<1e-9&&Math.abs((eye[1]+0.65)/(distance_m/unitM)-0.2)<1e-9);
const film=p=>{const d=eye[2]-p[2];return [(p[0]-eye[0])/d/th-shift[0],(p[1]-eye[1])/d/tv-shift[1]];};
const f=corners.map(film),span=a=>Math.max(...f.map(p=>p[a]))-Math.min(...f.map(p=>p[a]));
assert.ok(Math.abs(Math.max(span(0),span(1))/2-(1-page.pad))<1e-6,'the machine fills the frame less pad');
for(const a of [0,1])assert.ok(Math.abs(Math.max(...f.map(p=>p[a]))+Math.min(...f.map(p=>p[a])))<1e-9,'centred');
const W=800,H=600,project=p=>{const [x,y]=film(p);return [(x+1)/2*W,(1-y)/2*H];};
const {crop,regions}=machinePageLayout({project,scene,page,width:W,height:H});
assert.deepEqual(regions[0].points_m,page.regions[0].points_m);
assert.ok(Math.abs(crop.width-(1-page.pad)*W)<=2||Math.abs(crop.height-(1-page.pad)*H)<=2,'the crop is the machine');
// the OBJ box maps onto the geometry box: (10,20,30) is that box's corner (-0.7,-1+...)
const k=1.4/140,toG=p=>p.map((v,i)=>lo[i]+(v-[0,10,20][i])*k),q=[[10,20,30],[20,30,40]].map(p=>project(toG(p)));
assert.deepEqual(regions[0].box_px,[Math.min(q[0][0],q[1][0])-crop.x,Math.min(q[0][1],q[1][1])-crop.y,
  Math.max(q[0][0],q[1][0])-crop.x,Math.max(q[0][1],q[1][1])-crop.y].map(v=>Math.round(v*10)/10));
for(const bad of [{oblique:[0.9,0]},{regions:[{id:'x',role:'control',points_m:[[0,0,0]]}]},{extra:1},{pad:0.5}])
  assert.throws(()=>validateMachinePage(bad),undefined,JSON.stringify(bad));
assert.throws(()=>machinePageCamera({camera:{},scene,unitM,objectCenter,aspect,page}),/photographic/);
// a region facing away from the camera (a back socket in a front view) is dropped
{const sided=validateMachinePage({oblique:[0.25,0.2],pad:0.05,margin:0,obj_bounds_m:{min:[0,10,20],max:[140,80,200]},
  regions:[{id:'front',role:'control',points_m:[[10,20,30]],normal_m:[0,0,1]},
           {id:'back',role:'connector',points_m:[[10,20,30]],normal_m:[0,0,-1]},
           {id:'any',role:'label',points_m:[[10,20,30]]}]});
 assert.deepEqual(machinePageLayout({project,scene,page:sided,width:W,height:H}).regions.map(r=>r.id),['front','any']);
 assert.throws(()=>validateMachinePage({regions:[{id:'x',role:'c',points_m:[[0,0,0]],normal_m:[0,1]}],
   obj_bounds_m:{min:[0,0,0],max:[1,1,1]}}),/normal_m/);}
console.log('studio machine page: ok');
