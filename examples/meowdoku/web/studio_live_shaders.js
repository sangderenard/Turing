// The house's live shaders on the live page: the base and the cartoon shader the
// SHADER switch of the Phong machine picks between, from the package's
// browser-shaders (Turing's translation of the texts the native raster draws
// with). The inputs are the ones phong_raster.cpp's draw_live gives them, less
// what the page has no picture of: the Lab TV and the other
// screens whose pictures are made as the house runs. There is no lens blur.
export const LIVE_SHADERS={base:'live_base.frag.glsl',cartoon:'live_cel.frag.glsl'};
export const liveShaderFiles=name=>['live_base.vert.glsl',LIVE_SHADERS[name],'live_fullscreen.vert.glsl','live_lamps.frag.glsl',
  'live_screen.vert.glsl','live_screen_linear.frag.glsl','live_screen_layers.frag.glsl',...(name==='cartoon'?['live_cel_ink.frag.glsl']:[])];
const BOX_CELLS=[128,40,128],SAMPLES=4;
// The lamps' shadow pictures as the native raster makes them: their size, how many a frame, how many lamps at most have
// them, and the share of all the lamps' light that may go without.
const LAMP_PICTURE=128,LAMP_FACES_A_FRAME=3,LAMPS_SHADOWED=64,LAMPS_REST=.02,LAMP_NEAR=.02;
// Every sampler has its own unit: two kinds of sampler on one unit stop a draw.
const UNIT={wall:0,sun:1,surfaces:2,light:3,aim:4,lamps:6,paint:7,cells:8,depth:9,poses:11,lampShadows:12,open:5,sky:13,clouds:14,picture:15,overlay:10};
// The LAYERS and MARKS switches' positions (phong_board.h phong_layer_names and phong_mark_mixes are the same lists).
export const LIVE_LAYERS=['','direct','shadows','specular','skylight','background','sky','blur','optics','glass','emission','lighting'];
export const LIVE_MARKS=[
  {mix:[0,1,.6,0,0,0,0,0],strength:.3},{mix:[0,1,0,0,0,0,0,0],strength:.3},{mix:[0,0,1,0,0,0,0,0],strength:.3},{mix:[1,0,0,0,0,0,0,0],strength:.2},
  ...[3,4,5,6,7].map(mark=>({mix:Array.from({length:8},(_,i)=>+(i===mark)),strength:.35})),
  {mix:[1,4,1.5,1,1,1,1,1],byPart:true,strength:.3},{mix:[0,0,0,0,0,0,0,0],strength:0}];

// The heavens as the gateway sends them: a serial, then the records EnvironmentReading (a SkyState and its clock), SkyTexture and, in a house with clouds,
// CloudTexture (heavens_ephemeris.h, heavens_atmosphere.h, heavens_clouds.h).
const SKY_STATE=232,SKY_PICTURE=24632,CLOUD_PICTURE=65552;
export function liveSky(body) {
  const picture=8+SKY_STATE,cloud=picture+SKY_PICTURE;
  if(body.byteLength!==cloud&&body.byteLength!==cloud+CLOUD_PICTURE)throw Error('Invalid native sky');
  const s=new Float64Array(body,8,27),floats=(at,count)=>new Float32Array(body,at,count),three=at=>[...s.subarray(at,at+3)];
  const clouds=body.byteLength===cloud?null:{through:floats(cloud+8,1)[0],scattered:floats(cloud+12,1)[0],texels:floats(cloud+16,128*32*4)};
  const sky={sun:three(1),moon:three(7),sidereal:s[13],latitude:s[14],heading:s[15],light:three(16),intensity:s[19],color:three(20),cover:s[24],
    disk:floats(picture+16,3),texels:floats(picture+52,32*64*3),clouds};
  // The sky's light on a face that looks up and one that looks down (phong_raster.cpp sky_irradiance).
  const up=[...floats(picture+28,3)],down=[...floats(picture+40,3)];sky.irradiance=[...up];
  if(clouds)for(let c=0;c<3;c++) {
    const sun=sky.sun[1]>0?sky.color[c]:0,cloudy=up[c]*clouds.through+sun*clouds.scattered;
    const direct=sun*Math.max(0,sky.sun[1]),clear=direct+up[c];
    if(clear>0)down[c]*=(direct*(1-sky.cover)+cloudy)/clear;
    up[c]=cloudy;
  }
  return {...sky,up,down};
}
// The house's screens whose pictures come with its package: the Blueprint's slide and the map console's map.
export function liveScreens(source) {
  const found={};
  for(const line of source.split(/\r?\n/)) {
    const [key,...rest]=line.trim().split(/\s+/);if(key!=='monitor'&&key!=='blueprint_screen')continue;
    const f=rest.map(Number);if(f.length!==15||!f.every(Number.isFinite))throw Error('Invalid authored screen');
    const [center,right,up]=[3,6,9].map(at=>f.slice(at,at+3)),dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
    const across=right.map(v=>v/dot(right,right)),down=up.map(v=>-v/dot(up,up));
    found[key]={center,across,down,corner:center.map((v,i)=>v-.5*across[i]-.5*down[i]),
      facing:[right[1]*up[2]-right[2]*up[1],right[2]*up[0]-right[0]*up[2],right[0]*up[1]-right[1]*up[0]]};
  }
  return found;
}
// The ceiling projector: its lens, its lamp and house -> its clip space (phong_raster.cpp wall_projection): the lens looks
// +z with its film parallel to the wall, moved off its axis to where the picture lands.
export function liveProjector(source,eyeCamera) {
  const line=source.split(/\r?\n/).find(row=>row.startsWith('wall_projector '));if(!line)return null;
  const [width,height,lx,ly,lz,tx,ty,tz,halfX,halfY]=line.trim().split(/\s+/).slice(1,11).map(Number),far=tz-lz;
  if(![width,height,lx,ly,tx,ty,halfX,halfY].every(Number.isFinite)||!(far>.15))throw Error('Invalid authored projector');
  const {mvp}=eyeCamera([lx,ly,lz],[0,0,1],[-1,0,0],[0,1,0],halfX/far,halfY/far,.15,far+1);
  for(let column=0;column<4;column++) {
    mvp[4*column]-=(lx-tx)/halfX*mvp[4*column+3];
    mvp[4*column+1]-=(ty-ly)/halfY*mvp[4*column+3];
  }
  return {width,height,lens:[lx,ly,lz],lamp:18,matrix:mvp};
}
// The sky behind the scene: phong_raster.cpp draw_sky's own program, in this language's words.
const SKY_VERTEX=`#version 300 es
precision highp float;precision highp int;precision highp sampler2D;
out vec2 vNdc;
void main() {
    vec2 corner = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    vNdc = corner * 2.0 - 1.0;
    gl_Position = vec4(vNdc, 1.0, 1.0);
}`,SKY_FRAGMENT=`#version 300 es
precision highp float;precision highp int;precision highp sampler2D;
in vec2 vNdc;
out vec4 FragColor;
uniform sampler2D uSky, uClouds;
uniform vec3 uRight, uUp, uForward, uSun, uSunDisk, uCloudSun, uCloudSky;
uniform vec3 uMoon, uMoonLight, uPole, uMeridian, uWest;
uniform float uExposure, uSunCos, uMoonSin, uSidereal, uPixel;
uniform bool uLinearOutput, uHasClouds;
uint hash(uvec3 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= v >> 16u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v.x ^ v.y ^ v.z;
}
float unit_hash(uvec3 v, uint salt) { return float(hash(v + uvec3(salt, 2u * salt, 3u * salt)) >> 8u) / 16777216.0; }
// The stars: fixed on the celestial sphere (right ascension, declination), turned by the local sidereal angle.
// One possible star per cell of a 60-per-unit grid over the sphere (about 5400 stars), their magnitudes drawn so
// that the counts grow by about three times per magnitude down to 6.5, the eye's limit; each star's irradiance is
// the moon's light scaled by the magnitude difference (Sirius, -1.46, against the full moon's 0.25 lux, a factor
// of 4e-5), spread over the pixel by a Gaussian a pixel wide. Not a catalogue: these are not the real stars.
vec3 stars(vec3 d) {
    float dec = asin(clamp(dot(d, uPole), -1.0, 1.0));
    float hour = atan(dot(d, uWest), dot(d, uMeridian));
    float ra = uSidereal - hour;
    vec3 c = vec3(cos(dec) * cos(ra), cos(dec) * sin(ra), sin(dec));
    const float K = 60.0;
    vec3 cell = floor(c * K);
    vec3 total = vec3(0.0);
    for (int i = -1; i <= 1; ++i) for (int j = -1; j <= 1; ++j) for (int k = -1; k <= 1; ++k) {
        uvec3 id = uvec3(ivec3(cell) + ivec3(i, j, k) + ivec3(4096));
        if (unit_hash(id, 1u) > 0.12) continue;
        vec3 s = normalize((cell + vec3(i, j, k) + vec3(unit_hash(id, 2u), unit_hash(id, 3u), unit_hash(id, 4u))) / K);
        float magnitude = max(-1.46, 6.5 + log(max(unit_hash(id, 5u), 1e-6)) / (0.48 * 2.302585));
        float irradiance = 0.08 * 4e-5 * pow(10.0, -0.4 * (magnitude + 1.46));
        float t = unit_hash(id, 6u);
        vec3 tint = mix(vec3(0.75, 0.85, 1.15), vec3(1.15, 0.9, 0.7), t);
        float theta2 = dot(c - s, c - s);
        total += tint * irradiance * exp(-0.5 * theta2 / (uPixel * uPixel)) / (6.2831853 * uPixel * uPixel);
    }
    return total;
}
vec3 display(vec3 c) {
    vec3 lin = max(c, vec3(0.0)) * max(uExposure, 0.0);
    lin = clamp((lin * (2.51 * lin + 0.03)) / (lin * (2.43 * lin + 0.59) + 0.14), 0.0, 1.0);
    vec3 s1 = lin * 12.92;
    vec3 s2 = 1.055 * pow(lin, vec3(1.0 / 2.4)) - 0.055;
    return mix(s1, s2, step(vec3(0.0031308), lin));
}
void main() {
    vec3 d = normalize(uForward + vNdc.x * uRight + vNdc.y * uUp);
    float mu = clamp(d.y, -1.0, 1.0);
    float t = sign(mu) * sqrt(abs(mu));
    vec2 h = d.xz, s = uSun.xz;
    float hl = length(h), sl = length(s);
    float c = (hl > 1e-5 && sl > 1e-5) ? dot(h / hl, s / sl) : 1.0;
    vec3 radiance = texture(uSky, vec2(acos(clamp(c, -1.0, 1.0)) / 3.14159265, 0.5 * (t + 1.0))).rgb;
    radiance += uSunDisk * smoothstep(uSunCos - 2e-6, uSunCos + 2e-6, dot(d, uSun));
    if (mu > 0.0) {
        // Night: the stars (faded into the horizon's haze), and the moon's disc lit from the sun's side. The disc's
        // radiance spreads the moon's light (uMoonLight, a full moon's) over its solid angle, Lambertian: a full disc
        // averages it.
        radiance += stars(d) * smoothstep(0.0, 0.08, mu);
        vec3 off = d - uMoon * dot(d, uMoon);
        float r = length(off) / uMoonSin;
        if (dot(d, uMoon) > 0.0 && r < 1.0) {
            vec3 normal = (r > 0.0 ? off / length(off) * r : vec3(0.0)) - uMoon * sqrt(1.0 - r * r);
            radiance += uMoonLight * 1.5 * max(dot(normal, uSun), 0.0) * smoothstep(1.0, 0.97, r);
        }
    }
    if (uHasClouds && mu > 0.0) {
        // The cloud layer: rows by sqrt(mu), columns by the house-frame azimuth. It lets through its share of the
        // sky and the sun behind it, and adds the sun's and the sky's light it scatters toward the eye.
        vec3 cloud = texture(uClouds, vec2(atan(d.z, d.x) / 6.28318531, sqrt(mu))).rgb;
        radiance = radiance * cloud.b + cloud.r * uCloudSun + cloud.g * uCloudSky;
    }
    FragColor = uLinearOutput ? vec4(radiance, 1.0) : vec4(display(radiance), 1.0);
}`;

// The surfaces table from the material table (phong_raster.cpp live_surfaces): eight numbers a material.
export function liveSurfaces(pbr) {
  if(!pbr.length||pbr.length%16)throw Error('Invalid native material table');
  const rows=new Float32Array(pbr.length/2),clamp=(v,low,high)=>Math.min(high,Math.max(low,v));
  for(let m=0;m*16<pbr.length;m++) {
    const v=pbr.subarray(m*16,m*16+16),at=m*8,brightest=Math.max(v[8],v[9],v[10],1);
    for(let c=0;c<3;c++){rows[at+c]=v[c];rows[at+4+c]=Math.max(v[8+c],0)/brightest;}
    rows[at+3]=v[5]<=0&&v[7]>=1?1:clamp(Math.max(v[7],1-v[5]),.08,.9);
    rows[at+7]=clamp(1-v[3],0,1)**1.5;
  }
  return rows;
}
// The lamps strongest first, and how many of them need shadow pictures (live_order_lamps).
export function liveLampOrder(lamps,layers=Infinity) {
  const power=({color,strength})=>Math.max(0,strength)*Math.max(0,.2126*color[0]+.7152*color[1]+.0722*color[2]);
  const order=[...lamps].sort((a,b)=>power(b)-power(a)),all=order.reduce((sum,lamp)=>sum+power(lamp),0);
  const most=Math.min(LAMPS_SHADOWED,order.length,Math.floor(layers/6));
  let shadowed=0,left=all;while(shadowed<most&&left>all*LAMPS_REST)left-=power(order[shadowed++]);
  return {order,shadowed};
}
// The lamp box's lamps (live_fill_lamps): place and emitter size, light and first shadow picture, or -1.
export function liveLampRows(lamps,shadowed=0) {
  return new Float32Array(lamps.flatMap(({pos,color,strength},i)=>
    [...pos,Math.max(strength,0)*.0795774715,...color.map(value=>value*strength),i<shadowed?6*i:-1]));
}

export function createLiveShaderPass(gl,{name,texts,studio,scene,source,pbr,createSunShadow,sunMatrix:sunMatrixOf,eyeCamera,moveLamps:carry,picture,redraw}) {
  const [vertex,fragment,fullscreen,lampText,screenVertex,screenLinear,screenLayers,inkText]=texts,cartoon=name==='cartoon';
  const textures=[],framebuffers=[],programs=[];
  const program=(v,f)=>{const made=studio.program(v,f);programs.push(made);return made;};
  const framebuffer=()=>{const made=gl.createFramebuffer();framebuffers.push(made);return made;};
  const texture=(unit,target,filter)=>{
    const made=gl.createTexture();textures.push(made);gl.activeTexture(gl.TEXTURE0+unit);gl.bindTexture(target,made);
    gl.texParameteri(target,gl.TEXTURE_MIN_FILTER,filter);gl.texParameteri(target,gl.TEXTURE_MAG_FILTER,filter);
    gl.texParameteri(target,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);gl.texParameteri(target,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
    return made;
  };
  const table=(unit,rows)=>{
    const width=256,height=Math.max(1,Math.ceil(rows.length/4/width)),padded=new Float32Array(width*height*4);padded.set(rows);
    texture(unit,gl.TEXTURE_2D,gl.NEAREST);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA32F,width,height,0,gl.RGBA,gl.FLOAT,padded);
  };
  const setter=made=>{
    const places=new Map(),place=key=>{if(!places.has(key))places.set(key,gl.getUniformLocation(made,key));return places.get(key);};
    return {use:()=>gl.useProgram(made),int:(key,v)=>gl.uniform1i(place(key),v),num:(key,v)=>gl.uniform1f(place(key),v),
      two:(key,v)=>gl.uniform2f(place(key),v[0],v[1]),three:(key,v)=>gl.uniform3f(place(key),v[0],v[1],v[2]),
      matrix:(key,v)=>gl.uniformMatrix4fv(place(key),false,v)};
  };
  if(!gl.getExtension('EXT_color_buffer_float'))throw Error('This GPU cannot draw the lamp box the live shaders read');
  const main=program(vertex,fragment),put=setter(main),low=scene.low.map(v=>v-.5),size=scene.high.map((v,i)=>Math.max(1,v-scene.low[i]+1));
  let sunMatrix=sunMatrixOf(scene.sun.direction,scene.low,scene.high),aimed=scene.sun.direction;
  const depths={matrixName:'uViewProj',poseUnit:UNIT.poses,compare:true};
  const wall=liveProjector(source,eyeCamera);
  const sun=createSunShadow(gl,studio,vertex,sunMatrix,{...depths,unit:UNIT.sun,layers:wall?2:1});
  const wallShadow=wall&&createSunShadow(gl,studio,vertex,wall.matrix,{...depths,unit:UNIT.sun,beside:sun});
  // The house seen straight down: what has open sky above it.
  const openMatrix=sunMatrixOf([0,-1,0],scene.low,scene.high);
  const open=createSunShadow(gl,studio,vertex,openMatrix,{...depths,unit:UNIT.open,texels:1024});
  table(UNIT.surfaces,liveSurfaces(pbr));

  // The lamp box: every lamp of the house summed into 128 x 40 x 128 cells, and the open sky over each. It is filled
  // again only when the standing house changes or the lamps' shadow pictures are whole, or a lamp's stand is moved.
  const {order:lamps,shadowed}=liveLampOrder(scene.lights.slice(1),gl.getParameter(gl.MAX_ARRAY_TEXTURE_LAYERS)),boxes=[];
  for(const unit of [UNIT.light,UNIT.aim]) {
    boxes.push(texture(unit,gl.TEXTURE_3D,gl.LINEAR));gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_WRAP_R,gl.CLAMP_TO_EDGE);
    gl.texStorage3D(gl.TEXTURE_3D,1,gl.RGBA16F,...BOX_CELLS);
  }
  const boxTarget=framebuffer(),empty=gl.createVertexArray(),fill=setter(program(fullscreen,lampText));
  const far=Math.hypot(...scene.high.map((v,i)=>v-scene.low[i]))+1;
  table(UNIT.lamps,new Float32Array(Math.max(8,lamps.length*8)));const lampTable=textures.at(-1);
  fill.use();fill.int('uLamps',UNIT.lamps);fill.int('uSkyDepth',UNIT.open);fill.int('uLampShadows',UNIT.lampShadows);
  fill.int('uLampCount',lamps.length);fill.three('uLampBoxLow',low);fill.three('uLampBoxSize',size);
  fill.matrix('uSkyView',openMatrix);fill.num('uSkyStep',.5);fill.two('uShadowPlanes',[LAMP_NEAR,far]);
  const fillBox=withShadows=>{
    const rows=liveLampRows(lamps,withShadows?shadowed:0),padded=new Float32Array(256*Math.max(1,Math.ceil(rows.length/1024))*4);padded.set(rows);
    gl.activeTexture(gl.TEXTURE0+UNIT.lamps);gl.bindTexture(gl.TEXTURE_2D,lampTable);
    gl.texSubImage2D(gl.TEXTURE_2D,0,0,0,256,padded.length/1024,gl.RGBA,gl.FLOAT,padded);
    fill.use();fill.int('uShadowedLamps',+withShadows);
    gl.bindVertexArray(empty);gl.bindFramebuffer(gl.FRAMEBUFFER,boxTarget);gl.viewport(0,0,BOX_CELLS[0],BOX_CELLS[1]);
    gl.disable(gl.DEPTH_TEST);gl.disable(gl.BLEND);gl.depthMask(false);
    for(let layer=0;layer<BOX_CELLS[2];layer++) {
      boxes.forEach((box,i)=>gl.framebufferTextureLayer(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0+i,box,0,layer));
      if(!layer) {
        gl.drawBuffers([gl.COLOR_ATTACHMENT0,gl.COLOR_ATTACHMENT1]);
        if(gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE)throw Error('Live lamp box framebuffer is incomplete');
      }
      fill.num('uLayer',(layer+.5)/BOX_CELLS[2]);gl.drawArrays(gl.TRIANGLES,0,3);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER,null);gl.depthMask(true);gl.enable(gl.DEPTH_TEST);
    // A surface reads the box a little off itself: 0.2 m, or a whole cell when the box holds shadows, so that the cells
    // it reads all lie on its own side of a thin wall.
    put.use();put.three('uLampReadOff',withShadows?BOX_CELLS.map(cells=>1/cells):size.map(v=>.2/v));
  };

  // The lamps' shadow pictures, while the SHADOWS switch is on FULL (live_lamp_shadows): six square views from each
  // shadowed lamp of what stands still, a few a frame, the strongest lamps first. The box keeps what it holds until the set is whole.
  let shadowPictures=null,shadowTarget=null,shadowDepth=null,shadowFace=-1,shadowWhole=false,wantShadows=false,boxStale=true;
  const FACES=[[[1,0,0],[0,0,1],[0,1,0]],[[-1,0,0],[0,0,-1],[0,1,0]],[[0,1,0],[1,0,0],[0,0,1]],[[0,-1,0],[-1,0,0],[0,0,1]],
    [[0,0,1],[-1,0,0],[0,1,0]],[[0,0,-1],[1,0,0],[0,1,0]]],WIDE=Math.tan(55*Math.PI/180);
  const lampPictures=(casters,seenBy)=>{
    if(!shadowPictures) {
      shadowPictures=texture(UNIT.lampShadows,gl.TEXTURE_2D_ARRAY,gl.NEAREST);
      gl.texStorage3D(gl.TEXTURE_2D_ARRAY,1,gl.DEPTH_COMPONENT16,LAMP_PICTURE,LAMP_PICTURE,6*shadowed);
      shadowTarget=framebuffer();shadowDepth=setter(program(vertex,'#version 300 es\nprecision highp float;\nvoid main(){}'));
      shadowDepth.use();shadowDepth.int('uPoseRows',UNIT.poses);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER,shadowTarget);gl.viewport(0,0,LAMP_PICTURE,LAMP_PICTURE);shadowDepth.use();
    gl.enable(gl.DEPTH_TEST);gl.depthFunc(gl.LESS);gl.depthMask(true);gl.disable(gl.BLEND);gl.disable(gl.CULL_FACE);
    gl.enable(gl.POLYGON_OFFSET_FILL);gl.polygonOffset(2,4);
    for(const end=Math.min(6*shadowed,shadowFace+LAMP_FACES_A_FRAME);shadowFace<end;shadowFace++) {
      gl.framebufferTextureLayer(gl.FRAMEBUFFER,gl.DEPTH_ATTACHMENT,shadowPictures,0,shadowFace);
      gl.drawBuffers([gl.NONE]);gl.readBuffer(gl.NONE);gl.clear(gl.DEPTH_BUFFER_BIT);
      const view=eyeCamera(lamps[Math.floor(shadowFace/6)].pos,...FACES[shadowFace%6],WIDE,WIDE,LAMP_NEAR,far);
      shadowDepth.matrix('uViewProj',view.mvp);casters.drawStillSeen(seenBy(view));
    }
    gl.disable(gl.POLYGON_OFFSET_FILL);gl.bindFramebuffer(gl.FRAMEBUFFER,null);
    if(shadowFace===6*shadowed){shadowFace=-1;shadowWhole=boxStale=true;}
  };

  // The sky, once the house has sent one.
  let sky=null,panel=null;const off=layer=>LIVE_LAYERS[panel?.layers??0]===layer;
  let heavens=null;
  const skyPicture=(unit,width,height,internal,format,data,wrap)=>{
    const made=heavens?.[unit]??texture(unit,gl.TEXTURE_2D,gl.LINEAR);
    gl.activeTexture(gl.TEXTURE0+unit);gl.bindTexture(gl.TEXTURE_2D,made);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,wrap);
    gl.texImage2D(gl.TEXTURE_2D,0,internal,width,height,0,format,gl.FLOAT,data);return made;
  };
  const skyLoad=()=>{
    if(!heavens)heavens={put:cartoon?null:setter(program(SKY_VERTEX,SKY_FRAGMENT))};
    if(!cartoon) {
      heavens[UNIT.sky]=skyPicture(UNIT.sky,32,64,gl.RGB16F,gl.RGB,sky.texels,gl.CLAMP_TO_EDGE);
      if(sky.clouds)heavens[UNIT.clouds]=skyPicture(UNIT.clouds,128,32,gl.RGBA16F,gl.RGBA,sky.clouds.texels,gl.REPEAT);
    }
    // The sun as the heavens say it. Its shadow is drawn again once it has turned a quarter of a degree, about a minute:
    // that moves the shadow of something ten metres up by four centimetres, one texel of the picture.
    const turned=sky.light[0]*aimed[0]+sky.light[1]*aimed[1]+sky.light[2]*aimed[2];
    if(turned<Math.cos(Math.PI/720)){aimed=sky.light;sunMatrix=sunMatrixOf(aimed,scene.low,scene.high);sun.aim(sunMatrix);}
    put.use();put.matrix('uSunShadow',sunMatrix);put.three('uSunDir',sky.light.map(v=>-v));
    put.three('uSunColor',scene.sun.lamp.color.map((v,c)=>v*sky.color[c]*sky.intensity));
    put.three('uSkyUp',sky.up);put.three('uSkyDown',sky.down);put.num('uHazeDensity',.004);
    skyDue=false;
  };
  let skyDue=false;
  const drawSky=camera=>{
    const p=heavens.put,turn=Math.PI/180,h=sky.heading*turn,phi=sky.latitude*turn,moonRadius=.259*turn;
    const moonlight=.08/(2*Math.PI*(1-Math.cos(moonRadius))),moonlit=sky.sun[1]<=0&&sky.moon[1]>0,north=[Math.sin(h),0,Math.cos(h)];
    p.use();p.int('uSky',UNIT.sky);p.int('uClouds',sky.clouds?UNIT.clouds:UNIT.sky);p.int('uHasClouds',+!!sky.clouds);
    p.three('uCloudSun',sky.color.map(v=>sky.sun[1]>0?v:0));p.three('uCloudSky',sky.irradiance);
    p.three('uMoon',sky.moon);p.three('uMoonLight',sky.color.map(v=>moonlight*(moonlit?v:1)));p.num('uMoonSin',Math.sin(moonRadius));
    p.three('uPole',north.map((v,i)=>v*Math.cos(phi)+(i===1)*Math.sin(phi)));
    p.three('uMeridian',north.map((v,i)=>-v*Math.sin(phi)+(i===1)*Math.cos(phi)));p.three('uWest',[Math.cos(h),0,-Math.sin(h)]);
    p.num('uSidereal',sky.sidereal*turn);p.num('uPixel',2*camera.ty/camera.height);
    p.three('uRight',camera.right.map(v=>v*camera.tx));p.three('uUp',camera.up.map(v=>v*camera.ty));p.three('uForward',camera.forward);
    const long=Math.hypot(...sky.sun);p.three('uSun',sky.sun.map(v=>v/long));p.three('uSunDisk',sky.disk);
    p.num('uSunCos',Math.cos(.2667*turn));p.num('uExposure',1);p.int('uLinearOutput',0);
    // After the solid surfaces and at the far plane: only the pixels they left open are worked out.
    gl.depthFunc(gl.LEQUAL);gl.depthMask(false);gl.bindVertexArray(empty);gl.drawArrays(gl.TRIANGLES,0,3);gl.depthMask(true);gl.depthFunc(gl.LESS);
  };

  // The screens, each its own quad over the face its mesh drew, lit by its own picture (live_screens).
  const screens=liveScreens(source),shown=[];
  const showScreen=(surface,file,internal,layered)=>{
    if(!surface)return;
    void picture(file).then(image=>{
      if(!image||closed)return;
      shown.push({surface,image,internal,layered});redraw();
      // The Blueprint's display goes to the ceiling projector too, at the projector's size.
      if(wall&&surface===screens.blueprint_screen)void createImageBitmap(image,{resizeWidth:wall.width,resizeHeight:wall.height,resizeQuality:'high'})
        .then(slide=>{if(closed)slide.close?.();else{wallSlide=slide;redraw();}});
    });
  };
  let closed=false,wallSlide=null;
  const wallLoad=()=>{
    texture(UNIT.wall,gl.TEXTURE_2D,gl.LINEAR);
    gl.texImage2D(gl.TEXTURE_2D,0,gl.SRGB8_ALPHA8,wall.width,wall.height,0,gl.RGBA,gl.UNSIGNED_BYTE,wallSlide);wallSlide.close?.();wallSlide=null;
    put.use();put.matrix('uWallProj',wall.matrix);put.int('uWallFlip',0);put.three('uWallLamp',wall.lens);
    put.three('uWallColor',[wall.lamp,wall.lamp,wall.lamp]);put.num('uWallSoft',wall.lamp*.0795774715);put.int('uWallOn',1);
  };
  showScreen(screens.blueprint_screen,'blueprint-projection.bmp',gl.RGBA8,false);
  showScreen(screens.monitor,'map-screen.bmp',gl.SRGB8_ALPHA8,true);
  const loadScreen=screen=>{
    const {width,height}=screen.image;
    screen.made=texture(UNIT.picture,gl.TEXTURE_2D,gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR_MIPMAP_LINEAR);
    gl.texImage2D(gl.TEXTURE_2D,0,screen.internal,width,height,0,gl.RGBA,gl.UNSIGNED_BYTE,screen.image);gl.generateMipmap(gl.TEXTURE_2D);
    screen.image.close?.();screen.image=null;
    screen.put=setter(program(screenVertex,screen.layered?screenLayers:screenLinear));screen.put.use();
    screen.put.int('uPicture',UNIT.picture);screen.put.num('uPictureGain',1);screen.put.int('uLinearOutput',0);
    screen.put.three('uScreenCorner',screen.surface.corner);screen.put.three('uScreenAcross',screen.surface.across);screen.put.three('uScreenDown',screen.surface.down);
    gl.uniform4f(gl.getUniformLocation(gl.getParameter(gl.CURRENT_PROGRAM),'uPictureRect'),0,0,1,1);
    if(screen.layered) {
      // The people over the map are drawn as the house runs; the page has the map alone, uncropped.
      texture(UNIT.overlay,gl.TEXTURE_2D,gl.NEAREST);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA8,1,1,0,gl.RGBA,gl.UNSIGNED_BYTE,new Uint8Array(4));
      screen.put.int('uOverlay',UNIT.overlay);screen.put.two('uInset',[1,1]);
      gl.uniform4f(gl.getUniformLocation(gl.getParameter(gl.CURRENT_PROGRAM),'uCrop'),0,0,1,1);
    } else screen.put.int('uDecode',0);
  };
  const drawScreens=camera=>{
    if(!shown.length)return;
    gl.enable(gl.POLYGON_OFFSET_FILL);gl.polygonOffset(-2,-4);gl.depthFunc(gl.LEQUAL);gl.depthMask(false);gl.disable(gl.CULL_FACE);
    for(const screen of shown) {
      const {center,facing}=screen.surface;
      if(center.reduce((sum,v,i)=>sum+(camera.eye[i]-v)*facing[i],0)<=0)continue;
      if(screen.image)loadScreen(screen);
      gl.activeTexture(gl.TEXTURE0+UNIT.picture);gl.bindTexture(gl.TEXTURE_2D,screen.made);
      screen.put.use();screen.put.matrix('uViewProj',camera.mvp);gl.bindVertexArray(empty);gl.drawArrays(gl.TRIANGLE_STRIP,0,4);
    }
    gl.depthMask(true);gl.depthFunc(gl.LESS);gl.disable(gl.POLYGON_OFFSET_FILL);
  };

  put.use();
  for(const [key,unit] of [['uPoseRows',UNIT.poses],['uSurfaces',UNIT.surfaces],['uSunShadowMap',UNIT.sun],['uLampLight',UNIT.light],
    ['uLampAim',UNIT.aim],['uWallPicture',UNIT.wall]])put.int(key,unit);
  put.matrix('uSunShadow',sunMatrix);put.three('uLampBoxLow',low);put.three('uLampBoxPerMetre',size.map(v=>1/v));
  put.num('uHazeDensity',0);put.num('uShadowNormalOffset',.03);
  put.three('uSunDir',scene.sun.direction.map(v=>-v));put.three('uSunColor',scene.sun.lamp.color.map(v=>v*scene.sun.lamp.strength));
  put.num('uExposure',1);put.num('uSunShadowLayer',0);put.num('uShadowBias',.0005);
  put.int('uWallOn',0);put.int('uLinearOutput',0);
  // The Phong machine's switches; without them, as it starts.
  const switches=()=>{
    put.use();put.num('uLampBounce',panel?.bounce??.2);
    put.int('uShadowEnabled',+!off('shadows'));put.int('uEnableSpecular',+!off('specular'));put.int('uLampsEnabled',+!off('direct'));
    put.int('uGlow',+!off('emission'));put.int('uStudioAlbedoOnly',+off('lighting'));put.int('uSkyLight',+(!!sky&&!off('sky')&&!off('skylight')));
    if(!cartoon)return;
    const {mix,byPart=false,strength}=LIVE_MARKS[panel?.marks??0]??LIVE_MARKS[0];
    mix.forEach((value,i)=>put.num(`uShadeMarks[${i}]`,value));put.int('uMarkByCell',+byPart);put.num('uHatch',strength);
  };
  if(cartoon) {
    put.two('uBands',[.2,.62]);put.three('uShadeTint',[.42,.40,.66]);put.three('uMidTint',[.80,.80,.86]);put.three('uLitTint',[1.08,1.04,.94]);
    put.num('uPunch',1.35);put.num('uBigDots',5);put.num('uMarkSize',.3);
  }
  switches();let switched=false;

  // The cartoon's target: paint, cells and depth, drawn with samples and resolved for the ink pass to read.
  const ink=cartoon?setter(program(fullscreen,inkText)):null,read=cartoon?framebuffer():null;
  // A package made before the ink could be drawn apart puts its lines on with the paint, and the lens blurs both.
  const partedInk=cartoon&&/\buPart\b/.test(inkText);
  const inkOver=()=>{gl.disable(gl.DEPTH_TEST);gl.depthMask(false);gl.bindVertexArray(empty);gl.drawArrays(gl.TRIANGLES,0,3);
    gl.depthMask(true);gl.enable(gl.DEPTH_TEST);};
  let width=0,height=0,drawn=read;const owned={textures:[],renderbuffers:[]};
  const release=()=>{for(const made of owned.textures)gl.deleteTexture(made);for(const made of owned.renderbuffers)gl.deleteRenderbuffer(made);
    owned.textures.length=owned.renderbuffers.length=0;};
  const both=()=>gl.drawBuffers([gl.COLOR_ATTACHMENT0,gl.COLOR_ATTACHMENT1]);
  const complete=()=>{if(gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE)throw Error('Cartoon framebuffer is incomplete');};
  const parts=[[UNIT.paint,'COLOR_ATTACHMENT0','RGBA8'],[UNIT.cells,'COLOR_ATTACHMENT1','RGBA8'],[UNIT.depth,'DEPTH_ATTACHMENT','DEPTH_COMPONENT24']];
  const sampled=cartoon?framebuffer():null;
  const resize=(w,h)=>{
    if(w===width&&h===height)return;release();width=w;height=h;
    gl.bindFramebuffer(gl.FRAMEBUFFER,read);
    for(const [unit,attachment,format] of parts) {
      const made=texture(unit,gl.TEXTURE_2D,gl.NEAREST);textures.pop();owned.textures.push(made);
      gl.texStorage2D(gl.TEXTURE_2D,1,gl[format],w,h);gl.framebufferTexture2D(gl.FRAMEBUFFER,gl[attachment],gl.TEXTURE_2D,made,0);
    }
    both();complete();
    const samples=Math.min(SAMPLES,gl.getParameter(gl.MAX_SAMPLES));drawn=samples>1?sampled:read;
    if(samples>1) {
      gl.bindFramebuffer(gl.FRAMEBUFFER,sampled);
      for(const [,attachment,format] of parts) {
        const made=gl.createRenderbuffer();owned.renderbuffers.push(made);gl.bindRenderbuffer(gl.RENDERBUFFER,made);
        gl.renderbufferStorageMultisample(gl.RENDERBUFFER,samples,gl[format],w,h);
        gl.framebufferRenderbuffer(gl.FRAMEBUFFER,gl[attachment],gl.RENDERBUFFER,made);
      }
      both();complete();
    }
  };
  return {label:cartoon?'Cartoon shader':'Base shader',lights:scene.lights.length,
    // A lamp whose stand is moved lights and casts from its new place: the box is filled and its pictures made again.
    moveLamps(poses){if(carry?.(lamps,poses)){boxStale=true;shadowWhole=false;if(wantShadows&&shadowed)shadowFace=0;}},
    invalidate(still){sun.invalidate(still);wallShadow?.invalidate(still);if(still){open.invalidate(true);boxStale=true;shadowWhole=false;if(wantShadows&&shadowed)shadowFace=0;}},
    setSky(next){sky=next;skyDue=switched=true;},
    setPanel(next) {
      const full=!!next?.full_shadows&&LIVE_LAYERS[next.layers]!=='shadows'&&shadowed>0;
      if(full!==wantShadows){wantShadows=full;boxStale=true;shadowFace=full&&!shadowWhole?0:-1;}
      panel=next;switched=true;
    },
    // The light's own pictures, before the picture itself; true while some lamps' shadows are left to draw.
    prepare({casters,seenBy}) {
      if(skyDue)skyLoad();
      if(switched){switches();switched=false;}
      if(wallSlide)wallLoad();
      sun.shadow(casters.drawStill,casters.drawMoving);wallShadow?.shadow(casters.drawStill,casters.drawMoving);open.shadow(casters.drawStill,()=>{});
      if(shadowFace>=0)lampPictures(casters,seenBy);
      if(boxStale){boxStale=false;fillBox(wantShadows&&shadowWhole);}
      return shadowFace>=0;
    },
    draw(poses,camera,solids,glass) {
      const {width:w,height:h}=camera;
      if(gl.canvas.width!==w)gl.canvas.width=w;if(gl.canvas.height!==h)gl.canvas.height=h;
      if(cartoon)resize(w,h);
      const output=camera.output??null;
      gl.bindFramebuffer(gl.FRAMEBUFFER,cartoon?drawn:output);gl.viewport(0,0,w,h);
      gl.enable(gl.DEPTH_TEST);gl.depthFunc(gl.LESS);gl.depthMask(true);gl.disable(gl.BLEND);
      // The cartoon's paint starts empty: the ink pass paints its sky where nothing was drawn.
      if(cartoon)gl.clearColor(0,0,0,0);else gl.clearColor(.035,.075,.12,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
      put.use();poses.bind();put.matrix('uViewProj',camera.mvp);put.three('uEye',camera.eye);
      put.three('uHazeColor',cartoon?[.74,.86,.97]:sky?sky.up.map(v=>v/Math.PI):[0,0,0]);put.num('uSolid',1);
      const detail=h/720;if(cartoon)put.num('uHatchPitch',Math.max(3,7*detail));
      // Faces turned away are culled, as the native raster culls them.
      gl.enable(gl.CULL_FACE);solids();
      if(cartoon)gl.drawBuffers([gl.COLOR_ATTACHMENT0,gl.NONE]);
      else if(sky&&!off('sky')&&!off('background')){gl.disable(gl.CULL_FACE);drawSky(camera);}
      drawScreens(camera);
      put.use();gl.enable(gl.CULL_FACE);
      put.num('uSolid',0);gl.enable(gl.BLEND);gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA);gl.depthMask(false);if(!off('glass'))glass();
      gl.depthMask(true);gl.disable(gl.BLEND);gl.disable(gl.CULL_FACE);
      if(!cartoon)return;
      both();
      if(drawn!==read) {
        // Paint and cells are resolved one at a time; the depth goes with the first.
        gl.bindFramebuffer(gl.READ_FRAMEBUFFER,drawn);gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER,read);
        for(let i=0;i<2;i++) {
          gl.readBuffer(gl.COLOR_ATTACHMENT0+i);gl.drawBuffers(i?[gl.NONE,gl.COLOR_ATTACHMENT1]:[gl.COLOR_ATTACHMENT0,gl.NONE]);
          gl.blitFramebuffer(0,0,w,h,0,0,w,h,gl.COLOR_BUFFER_BIT|(i?0:gl.DEPTH_BUFFER_BIT),gl.NEAREST);
        }
        gl.readBuffer(gl.COLOR_ATTACHMENT0);both();
      }
      const lines=output&&partedInk;
      if(output) {
        // Under a lens the paint goes to its target with its depth, and the lines come over what the lens gives back.
        gl.bindFramebuffer(gl.READ_FRAMEBUFFER,read);gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER,output);
        gl.blitFramebuffer(0,0,w,h,0,0,w,h,gl.DEPTH_BUFFER_BIT,gl.NEAREST);
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER,output);
      ink.use();ink.int('uPart',lines?1:0);ink.int('uPaint',UNIT.paint);ink.int('uCells',UNIT.cells);ink.int('uDepth',UNIT.depth);
      ink.two('uPixel',[1/w,1/h]);ink.two('uPlanes',[camera.near,camera.far]);ink.num('uLine',Math.min(4,Math.max(.5,detail)));
      ink.num('uWobble',.8*detail);ink.num('uBoil',0);ink.num('uInkReach',16);ink.num('uCellInk',.5);
      ink.three('uInk',[.06,.05,.10]);ink.three('uSkyLow',[.74,.88,.98]);ink.three('uSkyHigh',[.22,.52,.95]);
      inkOver();
    },
    // After the lens: the cartoon's lines, sharp over the blurred paint.
    finish() {
      if(!partedInk)return;
      gl.bindFramebuffer(gl.FRAMEBUFFER,null);gl.viewport(0,0,width,height);
      ink.use();ink.int('uPart',2);gl.enable(gl.BLEND);gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA);inkOver();gl.disable(gl.BLEND);
    },
    ownSamples:cartoon,
    close(){closed=true;for(const screen of shown)screen.image?.close?.();release();wallSlide?.close?.();wallShadow?.dispose();sun.dispose();open.dispose();for(const made of textures)gl.deleteTexture(made);for(const made of framebuffers)gl.deleteFramebuffer(made);
      gl.deleteVertexArray(empty);for(const made of programs)gl.deleteProgram(made);}};
}
