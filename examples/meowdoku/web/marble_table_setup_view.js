// Table setup view: a top-down orthographic camera over the product stage
// table, which is the light table, plus an optical-breadboard grid. A view
// only; nothing here is authored or saved state.
export const TABLE_SETUP_DEFAULT_TOP_Y = -1;
export const TABLE_SETUP_GRID_PITCHES_MM = Object.freeze({'25.4':25.4,'25':25});
export const TABLE_SETUP_DEFAULT_PITCH_MM = 25.4;
export const TABLE_SETUP_ZOOM_LIMITS = Object.freeze({min:.5,max:64});
export const TABLE_SETUP_MARGIN = 1.05;
export const TABLE_SETUP_MAX_LINES_PER_AXIS = 2048;

const finitePositive=(v,name)=>{if(!Number.isFinite(v)||v<=0)throw new RangeError(`Table setup ${name} must be positive and finite`);return v;};
const clamp=(v,lo,hi)=>Math.max(lo,Math.min(hi,v));
export const clampTableSetupZoom=zoom=>{
  if(!Number.isFinite(zoom))throw new RangeError('Table setup zoom must be finite');
  return clamp(zoom,TABLE_SETUP_ZOOM_LIMITS.min,TABLE_SETUP_ZOOM_LIMITS.max);
};
// The pan point (x,z) stays on the tabletop.
export const clampTableSetupPan=(pan,{width,length})=>{
  if(!Array.isArray(pan)||pan.length!==2||!pan.every(Number.isFinite))throw new RangeError('Table setup pan must be two finite numbers');
  return [clamp(pan[0],-width/2,width/2),clamp(pan[1],-length/2,length/2)];
};

// Same convention as the Studio perspective(): column-major, clip z in [-1,1], camera looks down -z.
export function orthographic(left,right,bottom,top,near,far) {
  if(!(right>left)||!(top>bottom)||!(far>near))throw new RangeError('Invalid orthographic volume');
  return new Float32Array([2/(right-left),0,0,0, 0,2/(top-bottom),0,0, 0,0,-2/(far-near),0,
    -(right+left)/(right-left),-(top+bottom)/(top-bottom),-(far+near)/(far-near),1]);
}
// Column-major look-at view matrix (vertical looking is allowed because the up vector is given).
export function lookAtMatrix(eye,target,up) {
  const z=eye.map((v,i)=>v-target[i]),zl=Math.hypot(...z);
  if(zl<=0)throw new RangeError('Camera eye and target must differ');
  z.forEach((v,i)=>z[i]=v/zl);
  const x=[up[1]*z[2]-up[2]*z[1],up[2]*z[0]-up[0]*z[2],up[0]*z[1]-up[1]*z[0]],xl=Math.hypot(...x);
  if(xl<1e-9)throw new RangeError('Camera up is parallel to the view direction');
  x.forEach((v,i)=>x[i]=v/xl);
  const y=[z[1]*x[2]-z[2]*x[1],z[2]*x[0]-z[0]*x[2],z[0]*x[1]-z[1]*x[0]];
  const dot=v=>-v.reduce((s,n,i)=>s+n*eye[i],0);
  return new Float32Array([x[0],y[0],z[0],0,x[1],y[1],z[1],0,x[2],y[2],z[2],0,dot(x),dot(y),dot(z),1]);
}

// table: {width (X), length (Z)} in Studio units, centred on the origin; the top face is at topY.
// Screen up is -Z (the back of the table); screen right is +X. The whole top fits at zoom 1.
export function tableSetupView({table,aspect,pan=[0,0],zoom=1,topY=TABLE_SETUP_DEFAULT_TOP_Y,clearance}={}) {
  const width=finitePositive(table?.width,'width'),length=finitePositive(table?.length,'length');
  finitePositive(aspect,'aspect');
  const z=clampTableSetupZoom(zoom),p=clampTableSetupPan(pan,{width,length});
  const baseHalfHeight=Math.max(length/2*TABLE_SETUP_MARGIN,width/2*TABLE_SETUP_MARGIN/aspect);
  const halfHeight=baseHalfHeight/z,halfWidth=halfHeight*aspect;
  const height=clearance??Math.max(width,length)+2;
  const eye=[p[0],topY+height,p[1]],target=[p[0],topY,p[1]],up=[0,0,-1];
  const near=.01,far=height+30;
  return {eye,target,up,pan:p,zoom:z,halfWidth,halfHeight,near,far,
    viewMatrix:lookAtMatrix(eye,target,up),
    projection:orthographic(-halfWidth,halfWidth,-halfHeight,halfHeight,near,far),
    // Studio units per canvas pixel for a canvas of the given height in pixels.
    unitsPerPixel:heightPx=>2*halfHeight/finitePositive(heightPx,'canvas height')};
}
// Table-plane point under a normalised canvas position (0..1, y downward) for a view returned above.
export function tableSetupPointAt(view,u,v) {
  return [view.target[0]+(2*u-1)*view.halfWidth,view.target[2]+(2*v-1)*view.halfHeight];
}
// A drag of (dxPx,dyPx) pixels moves the table with the cursor: the pan point moves opposite.
// view gives the pixel scale (the last drawn frame); pan is the current pan state, which can be ahead
// of view.pan when several pointer moves arrive before the next draw. It defaults to view.pan.
export function panByPixels(view,{table,dxPx,dyPx,canvasHeightPx,pan=view.pan}) {
  const s=view.unitsPerPixel(canvasHeightPx);
  return clampTableSetupPan([pan[0]-dxPx*s,pan[1]-dyPx*s],table);
}
export const zoomByWheel=(zoom,deltaY)=>clampTableSetupZoom(zoom*Math.exp(-deltaY*.001));

export function gridPitchUnits(unitMm,pitchMm=TABLE_SETUP_DEFAULT_PITCH_MM) {
  return finitePositive(pitchMm,'pitch')/finitePositive(unitMm,'unit size');
}
// Grid lines are on multiples of the pitch from the table centre, clipped to the tabletop.
// Returns the line positions per axis and, per line, its two end points [x0,z0,x1,z1].
export function tableGrid({table,unitMm,pitchMm=TABLE_SETUP_DEFAULT_PITCH_MM}) {
  const width=finitePositive(table?.width,'width'),length=finitePositive(table?.length,'length');
  const pitch=gridPitchUnits(unitMm,pitchMm),eps=pitch*1e-9;
  const axis=extent=>{
    const n=Math.floor((extent/2+eps)/pitch);
    if(2*n+1>TABLE_SETUP_MAX_LINES_PER_AXIS)throw new RangeError('Grid pitch is too fine for this table');
    return Array.from({length:2*n+1},(_,i)=>(i-n)*pitch);
  };
  const xs=axis(width),zs=axis(length),hw=width/2,hl=length/2,segments=[];
  for(const x of xs)segments.push([x,-hl,x,hl]);
  for(const z of zs)segments.push([-hw,z,hw,z]);
  return {pitch,xs,zs,segments};
}
export function snapToGrid(x,z,{table,unitMm,pitchMm=TABLE_SETUP_DEFAULT_PITCH_MM}) {
  if(!Number.isFinite(x)||!Number.isFinite(z))throw new RangeError('Snap needs finite coordinates');
  const pitch=gridPitchUnits(unitMm,pitchMm),limit=extent=>Math.floor((extent/2+pitch*1e-9)/pitch)*pitch;
  const snap=(v,extent)=>{const m=limit(extent);return Math.round(clamp(v,-m,m)/pitch)*pitch+0;};
  return [snap(x,table.width),snap(z,table.length)];
}
// Grid lines as thin rectangles [x0,z0,x1,z1] of the given world width, clipped to the tabletop, for
// renderers with no line primitive. Crossings overlap exactly (same plane, same material).
export function tableGridRects({table,unitMm,pitchMm=TABLE_SETUP_DEFAULT_PITCH_MM,lineWidth}) {
  finitePositive(lineWidth,'line width');
  const {xs,zs}=tableGrid({table,unitMm,pitchMm}),hw=table.width/2,hl=table.length/2,h=lineWidth/2,rects=[];
  for(const x of xs)rects.push([Math.max(-hw,x-h),-hl,Math.min(hw,x+h),hl]);
  for(const z of zs)rects.push([-hw,Math.max(-hl,z-h),hw,Math.min(hl,z+h)]);
  return rects;
}
