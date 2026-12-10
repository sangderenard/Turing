// Authored data shared by the existing gobo solids and backdrop sheets.
// No colors, spectra, lights, fetching or renderer live here. Cells select
// canonical material names; null is absent geometry, not transparent paint.
import {qrMatrix} from './tipjar.js';
import {qrWallLayout} from './qr_wall.js';
export const MAX_STUDIO_GRID_AXIS = 64;
export const MAX_STUDIO_GRID_CELLS = 1024;

// Surface markings are authored in normalized panel coordinates, with physical
// size supplied by the existing gobo/backdrop. This is material geometry, not
// a screen texture, light or replacement material table.
export function validateStudioArtwork(value, materialNames) {
  if(value===undefined)return undefined;
  if(!value||value.version!==1||!Array.isArray(value.rectangles)||value.rectangles.length>2048||
      Object.keys(value).some(k=>!['version','rectangles'].includes(k)))throw Error('Artwork needs version 1 and at most 2048 material rectangles');
  const names=new Set(materialNames),seen=new Set();
  const rectangles=value.rectangles.map(rect=>{
    if(!rect||typeof rect.id!=='string'||!rect.id||rect.id.length>96||seen.has(rect.id))throw Error('Artwork needs unique rectangle identities');
    seen.add(rect.id);
    if(!names.has(rect.material))throw Error('Unknown artwork material');
    // Optional angle (radians, in the card plane, about the rectangle's centre): radial strokes
    // such as the line chart's star. Omitted or 0 keeps the original axis-aligned rectangle.
    const angle=rect.angle??0;
    if(!Number.isFinite(angle)||Math.abs(angle)>Math.PI)throw Error('Artwork angle must be finite radians in [-pi, pi]');
    const halfX=(Math.abs(rect.width*Math.cos(angle))+Math.abs(rect.height*Math.sin(angle)))/2,
      halfY=(Math.abs(rect.width*Math.sin(angle))+Math.abs(rect.height*Math.cos(angle)))/2;
    if(Object.keys(rect).some(k=>!['id','x','y','width','height','material','angle'].includes(k))||
        !['x','y','width','height'].every(k=>Number.isFinite(rect[k]))||rect.width<=0||rect.height<=0||
        Math.abs(rect.x)+halfX>0.5+1e-12||Math.abs(rect.y)+halfY>0.5+1e-12)
      throw Error('Artwork rectangles must fit the normalized panel [-0.5, 0.5]');
    return {id:rect.id,x:rect.x,y:rect.y,width:rect.width,height:rect.height,material:rect.material,...(angle?{angle}:{})};
  });
  return {version:1,rectangles};
}

export function studioArtworkFaces(artwork,width,height,ids,point,normal,onPart) {
  const faces=[];
  for(const r of artwork.rectangles) {
    const x=r.x*width,y=r.y*height,w=r.width*width/2,h=r.height*height/2,material=ids[r.material];
    if(!Number.isInteger(material)||material<0)throw Error('Unknown artwork material ID');
    // Rotation is in the physical card plane (so a square card's spokes stay true radii).
    const cs=Math.cos(r.angle??0),sn=Math.sin(r.angle??0),corner=(dx,dy)=>point([x+dx*cs-dy*sn,y+dx*sn+dy*cs,0]);
    const a=corner(-w,-h),b=corner(w,-h),c=corner(w,h),d=corner(-w,h);
    const part=[[a,b,c,material,[normal,normal,normal]],[a,c,d,material,[normal,normal,normal]]];
    faces.push(...part);onPart?.({id:r.id,construction:'planar-sheet',closed:false,convex:true,faces:part});
  }
  return faces;
}

// A 64 mm square reference card: central 2 mm squares, heavier 8 mm lines,
// canonical non-emissive material swatches and public QR payloads.
// Use width/height = 64 / (Studio unit in mm) to retain the stated scale.
export function studioGraphPaperArtwork() {
  const rectangles=[],black='black_matte_paint';
  const add=(id,x,y,width,height,material=black)=>rectangles.push({id,x,y,width,height,material});
  // Split horizontals at verticals: no coplanar overlaps or material ambiguity.
  const xs=Array.from({length:17},(_,i)=>({x:(i-8)/32,width:i%4===0?.002:.001}));
  for(const [i,line] of xs.entries())add(`grid-v-${i}`,line.x,0,line.width,.876);
  for(let row=0;row<=28;row++)for(let col=0;col<16;col++) {
    const a=xs[col].x+xs[col].width/2,b=xs[col+1].x-xs[col+1].width/2;
    add(`grid-h-${row}-${col}`,(a+b)/2,(row-14)/32,b-a,row%4===2?.002:.001);
  }
  const payloads=['STUDIO;2mm;L','STUDIO;2mm;R'];
  for(const [side,text] of payloads.entries()) {
    const layout=qrWallLayout(qrMatrix(text)),size=.24,cx=side?.375:-.375,cy=side?-.28:.28,pitch=size/layout.total;
    // Existing QR encoder and standard four-module quiet zone are authoritative.
    for(let row=0;row<layout.total;row++)for(let col=0;col<layout.total;) {
      if(!layout.cells[row*layout.total+col].dark){col++;continue;}
      const start=col;while(col<layout.total&&layout.cells[row*layout.total+col].dark)col++;
      add(`qr-${side}-r${row}-c${start}`,cx-size/2+(start+col)*pitch/2,cy+size/2-(row+.5)*pitch,(col-start)*pitch,pitch);
    }
  }
  // The calibration_* catalog entries are emitters, not reflective inks.
  // Use the real surface palette unchanged; this is not a certified color chart.
  const swatches=['heart','marble_cat_eye_green','marble_cat_eye_blue','marble_cat_eye_amber',
    'metal_copper','metal_oxidized_copper','black_matte_paint','white_plaster'];
  swatches.forEach((material,i)=>add(`swatch-${i}`,i<4?-.375:.375,(1.5-i%4)*.055,.18,.045,material));
  for(let i=0;i<16;i+=2)add(`scale-2mm-${i}`,(i-7.5)/32,-.473,1/32,.018);
  return {artwork:{version:1,rectangles},reference:{widthMm:64,heightMm:64,squarePitchMm:2,majorPitchMm:8,
    qrPayloads:payloads,quietModules:4,swatches,role:'reflective-reference-card'}};
}

// A reflective 64 mm exposure reference. Material changes are on the same
// authored surface that the existing Phong and ray scene builders consume.
// The grid approximates rings without overlapping coplanar artwork faces.
export function studioExposureTargetArtwork() {
  const axis=33,rectangles=[];
  // The invisible NIR QR spans the complete visible chart. Each cell is one
  // surface with its ordinary paint; dark QR modules select an otherwise
  // identical native spectral-emitter variant of that paint.
  const qr=qrWallLayout(qrMatrix('STUDIO-EXPOSURE-v1'));
  if(qr.total!==33)throw Error('Exposure target QR layout changed');
  const swatches={right:'reference_red_matte',left:'reference_green_matte',
    top:'reference_blue_matte',bottom:'reference_yellow_matte'};
  for(let row=0;row<axis;row++)for(let col=0;col<axis;col++){
    const x=(col+.5)/axis-.5,y=.5-(row+.5)/axis,r=Math.hypot(x,y);
    let material='white_plaster';
    if(r<.11)material='black_matte_paint';
    else if(r<.23)material='reference_gray18_matte';
    else if(r<.34)material='white_plaster';
    else if(r>=.42&&r<.49)material='black_matte_paint';
    if(Math.abs(y)<.047&&x>.34&&x<.42)material=swatches.right;
    if(Math.abs(y)<.047&&x<-.34&&x>-.42)material=swatches.left;
    if(Math.abs(x)<.047&&y>.34&&y<.42)material=swatches.top;
    if(Math.abs(x)<.047&&y<-.34&&y>-.42)material=swatches.bottom;
    if(qr.cells[row*axis+col].dark)material+='__nir850';
    rectangles.push({id:`exposure-r${row}-c${col}`,x,y,width:1/axis,height:1/axis,material});
  }
  return {artwork:{version:1,rectangles},reference:{role:'reflective-exposure-target',
    widthMm:64,heightMm:64,axis,neutralReflectance:{black:.025,gray:.18,white:.90},
    rings:[.11,.23,.34,.42,.49],swatches,
    qr:{payload:'STUDIO-EXPOSURE-v1',bounds:[-.5,-.5,.5,.5],modules:qr.total,
      channel:'nir850',encoding:'emissive-native-profile'}}};
}

// A tumbling-E acuity chart for the gradient-probe calibration (2026-12-02): eight rows of five
// E's, each row 0.1 logMAR (x 10^-0.1) smaller, orientations from a fixed seed, and the card's
// own QR (quiet zone included) so the existing QR map registers it. Each E is the standard
// optotype: five strokes on a 5 x 5 grid (a spine and three arms), black paint on the white
// panel. Orientation names where the arms point: right, up, left, down.
export const EYE_CHART_ORIENTATIONS = Object.freeze(['right','up','left','down']);
export function studioEyeChartArtwork() {
  const rectangles=[],black='black_matte_paint';
  const add=(id,x,y,width,height)=>rectangles.push({id,x,y,width,height,material:black});
  const payload='STUDIO-ACUITY-v1',layout=qrWallLayout(qrMatrix(payload)),qrSize=.24,qrX=-.36,qrY=.36,pitch=qrSize/layout.total;
  for(let row=0;row<layout.total;row++)for(let col=0;col<layout.total;) {
    if(!layout.cells[row*layout.total+col].dark){col++;continue;}
    const start=col;while(col<layout.total&&layout.cells[row*layout.total+col].dark)col++;
    add(`qr-r${row}-c${start}`,qrX-qrSize/2+(start+col)*pitch/2,qrY+qrSize/2-(row+.5)*pitch,(col-start)*pitch,pitch);
  }
  // Stroke rectangles of an E opening to the right, in 5 x 5 grid units about its centre.
  const strokes=[[-2,0,1,5],[.5,2,4,1],[.5,0,4,1],[.5,-2,4,1]];
  let seed=0x2545F491;const next=()=>{seed=(Math.imul(seed,1103515245)+12345)>>>0;return seed>>>16;};
  const optotypes=[];let top=.2;
  for(let row=0;row<8;row++) {
    const size=.1*10**(-.1*row),unit=size/5,cy=top-size/2;
    for(let i=0;i<5;i++) {
      const cx=(i-2)*1.8*size,orientation=next()%4,turns=orientation;
      strokes.forEach(([sx,sy,w,h],k)=>{
        // Rotate the stroke centre and extent by quarter turns (counter-clockwise).
        let [x,y,ww,hh]=[sx,sy,w,h];
        for(let q=0;q<turns;q++)[x,y,ww,hh]=[-y,x,hh,ww];
        add(`e-r${row}-i${i}-s${k}`,cx+x*unit,cy+y*unit,ww*unit,hh*unit);
      });
      optotypes.push({row,index:i,x:cx,y:cy,size,orientation:EYE_CHART_ORIENTATIONS[orientation]});
    }
    top-=1.6*size;
  }
  return {artwork:{version:1,rectangles},reference:{role:'acuity-chart',widthMm:64,heightMm:64,
    logMarStep:.1,optotype:'tumbling-E 5x5',optotypes,
    qr:{payload,bounds:[qrX-qrSize/2,qrY-qrSize/2,qrX+qrSize/2,qrY+qrSize/2],modules:layout.total,quietModules:4,
      // The symbol square without its quiet zone: what BarcodeDetector's cornerPoints outline.
      symbolBounds:[qrX-qrSize/2+4*pitch,qrY-qrSize/2+4*pitch,qrX+qrSize/2-4*pitch,qrY+qrSize/2-4*pitch]}}};
}

// A line chart for distortion and focal-plane checks (2026-12-02, owner: "a parallel
// perpendicular and radial line chart so we can accurately verify distortion and focal plane
// mechanics"). On a 64 mm card:
// - a full-field square grid every 1/8 card (8 mm): straight lines, so any bend relative to the
//   QR's projective map is distortion or projection (horizontals split at verticals: no
//   coplanar overlaps, the graph-paper rule);
// - grating pairs (vertical bars beside horizontal bars, 1/80 card pitch) in seven field cells:
//   sharpness in two directions at each field point; a tilted focal plane is a sharpness slope;
// - a 48-spoke radial star in a clear centre: contrast against radius in every direction.
// The QR (STUDIO-LINES-v1) registers it like the eye chart.
export function studioLineChartArtwork() {
  const rectangles=[],black='black_matte_paint',line=.004;
  const add=(id,x,y,width,height,angle)=>rectangles.push({id,x,y,width,height,material:black,...(angle?{angle}:{})});
  const payload='STUDIO-LINES-v1',layout=qrWallLayout(qrMatrix(payload)),qrSize=.24,qrX=-.36,qrY=.36,pitch=qrSize/layout.total;
  for(let row=0;row<layout.total;row++)for(let col=0;col<layout.total;) {
    if(!layout.cells[row*layout.total+col].dark){col++;continue;}
    const start=col;while(col<layout.total&&layout.cells[row*layout.total+col].dark)col++;
    add(`qr-r${row}-c${start}`,qrX-qrSize/2+(start+col)*pitch/2,qrY+qrSize/2-(row+.5)*pitch,(col-start)*pitch,pitch);
  }
  // Keep-out zones: the QR with its quiet zone, and the star's clear centre.
  const qrZone=[-.5,.22,-.22,.5],starZone=[-.22,-.22,.22,.22];
  const inside=(x,y,[l,b,r,t])=>x>l&&x<r&&y>b&&y<t;
  const grid=[-.375,-.25,-.125,0,.125,.25,.375],lines=[];
  // Vertical lines, cut where they cross a keep-out zone.
  for(const gx of grid){
    let segment=null;const step=.0025,flush=()=>{if(segment&&segment[1]-segment[0]>.01){
      add(`grid-v-${gx}-${segment[0].toFixed(4)}`,gx,(segment[0]+segment[1])/2,line,segment[1]-segment[0]);
      lines.push({axis:'v',at:gx,from:segment[0],to:segment[1]});}segment=null;};
    for(let y=-.495;y<=.495;y+=step){const free=!inside(gx,y,qrZone)&&!inside(gx,y,starZone);
      if(free)segment=segment?[segment[0],y]:[y,y];else flush();}
    flush();
  }
  // Horizontal lines, split at the verticals and cut at keep-out zones.
  const stops=[-.495,...grid.flatMap(g=>[g-line/2,g+line/2]),.495];
  for(const gy of grid)for(let k=0;k<stops.length;k+=2){
    const a=stops[k],b=stops[k+1],mid=(a+b)/2;
    if(b-a<.01||inside(mid,gy,qrZone)||inside(mid,gy,starZone))continue;
    add(`grid-h-${gy}-${k}`,mid,gy,b-a,line);lines.push({axis:'h',at:gy,from:a,to:b});
  }
  // Grating pairs in field cells (cell centres between grid lines), avoiding the keep-outs.
  const gratings=[],gp=1/80,bar=gp/2;
  for(const cx of [-.3125,0,.3125])for(const cy of [-.3125,0,.3125]){
    if(inside(cx,cy,qrZone)||inside(cx,cy,starZone))continue;
    for(const [orientation,ox] of [['vertical',-.03],['horizontal',.03]]){
      const gx=cx+ox;
      for(let i=0;i<4;i++){const o=(i-1.5)*gp;
        if(orientation==='vertical')add(`grate-${cx}-${cy}-v${i}`,gx+o,cy,bar,.05);
        else add(`grate-${cx}-${cy}-h${i}`,gx,cy+o,.05,bar);}
      gratings.push({x:gx,y:cy,orientation,pitch:gp,size:.05});
    }
  }
  // Radial star: spokes of constant width from r0 to r1 (separated at r0: 2 pi r0/48 > width).
  const star={x:0,y:0,spokes:48,r0:.06,r1:.2,width:.005};
  for(let k=0;k<star.spokes;k++){const a=Math.PI*k/star.spokes*2-Math.PI,r=(star.r0+star.r1)/2;
    add(`star-${k}`,r*Math.cos(a),r*Math.sin(a),star.r1-star.r0,star.width,a);}
  return {artwork:{version:1,rectangles},reference:{role:'line-chart',widthMm:64,heightMm:64,lineWidth:line,
    lines,gratings,star,qr:{payload,bounds:[qrX-qrSize/2,qrY-qrSize/2,qrX+qrSize/2,qrY+qrSize/2],modules:layout.total,quietModules:4,
      symbolBounds:[qrX-qrSize/2+4*pitch,qrY-qrSize/2+4*pitch,qrX+qrSize/2-4*pitch,qrY+qrSize/2-4*pitch]}}};
}

export function defaultStudioGrid() {
  // 16² closed cells leave room for the default rig inside the existing MRP1
  // 2 MiB config bound; denser authored grids still face that global bound.
  return {version:1,rows:16,columns:16,gap:0.05,cells:Array(256).fill('')};
}

export function validateStudioGrid(value, materialNames) {
  if (value === undefined) return undefined;
  if (!value || value.version !== 1 ||
      Object.keys(value).some(key=>!['version','rows','columns','gap','cells'].includes(key)))
    throw new Error('Grid needs version, rows, columns, gap and cells');
  for (const key of ['rows','columns'])
    if (!Number.isInteger(value[key]) || value[key] < 1 || value[key] > MAX_STUDIO_GRID_AXIS)
      throw new Error(`Grid ${key} must be an integer from 1 to ${MAX_STUDIO_GRID_AXIS}`);
  const count=value.rows*value.columns, names=new Set(materialNames);
  if (count > MAX_STUDIO_GRID_CELLS || !Array.isArray(value.cells) || value.cells.length !== count)
    throw new Error(`Grid needs exactly rows × columns cells, at most ${MAX_STUDIO_GRID_CELLS}`);
  // Positive separation preserves the incumbent closed, independent gobo
  // bodies: adjacent solid cells must not introduce coincident interfaces.
  if (!Number.isFinite(value.gap) || value.gap < 0.01 || value.gap > 0.9)
    throw new Error('Grid gap must be a fraction of cell pitch from 0.01 to 0.9');
  const cells=Array.from(value.cells, cell=>{
    if (cell !== null && (typeof cell !== 'string' || cell !== '' && !names.has(cell)))
      throw new Error('Each grid cell must be null (hole), empty string (inherit), or a known material name');
    return cell;
  });
  return {version:1,rows:value.rows,columns:value.columns,gap:value.gap,cells};
}

// Row 0 is the top (+Y), column 0 is the left (-X), viewed from +Z.
// Consumers validate the record once, then use these same parametric bounds.
export function studioGridCells(grid, width, height) {
  const dx=width/grid.columns,dy=height/grid.rows,cellWidth=dx*(1-grid.gap),cellHeight=dy*(1-grid.gap);
  return grid.cells.flatMap((material,index)=>material===null ? [] : [{
    id:`r${Math.floor(index/grid.columns)}-c${index%grid.columns}`,
    row:Math.floor(index/grid.columns),column:index%grid.columns,material,
    x:-width/2+(index%grid.columns+0.5)*dx,
    y:height/2-(Math.floor(index/grid.columns)+0.5)*dy,
    width:cellWidth,height:cellHeight,
  }]);
}

// The UI edits the very same record accepted by profiles and agent products.
// External producers can supply cells directly; no dataset is inferred here.
export function createStudioGridControls(container, prefix, materialNames, onChange) {
  const doc=container.ownerDocument,owned=new Set();
  let state, draft=defaultStudioGrid();
  const el=(tag,id,text)=>{const n=doc.createElement(tag);if(id){n.id=`${prefix}-${id}`;owned.add(n.id);}if(text)n.textContent=text;return n;};
  const field=el('fieldset');field.className='wide grid';field.append(el('legend',null,'Structured grid'));
  const label=el('label',null,'Use cell grid (rectangles only) '),enabled=el('input','enabled');enabled.type='checkbox';label.append(enabled);field.append(label);
  const inputs={};
  for(const [key,min,max,step] of [['rows',1,MAX_STUDIO_GRID_AXIS,1],['columns',1,MAX_STUDIO_GRID_AXIS,1],['gap',0.01,0.9,0.01]]) {
    const label=el('label',null,key==='gap'?'Gap / cell pitch':key[0].toUpperCase()+key.slice(1)),input=el('input',key);
    input.type='number';input.min=String(min);input.max=String(max);input.step=String(step);inputs[key]=input;label.append(input);field.append(label);
  }
  const resize=el('button','resize','Resize grid / apply gap');resize.type='button';field.append(resize);
  const dataLabel=el('label',null,'Row-major cells (JSON)');dataLabel.className='wide';
  const data=el('textarea','cells');data.rows=5;data.spellcheck=false;dataLabel.append(data);field.append(dataLabel);
  const apply=el('button','apply','Apply cell data');apply.type='button';field.append(apply);
  const status=el('p','status');status.className='wide';status.setAttribute('role','status');field.append(status);
  const help=el('p',null,'Top row first, left to right. Each cell is a canonical material name, "" to inherit the parent, or null for a hole. Gaps are real openings. Resize preserves overlapping cells; new cells inherit. Up to 1024 cells. Disable the grid before choosing an ellipse.');help.className='wide';field.append(help);container.append(field);
  function sync() {
    enabled.checked=state!==undefined;
    for(const key of Object.keys(inputs)){inputs[key].value=String(draft[key]);inputs[key].disabled=!state;}
    data.value=JSON.stringify(draft.cells);data.disabled=resize.disabled=apply.disabled=!state;
    status.textContent=state?`${state.rows} × ${state.columns}; ${state.cells.filter(c=>c!==null).length} material cells.`:'Solid parent shape; grid disabled.';
    data.setAttribute('aria-invalid','false');
  }
  function commit(next) {
    try {
      const valid=validateStudioGrid(next,materialNames);
      onChange(valid);state=valid;if(state)draft=validateStudioGrid(state,materialNames);sync();
    } catch(error) {
      enabled.checked=state!==undefined;status.textContent=`${error.message}. The scene keeps the last valid grid.`;
      data.setAttribute('aria-invalid','true');
    }
  }
  enabled.addEventListener('change',()=>commit(enabled.checked?draft:undefined));
  apply.addEventListener('click',()=>{
    try {commit({...draft,cells:JSON.parse(data.value)});}
    catch(error){status.textContent=`Invalid cell JSON. ${error.message}`;data.setAttribute('aria-invalid','true');}
  });
  resize.addEventListener('click',()=>{
    const rows=Number(inputs.rows.value),columns=Number(inputs.columns.value),gap=Number(inputs.gap.value);
    if(!Number.isInteger(rows)||rows<1||rows>MAX_STUDIO_GRID_AXIS||!Number.isInteger(columns)||columns<1||columns>MAX_STUDIO_GRID_AXIS||rows*columns>MAX_STUDIO_GRID_CELLS){
      status.textContent=`Grid dimensions must be 1..${MAX_STUDIO_GRID_AXIS}, with at most ${MAX_STUDIO_GRID_CELLS} cells.`;return;
    }
    const cells=Array.from({length:rows*columns},(_,i)=>{
      const row=Math.floor(i/columns),column=i%columns;
      return row<draft.rows&&column<draft.columns?draft.cells[row*draft.columns+column]:'';
    });
    commit({version:1,rows,columns,gap,cells});
  });
  sync();
  return {ownsControl:id=>owned.has(id),setState(value){state=validateStudioGrid(value,materialNames);draft=state??defaultStudioGrid();sync();}};
}
