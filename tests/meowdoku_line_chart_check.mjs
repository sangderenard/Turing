// Line chart (grid, gratings, radial star): distortion and focal-plane probes on synthetic
// renders through a known camera (CPU only, 2026-12-02).
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {studioLineChartArtwork,validateStudioArtwork,studioArtworkFaces} from '../examples/meowdoku/web/marble_studio_grid.js';
import {studioLineChartGobo} from '../examples/meowdoku/web/marble_studio_gobos.js';
import {lumaReader,encodeDisplay} from '../examples/meowdoku/web/marble_vision_probes.js';
import {authoredCard,readDistortion,readFocus,readStar,LINE_CHART_REFERENCE as REF} from '../examples/meowdoku/web/marble_line_chart_probes.js';

const {artwork}=studioLineChartArtwork();
validateStudioArtwork(artwork,['black_matte_paint']);
assert.equal(studioLineChartGobo().artwork.rectangles.length,artwork.rectangles.length);
// Rotated strokes become rotated faces: a spoke's corners lie at its authored angle.
{const spoke=artwork.rectangles.find(r=>r.id==='star-6'),faces=[];
 studioArtworkFaces({version:1,rectangles:[spoke]},1,1,{black_matte_paint:0},p=>p,[0,0,1],null).forEach(f=>faces.push(f));
 const pts=[faces[0][0],faces[0][1],faces[0][2],faces[1][2]],cx=pts.reduce((a,p)=>a+p[0],0)/4,cy=pts.reduce((a,p)=>a+p[1],0)/4;
 assert(Math.abs(cx-spoke.x)<1e-12&&Math.abs(cy-spoke.y)<1e-12,'spoke centred');
 const long=Math.atan2(pts[1][1]-pts[0][1],pts[1][0]-pts[0][0]);assert(Math.abs(Math.sin(long-spoke.angle))<1e-12,'spoke along its angle');}

// Render: card -> pixel by a mild perspective, optional radial lens distortion about the image
// centre, then optional blur blended across the frame.
const W=640,H=640,base=(u,v)=>{const d=1+.06*u;return [W/2+(u*600)/d,H/2-(v*600)/d];};
function render({k=0,blur=0,blend=null}={}){
  // Inverse-map each pixel to the card: undo distortion (Newton), then the perspective.
  const lum=new Float64Array(W*H);
  for(let y=0;y<H;y++)for(let x=0;x<W;x++){
    let px=x+.5,py=y+.5;
    if(k){let qx=px,qy=py;for(let it=0;it<6;it++){const rx=(qx-W/2)/(W/2),ry=(qy-H/2)/(H/2),s=1+k*(rx*rx+ry*ry);qx=W/2+(px-W/2)/s;qy=H/2+(py-H/2)/s;}px=qx;py=qy;}
    const X=(px-W/2)/600,Y=-(py-H/2)/600,u=X/(1-.06*X),v=Y*(1+.06*u);
    lum[y*W+x]=Math.abs(u)<=.5&&Math.abs(v)<=.5?authoredCard(u,v):.3;
  }
  let soft=lum;
  for(let pass=0;pass<blur;pass++){const out=new Float64Array(W*H);
    for(let y=1;y<H-1;y++)for(let x=1;x<W-1;x++){let s=0;for(let dy=-1;dy<=1;dy++)for(let dx=-1;dx<=1;dx++)s+=soft[(y+dy)*W+x+dx];out[y*W+x]=s/9;}soft=out;}
  const data=new Uint8ClampedArray(W*H*4);
  for(let i=0;i<W*H;i++){const x=i%W,w=blend?blend(x/W):(blur?1:0),v=lum[i]*(1-w)+soft[i]*w,e=encodeDisplay(v);data[4*i]=data[4*i+1]=data[4*i+2]=e;data[4*i+3]=255;}
  return {data,width:W,height:H};
}
const toPixel=(u,v,k=0)=>{let [px,py]=base(u,v);if(k){const rx=(px-W/2)/(W/2),ry=(py-H/2)/(H/2),s=1+k*(rx*rx+ry*ry);px=W/2+(px-W/2)*s;py=H/2+(py-H/2)*s;}return {x:px,y:py};};
const [sl,sb,sr,st]=REF.qr.symbolBounds,corners=k=>[toPixel(sl,st,k),toPixel(sr,st,k),toPixel(sr,sb,k),toPixel(sl,sb,k)];

const sharp=render(),readSharp=lumaReader(sharp);
const flat=readDistortion(readSharp,corners(0));
assert(flat.rmsMm<.05,`a pinhole render has no distortion (${flat.rmsMm.toFixed(3)} mm rms)`);
const focus=readFocus(readSharp,corners(0));
assert(focus.gratings.every(g=>g.sharpness>.7),`sharp gratings (${focus.gratings.map(g=>g.sharpness.toFixed(2))})`);
const star=readStar(readSharp,corners(0));
const sharpStar=Math.max(...star.map(s=>s.resolvedRadius));

const barrel=readDistortion(lumaReader(render({k:.06})),corners(.06));
assert(barrel.rmsMm>4*flat.rmsMm&&barrel.rmsMm>.05,`barrel distortion bends the grid (${barrel.rmsMm.toFixed(3)} mm rms, max ${barrel.maxMm.toFixed(3)})`);

const tilted=readFocus(lumaReader(render({blur:6,blend:t=>Math.max(0,Math.min(1,(t-.25)/.5))})),corners(0));
assert(tilted.vertical.slopeX<0&&tilted.horizontal.slopeX<0,`sharpness falls to the right like a tilted focal plane (${tilted.vertical.slopeX.toFixed(2)}, ${tilted.horizontal.slopeX.toFixed(2)})`);
assert(Math.abs(tilted.vertical.slopeY)<Math.abs(tilted.vertical.slopeX),'and not up/down');

const blurred=readStar(lumaReader(render({blur:6})),corners(0));
const blurredStar=Math.min(...blurred.map(s=>s.resolvedRadius));
assert(blurredStar>sharpStar,`defocus pushes the star's resolved radius out (${sharpStar.toFixed(3)} -> ${blurredStar.toFixed(3)})`);

const exported=fs.readFileSync(new URL('../examples/meowdoku/web_export.py',import.meta.url),'utf8');
assert.match(exported,/"marble_line_chart_probes\.js"/);
console.log(`PASS line chart: pinhole ${flat.rmsMm.toFixed(3)} mm rms, barrel ${barrel.rmsMm.toFixed(3)} mm; tilt slope ${tilted.vertical.slopeX.toFixed(2)}/${tilted.horizontal.slopeX.toFixed(2)} per card; star resolved ${sharpStar.toFixed(3)} -> ${blurredStar.toFixed(3)} under defocus`);
