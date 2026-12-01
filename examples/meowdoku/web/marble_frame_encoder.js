// Encode the incumbent Studio canvas with explicit presentation timestamps.
// Mediabunny muxes browser WebCodecs output; it does not render or simulate.
export async function createStudioFrameEncoder({canvas,fps,bytes}) {
  const {Output,BufferTarget,WebMOutputFormat,Mp4OutputFormat,CanvasSource,Quality,canEncodeVideo}=
    await import('./mediabunny.js');
  const quality=new Quality({bitrate:8000000});
  let codec;
  for(const candidate of ['vp9','vp8','avc'])if(await canEncodeVideo(candidate,{
    width:canvas.width,height:canvas.height,frameRate:fps,quality})) {codec=candidate;break;}
  if(!codec)throw Error('This browser cannot encode these Studio frames with WebCodecs.');
  const target=new BufferTarget(),timestamps=[],expected=[];
  let encodedBytes=0;
  target.onwrite=(_start,end)=>{if(end>bytes)throw Error('Recording exceeded its memory limit.');};
  const output=new Output({target,format:codec==='avc'?new Mp4OutputFormat():new WebMOutputFormat()});
  const source=new CanvasSource(canvas,{codec,quality,onEncodedPacket(packet){
    encodedBytes+=packet.data.byteLength;
    if(encodedBytes>bytes)throw Error('Recording exceeded its memory limit.');
    timestamps.push(Math.round(packet.timestamp*1e6));
  }});
  output.addVideoTrack(source,{frameRate:fps});
  await output.start();
  return {
    async add(index){expected.push(Math.round(index/fps*1e6));await source.add(index/fps,1/fps);},
    async finish(){
      source.close();await output.finalize();
      const ordered=timestamps.slice().sort((a,b)=>a-b);
      if(ordered.length!==expected.length||ordered.some((t,i)=>Math.abs(t-expected[i])>1))
        throw Error('The encoder did not preserve every submitted Studio frame.');
      if(target.buffer.byteLength>bytes)throw Error('Recording exceeded its memory limit.');
      return {blob:new Blob([target.buffer],{type:codec==='avc'?'video/mp4':'video/webm'}),
        encodedFrames:ordered.length,encodedFrameCountVerified:true,captureMode:'webcodecs-explicit-frames'};
    },
    cancel:()=>output.cancel(),
  };
}
