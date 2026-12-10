// Capture only the incumbent Studio's completed canvas. No shader, renderer,
// scene reconstruction, ray job, microphone or screen-capture permission.
import {createStudioFrameEncoder} from './marble_frame_encoder.js';
export const PHONG_CAPTURE_LIMITS = Object.freeze({seconds:120,bytes:128*1024*1024,pixels:16777216});
export function phongRecordingMime(Recorder=globalThis.MediaRecorder) {
  if(typeof Recorder!=='function'||typeof Recorder.isTypeSupported!=='function')return null;
  return ['video/webm;codecs=vp9','video/webm;codecs=vp8','video/webm','video/mp4'].find(type=>Recorder.isTypeSupported(type))??null;
}
export function phongCaptureFilename(type,date=new Date()) {
  const ext=type==='image/png'?'png':type.startsWith('video/mp4')?'mp4':type.startsWith('video/webm')?'webm':null;
  if(!ext)throw Error('Unsupported Phong capture format.');
  return `marble-phong-${date.toISOString().replace(/[-:.]/g,'')}.${ext}`;
}

export function createPhongCapture({canvas,frameSource=()=>canvas,makeCanvas=()=>document.createElement('canvas'),
  Recorder=globalThis.MediaRecorder,now=()=>performance.now(),setTimer=setTimeout,clearTimer=clearTimeout,
  onState=()=>{},onArtifact=()=>{},limits=PHONG_CAPTURE_LIMITS,lensForFrame=null,
  frameEncoder=typeof globalThis.VideoEncoder==='function'?createStudioFrameEncoder:null}={}) {
  if(!canvas)throw Error('The displayed Studio canvas is required.');
  let photo=null,video=null,disposed=false,ready=false;
  const mime=phongRecordingMime(Recorder);
  function emit(text){if(!disposed)onState({text,photoPending:!!photo,videoState:video?.state??'idle',ready,videoSupported:!!mime||!!frameEncoder});}
  function dimensions(){
    const {width,height}=frameSource();
    if(!Number.isSafeInteger(width)||!Number.isSafeInteger(height)||width<1||height<1||width*height>limits.pixels)
      throw Error('Capture needs a canvas between 1 and 16 million pixels. Reduce the window size.');
    return {width,height};
  }
  function surface(){const size=dimensions(),target=makeCanvas();target.width=size.width;target.height=size.height;
    const context=target.getContext('2d',{alpha:false});if(!context)throw Error('Canvas capture is unavailable.');
    context.drawImage(frameSource(),0,0);return {target,context,...size};}
  function release(v){clearTimer(v.timer);clearTimer(v.watchdog);for(const track of v.stream?.getTracks()??[])track.stop();
    if(v.target){v.target.width=1;v.target.height=1;}}
  function finish(v,error=null){
    if(video!==v)return;
    video=null;release(v);
    if(error||v.discard||disposed){const reason=error??new Error('Recording canceled.');v.reject(reason);emit(reason.message);return;}
    const blob=v.encoded?.blob??new Blob(v.chunks,{type:v.recorder?.mimeType||mime});
    if(!blob.size){const reason=new Error([v.reason,'The browser produced no video frames.'].filter(Boolean).join(' '));v.reject(reason);emit(reason.message);return;}
    const firstModel=v.frameLog[0]?.modelSeconds,lastModel=v.frameLog[v.frameLog.length-1]?.modelSeconds;
    const artifact={blob,filename:phongCaptureFilename(blob.type),width:v.width,height:v.height,fps:v.fps,
      frames:v.frames,seconds:Math.max(0,(now()-v.started)/1000),
      modelSeconds:Number.isFinite(firstModel)&&Number.isFinite(lastModel)?lastModel-firstModel:undefined,
      nominalPlaybackSeconds:v.lockstep?v.frames/v.fps:undefined,
      wallSeconds:Math.max(0,(now()-v.started)/1000),lockstep:v.lockstep,
      frameLog:v.lockstep?v.frameLog:undefined,reason:v.reason,kind:'video',
      captureMode:v.encoded?.captureMode??'manual-canvas-frame',
      encodedFrames:v.encoded?.encodedFrames,encodedFrameCountVerified:v.encoded?.encodedFrameCountVerified??false};
    v.resolve(artifact);onArtifact(artifact);emit(`${v.reason||'Recording finished.'} ${v.width} × ${v.height} video ready to download.`);
  }
  function stop(reason='Recording finished.'){
    const v=video;if(!v)return Promise.resolve(null);
    if(v.state==='stopping')return v.done;
    v.reason=reason;
    if(v.state==='pending'){finish(v,new Error('Recording canceled before a completed frame.'));return v.done;}
    v.state='stopping';clearTimer(v.timer);emit('Finishing Phong video…');
    if(v.native){
      Promise.resolve(v.pendingFrame).then(async()=>{v.encoded=await v.encoder.finish();finish(v);})
        .catch(error=>{v.encoder?.cancel().catch(()=>{});finish(v,error);});
      return v.done;
    }
    v.watchdog=setTimer(()=>finish(v,new Error('The browser did not finish recording. Please try again.')),10000);
    try{v.recorder.stop();}catch(error){finish(v,error);}return v.done;
  }
  function fail(error){
    ready=false;const message=error?.message||String(error);
    if(photo){const request=photo;photo=null;clearTimer(request.timer);request.reject(new Error(message));}
    if(video){if(video.state==='pending')finish(video,new Error(message));else stop(`Recording stopped: ${message}`);}
    emit(message);
  }
  function takePhoto(){
    if(disposed)return Promise.reject(new Error('Capture is closed.'));
    if(photo)return Promise.reject(new Error('A Phong photo is already being prepared.'));
    return new Promise((resolve,reject)=>{const request={resolve,reject};photo=request;
      request.timer=setTimer(()=>{if(photo===request){photo=null;reject(new Error(request.encoding?'PNG encoding timed out.':'No completed Studio frame arrived.'));emit('Photo timed out.');}},10000);
      emit('Waiting for a completed Phong frame…');});
  }
  function start({fps=30,lockstep=false,lensForFrame:shotLens=lensForFrame}={}){
    if(disposed)throw Error('Capture is closed.');if(video)throw Error('A Phong recording is already active.');
    if(!mime&&!frameEncoder)throw Error('Video recording is unavailable in this browser. PNG photos remain available.');
    if(![24,30,60].includes(fps))throw Error('Choose 24, 30 or 60 frames per second.');
    dimensions();
    if((lensForFrame!==null||shotLens!==null)&&typeof shotLens!=='function')throw Error('A recording lens callback is required.');
    const v={state:'pending',fps,lockstep:!!lockstep,chunks:[],bytes:0,lastFrame:-Infinity,frames:0,
      frameLog:[],shotLens,prepared:false,native:!!lockstep&&!!frameEncoder};
    v.done=new Promise((resolve,reject)=>{v.resolve=resolve;v.reject=reject;});
    // The UI receives errors through onState; a caller may also await done.
    v.done.catch(()=>{});video=v;
    v.timer=setTimer(()=>{if(video===v)finish(v,new Error('No completed Studio frame arrived.'));},10000);
    emit('Waiting to record the next completed Phong frame…');return v.done;
  }
  function recordingCamera(context){
    const v=video;
    if(!v?.shotLens||v.state==='stopping')return context.camera;
    v.prepared=false;
    const time=now();
    v.skipFrame=!v.lockstep&&time-v.lastFrame<1000/v.fps;
    if(v.skipFrame)return {...context.camera,...v.lens};
    const lens=v.shotLens({...context,frameIndex:v.frames,
      seconds:v.lockstep?v.frames/v.fps:v.started===undefined?0:(time-v.started)/1000});
    if(!Number.isFinite(lens?.focus_distance_m)||lens.focus_distance_m<=0||
       !Number.isFinite(lens.aperture_radius_m)||lens.aperture_radius_m<0||
       lens.focus_target_m?.length!==3||!Array.from(lens.focus_target_m).every(Number.isFinite))
      throw Error('Each recording frame needs a positive focus distance, a 3D focus target and a nonnegative aperture radius in metres.');
    v.prepared=true;
    v.lens={focus_target_m:Array.from(lens.focus_target_m),
      focus_distance_m:lens.focus_distance_m,aperture_radius_m:lens.aperture_radius_m};
    return {...context.camera,...v.lens};
  }
  function frame(sample=null){
    if(disposed)return;const first=!ready;ready=true;
    if(photo){
      const request=photo;
      // Keep photo pending while the encoder owns the snapshot, preventing a
      // repeated click from allocating unbounded full-resolution canvases.
      if(!request.encoding)try{
        request.encoding=true;const shot=surface();
        shot.target.toBlob(blob=>{
          shot.target.width=1;shot.target.height=1;
          if(photo!==request)return;clearTimer(request.timer);photo=null;
          if(!blob?.size){request.reject(new Error('The browser could not encode the Phong PNG.'));emit('PNG encoding failed.');return;}
          const artifact={blob,filename:phongCaptureFilename('image/png'),width:shot.width,height:shot.height,kind:'photo'};
          request.resolve(artifact);if(!disposed)onArtifact(artifact);emit(`${shot.width} × ${shot.height} Phong PNG ready to download.`);
        },'image/png');
      }catch(error){clearTimer(request.timer);photo=null;request.reject(error);emit(error.message);}
    }
    const v=video;
    if(v&&v.state!=='stopping')try{
      if(v.skipFrame){v.skipFrame=false;return;}
      if(v.shotLens&&!v.prepared)throw Error('Recording frame reached capture without its lens.');
      v.prepared=false;
      if(v.native){
        // The Studio draw loop awaits this promise before advancing native time.
        v.pendingFrame=(async()=>{
          if(v.state==='pending'){
            clearTimer(v.timer);Object.assign(v,surface());v.state='recording';v.started=now();
            v.encoder=await frameEncoder({canvas:v.target,fps:v.fps,bytes:limits.bytes});
            if(video!==v){await v.encoder.cancel();return;}
            emit(`Recording every completed Phong frame at ${v.fps} playback fps. Stop to save.`);
          }
          if(frameSource().width!==v.width||frameSource().height!==v.height){
            queueMicrotask(()=>stop('Recording stopped because the preview size changed.'));return;
          }
          v.context.drawImage(frameSource(),0,0);
          await v.encoder.add(v.frames);
          v.frameLog.push({index:v.frames,...(sample??{}),...(v.lens?{lens:v.lens}:{})});v.frames++;
          if(v.frames>=limits.seconds*v.fps)queueMicrotask(()=>stop('Recording stopped at the model-frame limit.'));
        })().catch(error=>{v.error=error;v.encoder?.cancel().catch(()=>{});finish(v,error);throw error;});
        return v.pendingFrame;
      }
      if(v.state==='pending'){
        clearTimer(v.timer);Object.assign(v,surface());
        if(typeof v.target.captureStream!=='function')throw Error('Canvas video capture is unavailable in this browser.');
        v.stream=v.target.captureStream(0);v.track=v.stream.getVideoTracks()[0];
        if(!v.track)throw Error('The browser did not create a canvas video track.');
        // Older implementations without manual requestFrame use their own
        // canvas clock; copies still occur only after completed Studio frames.
        if(typeof v.track.requestFrame!=='function'){
          if(v.lockstep)throw Error('Frame-locked recording needs manual canvas frame capture in this browser.');
          for(const track of v.stream.getTracks())track.stop();v.stream=v.target.captureStream(v.fps);v.track=v.stream.getVideoTracks()[0];
        }
        v.recorder=new Recorder(v.stream,{mimeType:mime,videoBitsPerSecond:8000000});
        v.recorder.ondataavailable=event=>{if(video!==v||!event.data?.size)return;
          if(v.bytes+event.data.size>limits.bytes){v.error=new Error('Recording exceeded its 128 MiB memory limit.');v.discard=true;stop(v.error.message);return;}
          v.chunks.push(event.data);v.bytes+=event.data.size;};
        v.recorder.onerror=event=>{v.error=event.error??new Error('Video encoder failed.');stop(v.error.message);};
        v.recorder.onstop=()=>finish(v,v.error);
        v.recorder.start(1000);v.state='recording';v.started=now();
        if(!v.lockstep)v.timer=setTimer(()=>stop('Recording stopped at the two-minute limit.'),limits.seconds*1000);
        emit(`Recording Phong ${v.lockstep?'one completed frame at a time':`at up to ${v.fps} fps`}, ${v.width} × ${v.height}. No audio. Stop to save.`);
      }
      if(frameSource().width!==v.width||frameSource().height!==v.height){stop('Recording stopped because the preview size changed.');return;}
      const time=now();if(v.lockstep||v.shotLens||time-v.lastFrame>=1000/v.fps){
        v.context.drawImage(frameSource(),0,0);v.track?.requestFrame?.();v.lastFrame=time;
        if(v.lockstep)v.frameLog.push({index:v.frames,...(sample??{})});
        v.frames++;
        if(v.lockstep&&v.frames>=limits.seconds*v.fps)stop('Recording stopped at the model-frame limit.');
      }
    }catch(error){finish(v,error);}
    else if(first&&!photo&&!v)emit('Ready. Capture the Phong canvas without starting a ray job.');
  }
  function dispose(){if(disposed)return;disposed=true;
    if(photo){clearTimer(photo.timer);photo.reject(new Error('Capture closed.'));photo=null;}
    if(video){const v=video;v.discard=true;try{v.encoder?.cancel().catch(()=>{});if(v.recorder?.state!=='inactive')v.recorder?.stop();}finally{finish(v,new Error('Capture closed.'));}}
  }
  return {frame,fail,takePhoto,start,stop,dispose,recordingCamera,
    get trackingLens(){return !!video?.shotLens&&video.state!=='stopping';},
    get lockstep(){return !!video?.lockstep&&video.state!=='stopping';},
    get state(){return {ready,photoPending:!!photo,videoState:video?.state??'idle',videoSupported:!!mime||!!frameEncoder,
      lockstep:!!video?.lockstep,fps:video?.fps??null,frames:video?.frames??null};}};
}

export function mountPhongCapture({doc=document,canvas,gl,urls=URL,...options}) {
  const $=id=>doc.getElementById(id),photo=$('phong-capture-photo'),start=$('phong-capture-start'),stop=$('phong-capture-stop'),fps=$('phong-capture-fps');
  const links=new Map();
  const picker=$('phong-ascii-profile'), columns=$('phong-ascii-width'), image=$('phong-ascii-image');
  let pass=null, generation=0, loading=false;
  const status=$('phong-ascii-status');
  async function selectPass(){
    const version=++generation;
    if(capture.state.videoState!=='idle')capture.stop('Recording stopped on filter change.').catch(report);
    pass=null;loading=!!picker.value;image.hidden=true;status.textContent='';
    if(!picker.value)return;
    capture.fail(new Error('Waiting for the selected ASCII classifier.'));
    status.textContent='Loading ASCII classifier…';
    try{
      const {createAsciiPass}=await import('./ascii-motion-pass.js');
      const selected=await createAsciiPass(picker.value);
      if(version===generation){loading=false;pass=selected;status.textContent='Waiting for a completed Phong frame.';}
    }catch(error){if(version===generation){loading=false;picker.value='';status.textContent=error.message;}}
  }
  picker?.addEventListener('change',selectPass);
  columns?.addEventListener('change',()=>{if(capture.state.videoState!=='idle')capture.stop('Recording stopped on grid change.').catch(report);});
  function frameSource(){return pass && !image.hidden ? image : canvas;}
  const capture=createPhongCapture({canvas,frameSource,...options,onState(state){
    $('phong-capture-status').textContent=state.text;
    photo.disabled=!gl||!state.ready||state.photoPending;
    start.disabled=!gl||!state.ready||!state.videoSupported||state.videoState!=='idle';
    stop.disabled=!['pending','recording'].includes(state.videoState);fps.disabled=state.videoState!=='idle';
  },onArtifact(artifact){
    const link=$(artifact.kind==='photo'?'phong-capture-png':'phong-capture-video'),old=links.get(link);
    const url=urls.createObjectURL(artifact.blob);links.set(link,url);link.href=url;link.download=artifact.filename;
    link.textContent=`Download ${artifact.kind==='photo'?'PNG':artifact.blob.type.startsWith('video/mp4')?'MP4':'WebM'} (${(artifact.blob.size/1048576).toFixed(2)} MiB)`;
    link.hidden=false;if(old)urls.revokeObjectURL(old);
    const receipt=$('phong-capture-frames');
    if(artifact.kind==='video'&&artifact.lockstep&&receipt){
      const previous=links.get(receipt);
      const data={schema:'turing.studio-phong-frame-receipt.v1',fps:artifact.fps,
        frames:artifact.frameLog,width:artifact.width,height:artifact.height,
        modelSeconds:artifact.modelSeconds,nominalPlaybackSeconds:artifact.nominalPlaybackSeconds,
        wallSeconds:artifact.wallSeconds,
        captureMode:artifact.captureMode,encodedFrames:artifact.encodedFrames,
        encodedFrameCountVerified:artifact.encodedFrameCountVerified};
      const url=urls.createObjectURL(new Blob([JSON.stringify(data)],{type:'application/json'}));
      links.set(receipt,url);receipt.href=url;
      receipt.download=artifact.filename.replace(/\.[^.]+$/,'.frames.json');
      receipt.hidden=false;if(previous)urls.revokeObjectURL(previous);
    }
  }});
  const report=error=>{$('phong-capture-status').textContent=error.message||String(error);};
  photo.addEventListener('click',()=>capture.takePhoto().catch(report));
  start.addEventListener('click',()=>{try{capture.start({fps:Number(fps.value),lockstep:true}).catch(report);}catch(error){report(error);}});
  stop.addEventListener('click',()=>capture.stop().catch(report));
  canvas.addEventListener('webglcontextlost',()=>capture.fail(new Error('WebGL context lost.')));
  doc.addEventListener('visibilitychange',()=>{if(doc.hidden)capture.stop('Recording stopped because this page was hidden.').catch(report);});
  globalThis.addEventListener?.('pagehide',event=>{
    if(event.persisted){capture.stop('Recording stopped because this page was left.').catch(report);return;}
    capture.dispose();for(const url of links.values())urls.revokeObjectURL(url);links.clear();
  });
  photo.disabled=start.disabled=true;stop.disabled=true;
  if(!capture.state.videoSupported)$('phong-capture-status').textContent='This browser supports PNG photos but not video recording.';
  const completedFrame=capture.frame;
  capture.frame=sample=>{
    if(loading)return;
    if(pass){
      try{
        pass.draw(canvas,image.getContext('2d'),Number(columns.value));
        if(image.hidden){image.hidden=false;status.textContent='ASCII preview, PNG and video use the completed Phong frame.';}
      }catch(error){pass=null;image.hidden=true;picker.value='';status.textContent=error.message;
        capture.fail(error);return;}
    }
    return completedFrame(sample);
  };
  return capture;

}
