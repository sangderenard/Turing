"""Bounded internal execution of the existing standalone Studio WebGL2 host.

Trusted startup supplies a captured full-scene asset and Chrome executable.
Requests supply only camera matrices/dimensions, never paths, URLs or GLSL.
This is captured-scene Phong, not settings-to-scene rendering, field/DOF replay,
an HTTP account endpoint, or a replacement for PhotoJobs. Software WebGL keeps
this optional execution lane off PhotoJobs' single native GPU.
"""
from __future__ import annotations

import atexit
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import queue
import secrets
import shutil
import signal
import subprocess
import tempfile
import threading

from .studio_agent import ROOT, MAX_BYTES, StudioAgentError

WEB = ROOT / "examples/meowdoku/web"
#: the largest raster one render draws, and the largest sensor a tiled render covers
MAX_RASTER, MAX_SENSOR = 2048, 16384
# Exact transitive module set of standalone_studio.js, no repository server.
MODULES = ("standalone_studio.js", "marble_studio_scene_asset.js",
           "marble_studio_subject_renderer.js", "marble_glass_preview.js",
           "marble_bubbles.js", "marble_mesh.js")


def validate_camera(camera):
    if not isinstance(camera, dict) or set(camera) != {"view", "projection", "width", "height"}:
        raise StudioAgentError("Phong camera requires view, projection, width and height")
    for key in ("view", "projection"):
        value = camera[key]
        try:
            valid = isinstance(value, list) and len(value) == 16 and all(
                type(x) in (float, int) and math.isfinite(x) for x in value)
        except OverflowError:
            valid = False
        if not valid:
            raise StudioAgentError(f"Phong {key} requires 16 finite numbers")
    if [camera["view"][i] for i in (3, 7, 11, 15)] != [0, 0, 0, 1]:
        raise StudioAgentError("Phong view must be affine")
    for key in ("width", "height"):
        if type(camera[key]) is not int or not 16 <= camera[key] <= 2048:
            raise StudioAgentError(f"Phong {key} must be 16..2048")
    return json.loads(json.dumps(camera, allow_nan=False))


class StudioPhongHost:
    """One render at a time, temporary loopback capability, disposable profile.

    The enclosing authenticated service owns admission/authorization. This class
    returns bytes only, saves no user artifact, and never submits a ray job.
    The existing JS hydrator verifies scene identity and every GPU input before
    drawing; unsupported captured resources fail rather than being replaced.
    """
    def __init__(self, scene_asset: Path, *, chrome: Path, timeout=60):
        if type(timeout) not in (int, float) or not 0 < timeout <= 120:
            raise StudioAgentError("Phong timeout must be 0..120 seconds")
        self.chrome = Path(chrome).resolve(strict=True)
        self.timeout = timeout
        path = Path(scene_asset).resolve(strict=True)
        if path.stat().st_size > MAX_BYTES:
            raise StudioAgentError("Captured Studio scene exceeds 32 MiB")
        self.scene = path.read_bytes()
        asset = json.loads(self.scene)
        if asset.get("schema") != "turing.studio-scene-asset.v1":
            raise StudioAgentError("A captured full Studio scene asset is required")
        self.identity = asset.get("identity")
        self.shader_sha256 = {stage: hashlib.sha256(asset["render"]["shaders"][stage].encode()).hexdigest()
                              for stage in ("vertex", "fragment")}
        self.sources = {name: (WEB / name).read_bytes() for name in MODULES}
        self.lock = threading.Lock()

    def describe(self):
        return {"operation": "render-captured", "scene_identity": self.identity,
                "scene_sha256": hashlib.sha256(self.scene).hexdigest(),
                "shader_sha256": dict(self.shader_sha256), "runtime": "Chrome WebGL2 SwiftShader",
                "limits": ["trusted captured full scene only; no settings overrides",
                           "no active lightfield, shadows, thermal or DOF replay",
                           "still PNG only; no simulation or animation", "16..2048 pixels per dimension"],
                "module_sha256": {name: hashlib.sha256(raw).hexdigest() for name, raw in self.sources.items()}}

    def render(self, camera):
        camera = validate_camera(camera)
        if not self.lock.acquire(blocking=False):
            raise StudioAgentError("Captured Studio Phong host is busy")
        try:
            return self._render(camera)
        finally:
            self.lock.release()

    def _render(self, camera):
        token = secrets.token_hex(32)
        prefix = "/" + token + "/"
        done = threading.Event()
        receipts = []
        page = b'''<!doctype html><meta charset="utf-8"><canvas></canvas><script type="module" src="run.js"></script>'''
        script = b'''import {createStandaloneStudioScene} from './standalone_studio.js';
let runner;
try {
 const [sceneAsset,camera]=await Promise.all(['scene.json','camera.json'].map(p=>fetch(p).then(r=>r.json())));
 runner=await createStandaloneStudioScene({canvas:document.querySelector('canvas'),sceneAsset});
 const frame=runner.render(camera);
 await fetch('receipt',{method:'POST',body:JSON.stringify({ok:true,frame})});
} catch(error) {
 await fetch('receipt',{method:'POST',body:JSON.stringify({ok:false,error:String(error).slice(0,2048)})});
} finally {runner?.dispose();}
'''
        files = {**self.sources, "index.html": page, "run.js": script,
                 "scene.json": self.scene, "camera.json": json.dumps(camera).encode()}

        run_headless_page(self.chrome, prefix, files, self.timeout, done, receipts)
        result = receipts[0]
        if result.get("ok") is not True:
            raise StudioAgentError(str(result.get("error", "Captured Studio render failed"))[:2048])
        frame = result.get("frame", {})
        if frame.get("scene_identity") != self.identity or frame.get("camera") != camera:
            raise StudioAgentError("Captured Studio result identity or camera differs")
        data_url = frame.get("data_url", "")
        if not isinstance(data_url, str) or not data_url.startswith("data:image/png;base64,"):
            raise StudioAgentError("Captured Studio did not return a PNG")
        raw = base64.b64decode(data_url.split(",", 1)[1], validate=True)
        if (len(raw) > MAX_BYTES or raw[:8] != b"\x89PNG\r\n\x1a\n" or len(raw) < 24 or
                int.from_bytes(raw[16:20], "big") != camera["width"] or
                int.from_bytes(raw[20:24], "big") != camera["height"]):
            raise StudioAgentError("Captured Studio PNG dimensions or size differ")
        return {"content_type": "image/png", "encoding": "base64", "sha256": hashlib.sha256(raw).hexdigest(),
                "blob": base64.b64encode(raw).decode()}


def run_headless_page(chrome, prefix, files, timeout, done, receipts, *, label="Captured Studio Phong render"):
    """Serve files (a name -> bytes mapping, or a function returning bytes or
    None) on a disposable loopback origin, open prefix+index.html in headless
    Chrome on SwiftShader, and return once one receipt POST arrives."""
    def lookup(name):
        return files(name) if callable(files) else files.get(name)

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(5)

        def log_message(self, *args):
            pass

        def allowed(self):
            return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

        def do_GET(self):
            name = self.path[len(prefix):] if self.path.startswith(prefix) else ""
            raw = lookup(name) if self.allowed() else None
            if raw is None:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/javascript" if name.endswith(".js") else
                             "application/json" if name.endswith(".json") else
                             "text/plain" if name.endswith(".glsl") else "text/html")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'self'; connect-src 'self'")
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):
            origin = f"http://127.0.0.1:{self.server.server_port}"
            if (not self.allowed() or self.path != prefix + "receipt" or
                    self.headers.get("Origin") != origin or done.is_set()):
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= MAX_BYTES:
                    raise ValueError("receipt size")
                raw = self.rfile.read(size)
                if len(raw) != size:
                    raise ValueError("incomplete receipt")
                value = json.loads(raw)
                if not isinstance(value, dict):
                    raise ValueError("receipt object")
            except (ValueError, OSError):
                self.send_error(400)
                return
            receipts.append(value)
            self.send_response(204)
            self.end_headers()
            done.set()

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.daemon_threads = True
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        with tempfile.TemporaryDirectory(prefix="studio-phong-", ignore_cleanup_errors=True) as profile:
            command = [str(chrome), "--headless=new", "--no-first-run", "--disable-extensions",
                       "--disable-background-networking", "--disable-sync", "--no-default-browser-check",
                       "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                       f"--user-data-dir={profile}", f"http://127.0.0.1:{httpd.server_port}{prefix}index.html"]
            process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                                       start_new_session=os.name != "nt")
            try:
                if not done.wait(timeout):
                    raise StudioAgentError(label + " timed out")
            finally:
                # Headless Chrome has child processes. Terminate only this
                # disposable invocation, never a user's browser/profile.
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                else:
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    if os.name == "nt":
                        process.kill()
                    else:
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2)


# The page's Phong draw from a settings record: the same resolution as the ray
# picture (resolveStudioAgentSettings) and the page's own scene builders, light
# registration and draw (studio_phong_frame.js). Modules and the exported
# shaders load on demand from the exported web folder that holds the trusted
# assets.json, the folder the page itself is served from; nothing else on disk.
# The page stays open: it loads the modules, catalogue and
# shaders once, then takes one job at a time from the host (a long poll on
# 'job'), draws it on a fresh canvas, posts the receipt with the job's id and
# releases the canvas's context. Chrome keeps its compiled shader programs
# across jobs, so only the first render pays to compile them.
SESSION_SCRIPT = b'''import {resolveStudioAgentSettings} from './marble_studio_agent.js';
import {renderStudioPhongFrame} from './studio_phong_frame.js';
import {validateMachinePage} from './studio_machine_page.js';
const get=p=>fetch(p).then(r=>{if(!r.ok)throw Error(p+' '+r.status);return p.endsWith('.json')?r.json():r.text();});
const post=value=>fetch('receipt',{method:'POST',body:JSON.stringify(value)});
let loaded;
try {
 loaded=await Promise.all(['assets.json','defaults.json','shaders/base_material.webgl.studio.vert.glsl',
   'shaders/base_material.webgl.shadow.frag.glsl'].map(get));
} catch(error) {loaded=error;}
for(;;){
 const reply=await fetch('job');
 if(reply.status===204)continue;
 if(!reply.ok)break;
 const {id,request}=await reply.json();
 let gl=null;
 try {
  if(loaded instanceof Error)throw loaded;
  const [assets,defaults,vertex,fragment]=loaded;
  const {width,height,exposure_stops:exposureStops=0,sensor_window:sensorWindow=null,tile=null,reference_lights:referenceLights=false}=request.phong;
  const canvas=document.createElement('canvas');canvas.width=tile?tile.width:width;canvas.height=tile?tile.height:height;
  gl=canvas.getContext('webgl2',{antialias:true,preserveDrawingBuffer:true});
  if(!gl)throw Error('WebGL2 is unavailable');
  if(!gl.getExtension('EXT_color_buffer_float'))throw Error('EXT_color_buffer_float is unavailable');
  const debug=gl.getExtension('WEBGL_debug_renderer_info');
  const renderer=String(gl.getParameter(debug?debug.UNMASKED_RENDERER_WEBGL:gl.RENDERER));
  const {phong,...studio}=request;
  const resolved=await resolveStudioAgentSettings({...studio,operation:'ray-payload'},{assets,defaults:defaults??undefined,aspect:width/height});
  const page=request.phong.machine_page?validateMachinePage(request.phong.machine_page):null;
  const frame=renderStudioPhongFrame({gl,assets,shaders:{vertex,fragment},lighting:resolved.settings.lighting,
    prepared:resolved.prepared,camera:resolved.camera,importedScene:resolved.importedScene,width,height,exposureStops,
    machinePage:page&&{page,camera:resolved.settings.camera},tile,referenceLights});
  const error=gl.getError();if(error)throw Error('WebGL error '+error);
  let picture=canvas;
  if(!tile&&(sensorWindow||frame.machinePage)){
   const {x,y,width:w,height:h}=sensorWindow??frame.machinePage.crop;
   picture=document.createElement('canvas');picture.width=w;picture.height=h;
   picture.getContext('2d').drawImage(canvas,x,y,w,h,0,0,w,h);
  }
  await post({id,ok:true,frame:{...frame,width:picture.width,height:picture.height,sensor_window:sensorWindow,tile,
    renderer,data_url:picture.toDataURL('image/png')}});
 } catch(error) {
  await post({id,ok:false,error:String(error?.stack||error).slice(0,2048)});
 } finally {
  gl?.getExtension('WEBGL_lose_context')?.loseContext();
 }
}
'''

#: Chrome's ANGLE backend for each renderer: the machine's GPU, or SwiftShader on the CPU.
RENDERER_FLAGS = {"gpu": ("--use-angle=default", "--ignore-gpu-blocklist"),
                  "software": ("--use-angle=swiftshader", "--enable-unsafe-swiftshader")}


class HeadlessSession:
    """One headless Chrome kept open on a loopback origin, rendering jobs one at
    a time. `files` maps a name to bytes (or a function returning bytes or None);
    index.html loads the page's script, which long-polls 'job' and posts each
    job's receipt. The profile is a disposable folder unless `profile` names one
    to keep (its shader cache then survives the session). A job that times out
    closes the session; the next job starts a new one."""
    POLL = 20

    def __init__(self, chrome, files, *, renderer="gpu", profile=None):
        if renderer not in RENDERER_FLAGS:
            raise StudioAgentError(f"renderer must be one of {sorted(RENDERER_FLAGS)}")
        self.chrome, self.files, self.renderer = chrome, files, renderer
        self.profile = Path(profile) if profile else None
        self.jobs, self.receipts = queue.Queue(maxsize=1), {}
        self.received = threading.Condition()
        self.process = self.httpd = self.thread = self.folder = None
        self.counter = 0

    def lookup(self, name):
        return self.files(name) if callable(self.files) else self.files.get(name)

    def alive(self):
        return self.process is not None and self.process.poll() is None

    def start(self):
        session, prefix = self, "/" + secrets.token_hex(32) + "/"

        class Handler(BaseHTTPRequestHandler):
            def setup(self):
                super().setup()
                self.connection.settimeout(session.POLL + 10)

            def log_message(self, *args):
                pass

            def allowed(self):
                return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

            def do_GET(self):
                name = self.path[len(prefix):] if self.path.startswith(prefix) else ""
                if not self.allowed():
                    self.send_error(404)
                    return
                if name == "job":
                    try:
                        job = session.jobs.get(timeout=session.POLL)
                    except queue.Empty:
                        self.send_response(204)
                        self.end_headers()
                        return
                    raw, kind = json.dumps(job, separators=(",", ":")).encode(), "application/json"
                else:
                    raw = session.lookup(name)
                    if raw is None:
                        self.send_error(404)
                        return
                    kind = ("text/javascript" if name.endswith(".js") else "application/json" if name.endswith(".json") else
                            "text/plain" if name.endswith(".glsl") else "text/html")
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'self'; connect-src 'self'")
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self):
                origin = f"http://127.0.0.1:{self.server.server_port}"
                if not self.allowed() or self.path != prefix + "receipt" or self.headers.get("Origin") != origin:
                    self.send_error(404)
                    return
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= MAX_BYTES:
                        raise ValueError("receipt size")
                    raw = self.rfile.read(size)
                    if len(raw) != size:
                        raise ValueError("incomplete receipt")
                    value = json.loads(raw)
                    if not isinstance(value, dict) or type(value.get("id")) is not int:
                        raise ValueError("receipt object")
                except (ValueError, OSError):
                    self.send_error(400)
                    return
                with session.received:
                    session.receipts[value["id"]] = value
                    session.received.notify_all()
                self.send_response(204)
                self.end_headers()

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        profile = self.profile or Path(tempfile.mkdtemp(prefix="studio-phong-"))
        self.folder = None if self.profile else profile
        command = [str(self.chrome), "--headless=new", "--no-first-run", "--disable-extensions",
                   "--disable-background-networking", "--disable-sync", "--no-default-browser-check",
                   "--disable-renderer-backgrounding", "--disable-background-timer-throttling",
                   *RENDERER_FLAGS[self.renderer], f"--user-data-dir={profile}",
                   f"http://127.0.0.1:{self.httpd.server_port}{prefix}index.html"]
        self.process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                                        start_new_session=os.name != "nt")

    def run(self, request, timeout, label):
        """Hand the page one job and return its receipt."""
        if not self.alive():
            self.close()
            self.start()
        self.counter += 1
        job = self.counter
        self.jobs.put({"id": job, "request": request})
        with self.received:
            if not self.received.wait_for(lambda: job in self.receipts, timeout):
                self.close()
                raise StudioAgentError(label + " timed out")
            return self.receipts.pop(job)

    def close(self):
        process, self.process = self.process, None
        if process is not None:
            # Headless Chrome has child processes. Terminate only this
            # session's invocation, never a user's browser/profile.
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            else:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                if os.name == "nt":
                    process.kill()
                else:
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.thread.join(timeout=2)
            self.httpd = self.thread = None
        while not self.jobs.empty():
            self.jobs.get_nowait()
        self.receipts.clear()
        if self.folder is not None:
            shutil.rmtree(self.folder, ignore_errors=True)
            self.folder = None


class StudioPhongSettingsHost:
    """Render one Studio Phong still from a settings record in headless Chrome.

    Trusted startup names Chrome, the material catalogue and the baked
    defaults. A request is the Studio agent request (settings, objAssets) plus
    phong={width,height[,exposure_stops][,sensor_window|tile][,reference_lights]}; it supplies no
    path, URL or GLSL. Sensor windows use full-raster top-left pixel
    coordinates and crop a raster of at most MAX_RASTER a side. A tile is drawn
    at native resolution, the full camera's own sub-frustum, from a sensor of up
    to MAX_SENSOR a side (render_tiled joins them); a machine page then returns
    its full-sensor regions and crop, uncropped.

    One Chrome stays open between renders (HeadlessSession), so the page's
    modules load and its shaders compile once. `renderer` picks the machine's
    GPU (the default) or SwiftShader on the CPU ("software"); each product names
    the renderer Chrome reported. `profile` keeps Chrome's profile, and with it
    the compiled shader cache, in a folder of the caller's. close() ends the
    session; so does the interpreter's exit.
    """
    def __init__(self, *, chrome: Path, assets: Path, defaults: Path | None = None, timeout=120, modules: Path | None = None,
                 renderer="gpu", profile: Path | None = None):
        if type(timeout) not in (int, float) or not 0 < timeout <= 300:
            raise StudioAgentError("Phong timeout must be 0..300 seconds")
        self.chrome = Path(chrome).resolve(strict=True)
        self.timeout = timeout
        assets = Path(assets).resolve(strict=True)
        self.assets = assets.read_bytes()
        self.shaders = assets.parent / "shaders"
        # modules: a source web folder for checks run before an export.
        self.modules = Path(modules).resolve(strict=True) if modules else assets.parent
        self.defaults = Path(defaults).resolve(strict=True).read_bytes() if defaults else b"null"
        self.lock = threading.Lock()
        fixed = {"index.html": b'<!doctype html><meta charset="utf-8"><script type="module" src="run.js"></script>',
                 "run.js": SESSION_SCRIPT, "assets.json": self.assets, "defaults.json": self.defaults}
        self.session = HeadlessSession(self.chrome, lambda name: fixed.get(name) or self.web_file(name),
                                       renderer=renderer, profile=profile)
        atexit.register(self.close)

    def close(self):
        with self.lock:
            self.session.close()

    def web_file(self, name):
        # Only the web folder's own modules and shaders, by plain relative name.
        parts = name.split("/")
        if (not name or any(part in ("", ".", "..") for part in parts) or "\\" in name or ":" in name or
                not (name.endswith(".js") and len(parts) == 1 or name.endswith(".glsl") and parts[0] == "shaders" and len(parts) == 2)):
            return None
        path = self.modules / name if len(parts) == 1 else self.shaders / parts[1]
        return path.read_bytes() if path.is_file() else None

    def render_product(self, request):
        """Trusted local machine photography. The network renderer stays on MAX_BYTES."""
        return self._render(request, local_product=True)

    def render(self, request):
        return self._render(request, local_product=False)

    def _render(self, request, *, local_product):
        if not isinstance(request, dict) or request.get("operation") != "phong":
            raise StudioAgentError("A phong request is required")
        phong = request.get("phong")
        tile = phong.get("tile") if isinstance(phong, dict) else None
        limit = MAX_SENSOR if tile is not None else MAX_RASTER
        if (not isinstance(phong, dict) or set(phong) - {"width", "height", "exposure_stops", "machine_page", "sensor_window", "tile", "reference_lights"} or
                not isinstance(phong.get("machine_page", {}), dict) or
                any(type(phong.get(k)) is not int or not 16 <= phong[k] <= limit for k in ("width", "height")) or
                not isinstance(phong.get("exposure_stops", 0), (int, float)) or
                not -16 <= phong.get("exposure_stops", 0) <= 16):
            raise StudioAgentError(f"phong needs integer width and height 16..{limit} and exposure_stops -16..16")
        if tile is not None and "sensor_window" in phong:
            raise StudioAgentError("A phong request is a sensor window or a tile, not both")
        # reference_lights: no light ceiling but the GPU's (a second compile of
        # the shader, sized to its uniform room: studio_phong_lights.js)
        if type(phong.get("reference_lights", False)) is not bool:
            raise StudioAgentError("phong reference_lights must be true or false")
        window = phong.get("sensor_window", tile)
        if tile is not None and (not isinstance(tile, dict) or
                                 any(type(tile.get(k)) is not int or not 1 <= tile[k] <= MAX_RASTER
                                     for k in ("width", "height"))):
            raise StudioAgentError(f"A tile is at most {MAX_RASTER} a side")
        if window is not None:
            if (not isinstance(window, dict) or
                    set(window) != {"x", "y", "width", "height"} or
                    any(type(window[k]) is not int for k in window) or
                    window["x"] < 0 or window["y"] < 0 or
                    not 1 <= window["width"] <= phong["width"] or
                    not 1 <= window["height"] <= phong["height"] or
                    window["x"] + window["width"] > phong["width"] or
                    window["y"] + window["height"] > phong["height"]):
                raise StudioAgentError("sensor_window or tile must fit the full raster")
        if set(request) - {"schema", "operation", "settings", "objAssets", "phong"}:
            raise StudioAgentError("Unknown Studio phong request field")
        raw = json.dumps(request, allow_nan=False, separators=(",", ":")).encode()
        budget = 384 * 1024**2 if local_product and "machine_page" in phong else MAX_BYTES
        if len(raw) > budget:
            raise StudioAgentError("Studio request exceeds byte budget")
        if not self.lock.acquire(blocking=False):
            raise StudioAgentError("Studio Phong host is busy")
        try:
            result = self.session.run(json.loads(raw), self.timeout, "Studio Phong render")
        finally:
            self.lock.release()
        if result.get("ok") is not True:
            raise StudioAgentError(str(result.get("error", "Studio Phong render failed"))[:2048])
        frame = result.get("frame", {})
        data_url = frame.get("data_url", "")
        if not isinstance(data_url, str) or not data_url.startswith("data:image/png;base64,"):
            raise StudioAgentError("Studio Phong did not return a PNG")
        png = base64.b64decode(data_url.split(",", 1)[1], validate=True)
        # A machine page is cropped to the machine; otherwise the PNG is the frame asked for.
        page = frame.get("machinePage") if "machine_page" in phong else None
        size = ((window["width"], window["height"]) if window else
                ((page["crop"]["width"], page["crop"]["height"]) if isinstance(page, dict) and isinstance(page.get("crop"), dict)
                 else (phong["width"], phong["height"])))
        if (len(png) > MAX_BYTES or png[:8] != b"\x89PNG\r\n\x1a\n" or len(png) < 24 or
                ("machine_page" in phong and not isinstance(page, dict)) or
                not all(type(v) is int and 0 < v <= limit for v, limit in zip(size, (phong["width"], phong["height"]))) or
                int.from_bytes(png[16:20], "big") != size[0] or
                int.from_bytes(png[20:24], "big") != size[1]):
            raise StudioAgentError("Studio Phong PNG dimensions or size differ")
        product = {"content_type": "image/png", "encoding": "base64", "sha256": hashlib.sha256(png).hexdigest(),
                   "blob": base64.b64encode(png).decode(), "renderer": str(frame.get("renderer", ""))[:256]}
        if window is not None:
            if frame.get("tile" if tile is not None else "sensor_window") != window:
                raise StudioAgentError("Studio Phong sensor window receipt differs")
        if page is not None:
            # a tile's machine page is the whole sensor's: its regions and crop in sensor pixels
            full = (phong["width"], phong["height"]) if tile is not None else size
            product["machine_page"] = {"width": full[0], "height": full[1], "crop": page["crop"],
                                       "camera": page["camera"], "regions": page["regions"]}
            if "product_triangles" in page:
                product["machine_page"]["product_triangles"] = page["product_triangles"]
        return product


def render_tiled(host, request, *, tile=1024, guard=32, scale=1):
    """A Phong still of a sensor larger than one raster: `request`'s phong
    {width, height} drawn as tiles of at most `tile` pixels, each with a
    `guard` band on every side inside the sensor (the lens pass reaches its
    blur radius across a tile edge; the guard is discarded), joined, then
    box-filtered down by the integer `scale` (supersampling: the sensor is
    rendered `scale` times the stored size). Returns (PIL image, the machine
    page of the first tile or None; its regions and crop in sensor pixels, so
    divide them by `scale` for the stored image)."""
    import io

    from PIL import Image
    phong = request["phong"]
    width, height = phong["width"], phong["height"]
    if type(scale) is not int or scale < 1 or width % scale or height % scale:
        raise StudioAgentError("A tiled render's scale must divide its sensor")
    if tile + 2 * guard > MAX_RASTER:
        raise StudioAgentError(f"A tile and its guard must fit {MAX_RASTER}")
    joined = Image.new("RGB", (width, height))
    render = getattr(host, "render_product", host.render) if "machine_page" in phong else host.render
    page = None
    for y in range(0, height, tile):
        for x in range(0, width, tile):
            w, h = min(tile, width - x), min(tile, height - y)
            gx, gy = max(0, x - guard), max(0, y - guard)
            gw, gh = min(width, x + w + guard) - gx, min(height, y + h + guard) - gy
            product = render({**request, "phong": {**phong, "tile": {"x": gx, "y": gy, "width": gw, "height": gh}}})
            with Image.open(io.BytesIO(base64.b64decode(product["blob"]))) as drawn:
                joined.paste(drawn.convert("RGB").crop((x - gx, y - gy, x - gx + w, y - gy + h)), (x, y))
            if page is None and product.get("machine_page") is not None:
                page = product["machine_page"]
    if scale > 1:
        joined = joined.resize((width // scale, height // scale), Image.Resampling.BOX)
    return joined, page
