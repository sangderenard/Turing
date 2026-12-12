"""Captured-scene operation bounds; real GL smoke is explicitly opted in."""
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
from meowdoku.studio_agent import StudioAgentProducts, StudioAgentError, product_bytes, commit_studio_ray
from meowdoku.studio_phong import StudioPhongHost, validate_camera

I = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
CAMERA = {"view": I, "projection": I, "width": 320, "height": 320}


class StudioPhongTests(unittest.TestCase):
    def test_camera_bounds(self):
        self.assertEqual(validate_camera(CAMERA), CAMERA)
        for patch in ({"width": True}, {"width": 2049}, {"height": 15}, {"view": [0]*16},
                      {"view": [math.nan]*16}, {"projection": [math.inf]*16}, {"url": "https://example.com"}):
            with self.assertRaises(StudioAgentError):
                validate_camera({**CAMERA, **patch})

    def test_explicit_product_seam_and_no_ray_commit(self):
        raw = b"bounded PNG product"
        product = {"content_type": "image/png", "encoding": "base64",
                   "sha256": hashlib.sha256(raw).hexdigest(), "blob": base64.b64encode(raw).decode()}
        host = Mock()
        host.render.return_value = product
        with tempfile.TemporaryDirectory() as folder:
            assets = Path(folder) / "assets.json"
            assets.write_text("{}")
            worker = StudioAgentProducts(assets, node="node", phong_host=host)
            request = {"schema": "turing.studio-agent-request.v1", "operation": "render-captured", "camera": CAMERA}
            self.assertEqual(worker.build(request), product)
            host.render.assert_called_once_with(CAMERA)
            for patch in ({"settings": {}}, {"sceneAsset": {}}, {"shader": "untrusted"}, {"schema": "wrong"}):
                with self.assertRaises(StudioAgentError):
                    worker.build({**request, **patch})
            worker.phong_host = None
            with self.assertRaisesRegex(StudioAgentError, "no trusted captured"):
                worker.build(request)
        jobs = Mock()
        with self.assertRaises(StudioAgentError):
            commit_studio_ray(product, authorize=lambda: True, photo_jobs=jobs, saved_objects=None, owners=("owner",))
        jobs.start.assert_not_called()

    def test_loopback_capability_and_cleanup(self):
        with tempfile.TemporaryDirectory() as folder:
            scene = Path(folder) / "scene.json"
            scene.write_text(json.dumps({"schema": "turing.studio-scene-asset.v1", "identity": "test",
                                        "render": {"shaders": {"vertex": "trusted", "fragment": "trusted"}}}))
            host = StudioPhongHost(scene, chrome=Path(sys.executable))
            urls = []
            def browser(command, **kwargs):
                url = command[-1]
                urls.append(url)
                base = url.rsplit("/", 1)[0]
                origin = "/".join(url.split("/")[:3])
                with urlopen(base + "/standalone_studio.js", timeout=2) as response:
                    self.assertEqual(response.read(), host.sources["standalone_studio.js"])
                for req in (origin + "/index.html", base + "/../studio_agent.py",
                            Request(url, headers={"Host": "attacker.example"}),
                            Request(base + "/receipt", data=b"{}", headers={"Origin": "https://attacker.example"})):
                    with self.assertRaises(HTTPError) as error:
                        urlopen(req, timeout=2)
                    self.assertEqual(error.exception.code, 404)
                with urlopen(Request(base + "/receipt", data=b'{"ok":false,"error":"renderer refused"}',
                                     headers={"Origin": origin}), timeout=2) as response:
                    self.assertEqual(response.status, 204)
                process = Mock()
                process.pid = 123456789
                return process
            with patch("meowdoku.studio_phong.subprocess.Popen", side_effect=browser), \
                    patch("meowdoku.studio_phong.subprocess.run"), patch("meowdoku.studio_phong.os.killpg", create=True):
                with self.assertRaisesRegex(StudioAgentError, "renderer refused"):
                    host.render(CAMERA)
            self.assertFalse(host.lock.locked())
            with self.assertRaises(OSError):
                urlopen(urls[0], timeout=1)

    @unittest.skipUnless(os.environ.get("STUDIO_PHONG_GL_CHECK"), "opt-in actual Chrome software-WebGL render")
    def test_actual_shared_full_scene(self):
        scene = ROOT / "build/dot-studio-game-transfer-20261110/complete-studio.scene-asset.json"
        asset = json.loads(scene.read_bytes())
        host = StudioPhongHost(scene, chrome=Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"))
        f = 1/math.tan((asset["render"]["referenceCamera"].get("fovDegrees") or 50)*math.pi/360)
        camera = {"view": asset["render"]["referenceCamera"]["view"], "width": 320, "height": 320,
                  "projection": [f,0,0,0,0,f,0,0,0,0,-30.01/29.99,-1,0,0,-.6/29.99,0]}
        first = product_bytes(host.render(camera), content_type="image/png")
        changed = {**camera, "view": list(camera["view"])}
        changed["view"][12] += .4
        second = product_bytes(host.render(changed), content_type="image/png")
        self.assertNotEqual(first, second)
        self.assertTrue(first.startswith(b"\x89PNG\r\n\x1a\n"))
        receipt = ROOT / "build/dot-standalone-studio-20261111/receipt.json"
        if receipt.exists():
            previous = json.loads(receipt.read_text())
            self.assertEqual(hashlib.sha256(first).hexdigest(), previous["images"][0]["sha256"])
        print(json.dumps({**host.describe(), "png_sha256": hashlib.sha256(first).hexdigest(),
                          "changed_camera_sha256": hashlib.sha256(second).hexdigest(), "bytes": len(first)}), flush=True)


if __name__ == "__main__":
    unittest.main()


from meowdoku.studio_phong import StudioPhongSettingsHost  # noqa: E402

PHONG = {"schema": "turing.studio-agent-request.v1", "operation": "phong", "phong": {"width": 64, "height": 48}}


class StudioPhongSettingsTests(unittest.TestCase):
    def host(self, folder, **kwargs):
        web = Path(folder) / "web"
        (web / "shaders").mkdir(parents=True)
        (web / "assets.json").write_text("{}")
        (web / "a.js").write_text("export const a=1;")
        (web / "shaders" / "s.glsl").write_text("void main(){}")
        (Path(folder) / "secret.py").write_text("no")
        return StudioPhongSettingsHost(chrome=Path(sys.executable), assets=web / "assets.json", **kwargs)

    def test_request_bounds(self):
        with tempfile.TemporaryDirectory() as folder:
            host = self.host(folder)
            for bad in ({**PHONG, "operation": "ray-payload"}, {**PHONG, "phong": {"width": 15, "height": 48}},
                        {**PHONG, "phong": {"width": 64, "height": 2049}}, {**PHONG, "phong": {"width": 64.0, "height": 48}},
                        {**PHONG, "phong": {"width": 64, "height": 48, "exposure_stops": 17}},
                        {**PHONG, "phong": {"width": 64, "height": 48, "shader": "x"}}, {**PHONG, "url": "https://example.com"}):
                with self.assertRaises(StudioAgentError):
                    host.render(bad)
            for window in ({"x": -1, "y": 0, "width": 4, "height": 4},
                           {"x": 62, "y": 0, "width": 4, "height": 4},
                           {"x": 0, "y": 0, "width": 0, "height": 4},
                           {"x": 0, "y": 0, "width": 4, "height": 4, "url": "x"}):
                with self.assertRaisesRegex(StudioAgentError, "sensor_window"):
                    host.render({**PHONG, "phong": {**PHONG["phong"], "sensor_window": window}})

    def test_serves_only_the_exported_web_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            host = self.host(folder)
            self.assertEqual(host.web_file("a.js"), b"export const a=1;")
            self.assertEqual(host.web_file("shaders/s.glsl"), b"void main(){}")
            for name in ("../secret.py", "assets.json", "shaders/../a.js", "shaders/x/s.glsl", "C:/x.js", "a\\b.js", "", "missing.js"):
                self.assertIsNone(host.web_file(name), name)

    def test_page_runs_and_reports_through_the_loopback_page(self):
        # One browser serves every render: the page takes each job from the
        # long poll and posts its receipt under the job's id.
        with tempfile.TemporaryDirectory() as folder:
            host = self.host(folder, renderer="software")
            launched = []

            def page(base, origin):
                for name in ("run.js", "a.js", "shaders/s.glsl", "assets.json", "defaults.json"):
                    with urlopen(base + "/" + name, timeout=2) as response:
                        self.assertEqual(response.status, 200)
                with self.assertRaises(HTTPError):
                    urlopen(base + "/../secret.py", timeout=2)
                for _ in range(2):
                    with urlopen(base + "/job", timeout=30) as response:
                        job = json.loads(response.read())
                    self.assertEqual(job["request"]["phong"], PHONG["phong"])
                    receipt = json.dumps({"id": job["id"], "ok": False, "error": "no WebGL2"}).encode()
                    with urlopen(Request(base + "/receipt", data=receipt, headers={"Origin": origin}), timeout=2):
                        pass

            def browser(command, **kwargs):
                launched.append(command)
                self.assertIn("--use-angle=swiftshader", command)
                threading.Thread(target=page, args=(command[-1].rsplit("/", 1)[0], "/".join(command[-1].split("/")[:3])),
                                 daemon=True).start()
                process = Mock()
                process.pid = 123456789
                process.poll.return_value = None
                return process
            with patch("meowdoku.studio_phong.subprocess.Popen", side_effect=browser), \
                    patch("meowdoku.studio_phong.subprocess.run"), patch("meowdoku.studio_phong.os.killpg", create=True):
                for _ in range(2):
                    with self.assertRaisesRegex(StudioAgentError, "no WebGL2"):
                        host.render(PHONG)
                self.assertEqual(len(launched), 1)
                host.close()
            self.assertFalse(host.lock.locked())

    def test_renderer_is_gpu_or_software(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(self.host(folder).session.renderer, "gpu")
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(StudioAgentError, "renderer"):
                self.host(folder, renderer="vulkan")

    def test_agent_routes_phong_to_the_settings_host_only(self):
        raw = b"png"
        product = {"content_type": "image/png", "encoding": "base64",
                   "sha256": hashlib.sha256(raw).hexdigest(), "blob": base64.b64encode(raw).decode()}
        with tempfile.TemporaryDirectory() as folder:
            assets = Path(folder) / "assets.json"
            assets.write_text("{}")
            host = Mock()
            host.render.return_value = product
            worker = StudioAgentProducts(assets, node="node", settings_phong_host=host)
            self.assertEqual(worker.build(PHONG), product)
            host.render.assert_called_once_with(PHONG)
            worker.settings_phong_host = None
            with self.assertRaisesRegex(StudioAgentError, "no Studio Phong renderer"):
                worker.build(PHONG)

    @unittest.skipUnless(os.environ.get("STUDIO_PHONG_GL_CHECK"), "opt-in actual Chrome software-WebGL render")
    def test_actual_machine_on_the_product_stage(self):
        # The lab scope from engine_toy's catalogue, on the product stage, drawn by the page's own Phong.
        from meowdoku import obj_assets
        sys.path.insert(0, str(ROOT / "examples/meowdoku"))   # material_catalog, as the server imports it
        source = obj_assets.studio_part_source({"name": "scope", "studio_part": "crt-oscilloscope", "yaw_deg": 180})
        with tempfile.TemporaryDirectory() as folder:
            store = obj_assets.Store(Path(folder), None, Path(os.environ["SPECTRAL_ANALYZER_ROOT"]))
            asset = {"digest": hashlib.sha256(source["obj"].encode()).hexdigest(), "name": "scope",
                     "geometry": store._parse(source["obj"], source["mtl"])}
        host = StudioPhongSettingsHost(chrome=Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
                                       assets=Path(os.environ.get("STUDIO_PHONG_ASSETS", ROOT / "build/meowdoku/web/assets.json")),
                                       defaults=ROOT / "examples/meowdoku/deploy/studio_defaults.json",
                                       modules=ROOT / "examples/meowdoku/web", timeout=240)
        camera = {"fov_degrees": 30, "aperture_radius_m": 0.002, "focus_distance_m": 1.5,
                  "eye_m": [-0.5864, 0.2611, -1.1231], "target_m": [0, -0.195, 0.18]}
        request = {**PHONG, "phong": {"width": 320, "height": 240},
                   "settings": {"object": "default", "lighting": "default", "camera": camera,
                                "scene": {"source_asset": asset["digest"], "width": 1.2467191601049867,
                                          "placement": "place", "material_mode": "studio-catalogue"}},
                   "objAssets": [asset]}
        with_scope = product_bytes(host.render(request), content_type="image/png")
        bare = {**{k: v for k, v in request.items() if k != "objAssets"},
                "settings": {k: v for k, v in request["settings"].items() if k != "scene"}}
        without = product_bytes(host.render(bare), content_type="image/png")
        self.assertEqual(with_scope[:8], b"\x89PNG\r\n\x1a\n")
        self.assertNotEqual(with_scope, without)
