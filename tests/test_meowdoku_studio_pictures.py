"""studio_pictures: what a picture request may contain, who may read its receipt, and (opt-in) the real Nodus round trip.

The first tests never reach Nodus: the connection seam refuses, so requests stay queued and only the admission rules
run. The last test starts the real canvas host on a temporary canvas when NODUS_HEADLESS_TEST_DLL names the built
library, and carries a request through the real scene builder (Node) and the real FIFO. PhotoJobs is a recorder
there: no GPU is used.
"""
import json
import base64
import gzip
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]
from meowdoku import studio_agent, studio_pictures, studio_scene_operation  # noqa: E402

NODUS = ROOT.parent / "nodus"


class Products:
    def __init__(self, defaults):
        self.defaults = defaults

    def build(self, request):
        raise AssertionError("no request reaches the builder in these tests")


class Recorder:
    def __init__(self):
        self.calls = []

    def start(self, raw, saved_objects, *, owners=()):
        self.calls.append((raw[:4], saved_objects, owners))
        return {"digest": "d" * 64, "state": "recorded"}


def refuse(role, identity):
    raise OSError("no Nodus host in this test")


@pytest.fixture
def service(tmp_path):
    made = studio_pictures.StudioPictures(port=1, prefix="studio.product", products=Products(tmp_path), store_dir=tmp_path,
                                          photo_jobs=Recorder(), saved_objects_for=lambda account: account,
                                          claim=lambda account, digest: None, connect=refuse, log=lambda text: None)
    yield made
    made.close()


def test_a_request_is_admitted_and_replays_by_its_request_id(service):
    first = service.submit(7, ["account:7"], lambda: True, {"request_id": "a", "photo": {"resolution": 256}})
    assert first["state"] == "queued" and first["schema"] == "speaktome.picture.v1" and "job" not in first
    again = service.submit(7, ["account:7"], lambda: True, {"request_id": "a", "photo": {"resolution": 256}})
    assert again["replayed"] is True and again["picture_id"] == first["picture_id"]
    with pytest.raises(studio_pictures.PictureError) as changed:
        service.submit(7, ["account:7"], lambda: True, {"request_id": "a", "photo": {"resolution": 512}})
    assert changed.value.status == 409
    other = service.submit(8, ["account:8"], lambda: True, {"request_id": "a", "photo": {"resolution": 256}})
    assert other["picture_id"] != first["picture_id"], "a request id belongs to its account"


@pytest.mark.parametrize("body", [
    {"photo": {}}, {"request_id": "bad id"}, {"request_id": "a", "photo": []}, {"request_id": "a", "settings": "x"},
    {"request_id": "a", "operation": "scene"}, {"request_id": "a", "owners": ["account:1"]},
    {"request_id": "a", "photo": {"seconds": float("nan")}}, "text"])
def test_a_malformed_request_is_refused(service, body):
    with pytest.raises(studio_pictures.PictureError) as refused:
        service.submit(7, ["account:7"], lambda: True, body)
    assert refused.value.status == 400


def test_identity_comes_from_the_host_never_the_request(service):
    with pytest.raises(studio_pictures.PictureError) as refused:
        service.submit(7, [], lambda: True, {"request_id": "a"})
    assert refused.value.status == 401
    with pytest.raises(studio_pictures.PictureError):
        service.submit(7, ["account:7"], None, {"request_id": "a"})


def test_settings_are_required_without_baked_defaults(tmp_path):
    bare = studio_pictures.StudioPictures(port=1, prefix="studio.product", products=Products(None), store_dir=tmp_path,
                                          photo_jobs=Recorder(), saved_objects_for=lambda account: account,
                                          claim=lambda account, digest: None, connect=refuse, log=lambda text: None)
    try:
        with pytest.raises(studio_pictures.PictureError) as refused:
            bare.submit(7, ["account:7"], lambda: True, {"request_id": "a"})
        assert "settings are required" in str(refused.value)
        assert bare.submit(7, ["account:7"], lambda: True, {"request_id": "a", "settings": {}})["state"] == "queued"
    finally:
        bare.close()


def test_a_receipt_is_read_only_by_its_account_and_the_queue_is_bounded(service):
    receipts = [service.submit(7, ["account:7"], lambda: True, {"request_id": f"r{n}"})
                for n in range(studio_pictures.MAX_QUEUED)]
    assert service.status(7, receipts[0]["picture_id"])["state"] == "queued"
    with pytest.raises(studio_pictures.PictureError) as hidden:
        service.status(8, receipts[0]["picture_id"])
    assert hidden.value.status == 404
    with pytest.raises(studio_pictures.PictureError) as full:
        service.submit(7, ["account:7"], lambda: True, {"request_id": "one-too-many"})
    assert full.value.status == 429
    assert service.photo_jobs.calls == [], "nothing queued ever reached the photo service"


def test_compiled_studio_files_keep_their_receipt_and_account_gate(service):
    request = service.submit_compute(7, ["account:7"], lambda: True, {
        "request_id": "studio-d20", "operation": "studio.scene-physics",
        "arguments": {"capture": {"revision": 7, "state": {}}}})
    entry = service.entries[request["compute_id"]]
    files = {"scene.capture.json": '{"revision":7}',
             "studio.manifest.json": '{"schema":"compiled"}',
             "studio.wgsl": "@compute @workgroup_size(1) fn main() {}\n"}
    receipt = {"schema": "turing.studio-compiled-candidate.v1", "stage": "compiled-not-executed",
               "capture": "scene.capture.json", "manifest": "studio.manifest.json",
               "files": {name: {"bytes": len(value.encode()), "sha256": hashlib.sha256(value.encode()).hexdigest()}
                         for name, value in files.items()}}
    product = {"schema": studio_scene_operation.PRODUCT_SCHEMA, "receipt": receipt, "files": files}
    entry.result = service._physics_commit(entry, product)
    entry.end("committed")
    stored = service.product(7, entry.id)
    assert stored["manifestUrl"] == f"/api/compute/requests/{entry.id}/files/studio.manifest.json"
    assert service.product_file(7, entry.id, "studio.wgsl") == files["studio.wgsl"].encode()
    with pytest.raises(studio_pictures.PictureError) as hidden:
        service.product_file(8, entry.id, "studio.wgsl")
    assert hidden.value.status == 404
    with pytest.raises(studio_pictures.PictureError):
        service.product_file(7, entry.id, "other.wgsl")
    tampered = {**product, "files": {**files, "studio.wgsl": "changed"}}
    with pytest.raises(ValueError, match="differs"):
        studio_scene_operation.validate_compiled_bundle(tampered)


def test_large_studio_capture_crosses_the_bounded_nodus_queue_without_changing_its_bytes(service, monkeypatch):
    capture = {"revision": 7, "state": {"mesh": "a" * (33 * 1024 * 1024)}}
    raw = json.dumps(capture, separators=(",", ":")).encode()
    compressed = base64.b64encode(gzip.compress(raw)).decode("ascii")
    arguments = {"capture_gzip_b64": compressed, "capture_sha256": hashlib.sha256(raw).hexdigest()}
    receipt = service.submit_compute(7, ["account:7"], lambda: True, {
        "request_id": "large-studio", "operation": "studio.scene-physics", "arguments": arguments})
    request = service.entries[receipt["compute_id"]].request
    assert len(json.dumps(request).encode()) < 1024 * 1024
    assert studio_scene_operation.decode_capture(request) == capture
    with pytest.raises(ValueError, match="SHA-256"):
        studio_scene_operation.decode_capture({**request, "capture_sha256": "0" * 64})
    monkeypatch.setattr(studio_scene_operation, "MAX_CAPTURE_BYTES", 1024)
    with pytest.raises(ValueError, match="expanded budget"):
        studio_scene_operation.decode_capture(request)


def test_the_real_nodus_round_trip_when_the_library_is_named(tmp_path):
    library = os.environ.get("NODUS_HEADLESS_TEST_DLL")
    baked = ROOT / "build" / "dot-studio-agent-20261111"
    if not library or not (baked / "default-assets.json").is_file():
        pytest.skip("Set NODUS_HEADLESS_TEST_DLL (and PATH for its dependencies) and keep the baked Studio defaults to test")
    canvas, port = tmp_path / "studio.canvas", 47693
    blank = tmp_path / "blank.canvas"
    blank.write_text("CANVAS V4\n1 1 56\nOFFSET 0 0\n\n", encoding="utf-8")
    subprocess.run([sys.executable, str(NODUS / "tools" / "add_contract_port.py"), "--canvas", str(blank), "--out", str(canvas),
                    "--prefix", "studio.product", "--port", str(port), "--loan", "7200"], check=True, capture_output=True, timeout=60)
    host = subprocess.Popen([sys.executable, str(NODUS / "tools" / "run_canvas.py"), "--canvas", str(canvas), "--rate", "60",
                             "--acquire", "studio.product:4:7200", "--ticks", "18000"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for line in host.stdout:
            if "contract_ports" in line:
                break
        request = json.loads((baked / "default-1k-2x-request.json").read_text(encoding="utf-8"))
        defaults = tmp_path / "defaults.json"
        defaults.write_text(json.dumps(request["settings"]), encoding="utf-8")
        photo = {k: v for k, v in request["photo"].items() if k not in ("oversampling", "tiled")}
        photo.update(resolution=256, seconds=5)
        jobs, claims, granted = Recorder(), [], [True]
        service = studio_pictures.StudioPictures(
            port=port, prefix="studio.product", store_dir=tmp_path / "store", photo_jobs=jobs,
            products=studio_agent.StudioAgentProducts(baked / "default-assets.json", defaults=defaults),
            saved_objects_for=lambda account: {"account": account}, claim=lambda account, digest: claims.append((account, digest)),
            log=lambda text: None)
        try:
            def finish(receipt):
                end = time.time() + 200
                while receipt["state"] not in studio_pictures.TERMINAL and time.time() < end:
                    time.sleep(0.2)
                    receipt = service.status(7, receipt["picture_id"])
                return receipt
            done = finish(service.submit(7, ["account:7"], lambda: granted[0], {"request_id": "real-1", "photo": photo}))
            assert done["state"] == "committed" and done["job"]["digest"] == "d" * 64
            assert done["status_url"].endswith("d" * 64)
            assert jobs.calls == [(b"MRP1", {"account": 7}, ("account:7",))] and claims == [(7, "d" * 64)]
            granted[0] = False
            refused = finish(service.submit(7, ["account:7"], lambda: granted[0], {"request_id": "real-2", "photo": photo}))
            assert refused["state"] == "refused" and len(jobs.calls) == 1
            assert not list((tmp_path / "store" / "requests").glob("*.json")), "payloads are released after reconciliation"
            assert not list((tmp_path / "store" / "results").glob("*.json"))
        finally:
            service.close()
    finally:
        host.kill()
        host.wait(timeout=10)


def test_compiled_scene_transport_compresses_without_losing_artifact_bytes(monkeypatch):
    files={"scene.capture.json":'{"mesh":"'+"1234567890"*10000+'"}',
           "scene.manifest.json":'{"schema":"compiled"}'}
    receipt={"schema":"turing.studio-compiled-candidate.v1","stage":"compiled-not-executed",
             "capture":"scene.capture.json","manifest":"scene.manifest.json",
             "files":{name:{"bytes":len(text.encode()),"sha256":hashlib.sha256(text.encode()).hexdigest()}
                      for name,text in files.items()}}
    product={"schema":studio_scene_operation.PRODUCT_SCHEMA,"receipt":receipt,"files":files}
    monkeypatch.setattr(studio_scene_operation,"MAX_RESULT_BYTES",4096)
    packed=studio_scene_operation.pack_compiled_bundle(product)
    assert packed['schema']==studio_scene_operation.COMPRESSED_PRODUCT_SCHEMA
    assert len(json.dumps(packed).encode())<4096
    assert studio_scene_operation.unpack_compiled_bundle(packed)==product
    for bad in ({**packed,'bytes':packed['bytes']-1},{**packed,'sha256':'0'*64},
                {**packed,'gzip_base64':packed['gzip_base64'][:-8]}):
        with pytest.raises(ValueError):studio_scene_operation.unpack_compiled_bundle(bad)


class Library:
    """The OBJ library seam: assets by digest, refused like obj_assets.Store."""
    def __init__(self, assets):
        self.assets, self.reads = assets, []

    def get(self, digest, account_id=None, *, geometry=True):
        from meowdoku.obj_assets import AssetError
        self.reads.append((digest, account_id))
        if digest not in self.assets:
            raise AssetError('OBJ asset unavailable', 404)
        return self.assets[digest]


def test_obj_assets_come_from_the_library_never_the_request(tmp_path):
    scene_digest, subject_digest = 'a' * 64, 'b' * 64
    library = Library({scene_digest: {'digest': scene_digest, 'geometry': 'scene'},
                       subject_digest: {'digest': subject_digest, 'geometry': 'subject'}})
    made = studio_pictures.StudioPictures(port=1, prefix="studio.product", products=Products(None), store_dir=tmp_path,
                                          photo_jobs=Recorder(), saved_objects_for=lambda account: account,
                                          claim=lambda account, digest: None, obj_assets=library, connect=refuse,
                                          log=lambda text: None)
    try:
        settings = {"object": {"design": {"base-shape": "obj", "source_asset": subject_digest}},
                    "lighting": {}, "camera": {},
                    "scene": {"source_asset": scene_digest, "width": 1, "placement": "place",
                              "material_mode": "studio-catalogue"}}
        receipt = made.submit(7, ["account:7"], lambda: True, {"request_id": "stage", "settings": settings})
        entry = made.entries[receipt["picture_id"]]
        assert [asset["digest"] for asset in entry.request["objAssets"]] == [subject_digest, scene_digest]
        assert library.reads == [(subject_digest, 7), (scene_digest, 7)]
        with pytest.raises(studio_pictures.PictureError):
            made.submit(7, ["account:7"], lambda: True, {"request_id": "own", "settings": settings, "objAssets": []})
        missing = {**settings, "scene": {**settings["scene"], "source_asset": "c" * 64}}
        with pytest.raises(studio_pictures.PictureError) as refused:
            made.submit(7, ["account:7"], lambda: True, {"request_id": "missing", "settings": missing})
        assert refused.value.status == 404
        plain = made.submit(7, ["account:7"], lambda: True, {"request_id": "plain", "settings": {"lighting": {}}})
        assert "objAssets" not in made.entries[plain["picture_id"]].request
    finally:
        made.close()
    bare = studio_pictures.StudioPictures(port=1, prefix="studio.product", products=Products(None), store_dir=tmp_path / "b",
                                          photo_jobs=Recorder(), saved_objects_for=lambda account: account,
                                          claim=lambda account, digest: None, connect=refuse, log=lambda text: None)
    try:
        with pytest.raises(studio_pictures.PictureError) as refused:
            bare.submit(7, ["account:7"], lambda: True, {"request_id": "stage", "settings": settings})
        assert refused.value.status == 503
    finally:
        bare.close()


def test_a_phong_picture_is_a_png_product_and_never_a_ray_job(service):
    service.products.defaults = None
    with pytest.raises(studio_pictures.PictureError):
        service.submit(7, ["account:7"], lambda: True, {"request_id": "p1", "phong": {"width": 64, "height": 48}})
    settings = {"object": {}, "lighting": {}, "camera": {}}
    for bad in ({"phong": {"width": 64, "height": 48}, "photo": {}}, {"phong": "64x48"}):
        with pytest.raises(studio_pictures.PictureError):
            service.submit(7, ["account:7"], lambda: True, {"request_id": "p2", "settings": settings, **bad})
    receipt = service.submit(7, ["account:7"], lambda: True,
                             {"request_id": "p3", "settings": settings, "phong": {"width": 64, "height": 48}})
    entry = service.entries[receipt["compute_id"]]
    assert entry.operation == "studio.phong" and entry.request["operation"] == "phong"
    raw = b"\x89PNG\r\n\x1a\nbytes"
    product = {"content_type": "image/png", "encoding": "base64",
               "sha256": hashlib.sha256(raw).hexdigest(), "blob": base64.b64encode(raw).decode()}
    entry.result = service._phong_commit(entry, product)
    entry.end("committed")
    assert entry.result["picture_url"] == f"/api/compute/requests/{entry.id}/files/picture.png"
    assert service.product_file(7, entry.id, "picture.png") == raw
    with pytest.raises(studio_pictures.PictureError):
        service.product_file(8, entry.id, "picture.png")
    assert service.photo_jobs.calls == []


def test_a_machine_page_takes_its_regions_from_the_machine_never_the_caller(tmp_path, monkeypatch):
    from meowdoku import obj_assets
    digest = 'd' * 64
    library = Library({digest: {'digest': digest, 'source_sha256': 'e' * 64, 'geometry': 'scene'}})
    asked = []

    def regions(machine, source_sha256):
        asked.append((machine, source_sha256))
        if machine["studio_part"] != "crt-oscilloscope":
            raise obj_assets.AssetError('The scene asset is not this Studio part at this turn', 409)
        return {"regions": [{"id": "knob", "role": "control", "points_m": [[0, 0, 0]]}],
                "obj_bounds_m": {"min": [0, 0, 0], "max": [1, 1, 1]}}
    monkeypatch.setattr(obj_assets, "studio_part_regions", regions)
    made = studio_pictures.StudioPictures(port=1, prefix="studio.product", products=Products(None), store_dir=tmp_path,
                                          photo_jobs=Recorder(), saved_objects_for=lambda account: account,
                                          claim=lambda account, digest: None, obj_assets=library, connect=refuse,
                                          log=lambda text: None)
    try:
        settings = {"lighting": {}, "camera": {}, "scene": {"source_asset": digest, "width": 1, "placement": "place",
                                                            "material_mode": "studio-catalogue"}}
        page = {"machine": {"studio_part": "crt-oscilloscope"}, "oblique": [0.2, 0.2]}
        receipt = made.submit(7, ["account:7"], lambda: True, {"request_id": "page", "settings": settings,
                                                                "phong": {"width": 64, "height": 48, "machine_page": page}})
        entry = made.entries[receipt["compute_id"]]
        assert entry.request["phong"]["machine_page"] == {"oblique": [0.2, 0.2], **regions(page["machine"], 'e' * 64)}
        assert asked[0] == ({"studio_part": "crt-oscilloscope"}, 'e' * 64)
        for bad, status in (({**page, "regions": []}, 400), ({"oblique": [0, 0]}, 400),
                            ({"machine": {"studio_part": "other"}}, 409)):
            with pytest.raises(studio_pictures.PictureError) as refused:
                made.submit(7, ["account:7"], lambda: True, {"request_id": "bad", "settings": settings,
                                                             "phong": {"width": 64, "height": 48, "machine_page": bad}})
            assert refused.value.status == status
        raw = b"\x89PNG\r\n\x1a\nbytes"
        layout = {"width": 60, "height": 40, "crop": {"x": 2, "y": 4, "width": 60, "height": 40}, "camera": {},
                  "regions": [{"id": "knob", "role": "control", "box_px": [1, 2, 3, 4]}]}
        product = {"content_type": "image/png", "encoding": "base64", "sha256": hashlib.sha256(raw).hexdigest(),
                   "blob": base64.b64encode(raw).decode(), "machine_page": layout}
        entry.result = made._phong_commit(entry, product)
        entry.end("committed")
        assert entry.result["machine_page_url"] == f"/api/compute/requests/{entry.id}/files/machine_page.json"
        assert made.product_file(7, entry.id, "picture.png") == raw
        assert json.loads(made.product_file(7, entry.id, "machine_page.json")) == layout
    finally:
        made.close()
