"""Owner isolation, immutable source binding and existing photo-path integration."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import numpy as np
import pytest
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / 'examples')]
from meowdoku import obj_assets, marble_objects, marble_photo
from meowdoku.accounts import Accounts
from tests.test_meowdoku_marble_photo import _saved_object, _wire

ROOT = Path(__file__).resolve().parents[1]
SPECTRAL = Path(os.environ.get('SPECTRAL_ANALYZER_ROOT', ROOT.parent / 'spectral-analyzer'))
OBJ = 'v 0 0 0\nv 2 0 0\nv 0 1 0\nf 1 2 3\n'

@pytest.fixture
def library(tmp_path):
    accounts = Accounts(tmp_path / 'accounts.db')
    alice = accounts.signup('alice', 'test-password-alice')['id']
    bob = accounts.signup('bobby', 'test-password-bobby')['id']
    return obj_assets.Store(tmp_path / 'assets', accounts, SPECTRAL), alice, bob


def test_coloured_mtl_terms_reach_private_asset_geometry(library):
    store, alice, bob = library
    obj = ('mtllib source.mtl\n'
           'v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\n'
           'usemtl coloured\nf 1 2 3\n'
           'usemtl matte\nf 1 3 4\n')
    mtl = ('newmtl matte\nKa 0.2 0.3 0.4\nKs 0 0 0\nNs 10\n'
           'newmtl coloured\nKa 0.1 0.2 0.3\n'
           'Kd 0.7 0.4 0.1\nKs 0.9 0.2 0.6\nNs 80\n')
    digest = store.put({'name': 'Authored MTL', 'obj': obj, 'mtl': mtl}, alice)['digest']
    geometry = store.get(digest, alice)['geometry']
    names = geometry['material_names']
    assert [names[index] for index in geometry['material_ids']] == ['coloured', 'matte']
    assert geometry['material_terms'][names.index('coloured')]['ks'] == [0.9, 0.2, 0.6]
    assert geometry['material_terms'][names.index('coloured')]['ka'] == [0.1, 0.2, 0.3]
    assert geometry['material_terms'][names.index('matte')]['ks'] == [0.0, 0.0, 0.0]
    assert geometry['material_terms'][names.index('matte')]['ns'] == 10.0
    assert store.source(digest, alice, mtl=True) == mtl.encode()
    with pytest.raises(obj_assets.AssetError):
        store.get(digest, bob)


def snapshot(store, owner):
    digest = store.put({'name': 'Triangle', 'obj': OBJ}, owner)['digest']
    asset = store.get(digest, owner)
    packet = obj_assets.subject_packet(asset, 0)
    value = _saved_object(packet['positions'], packet['normals'], packet['id'])
    value['generator'] = 'meowdoku-imported-object-v1'
    value['design'] = {'base-shape': 'obj', 'kind': 'clear', 'source_asset': digest,
                       'material_mode': 'studio-shell', 'shell': 'glass'}
    value['derived'] = {'massKg': None, 'massExact': False, 'validForRoll': False,
                        'centerM': None, 'inertiaKgM2': None, 'components': [],
                        'principalMoments': [], 'mechanicsNote': 'Imported mesh mechanics have not been certified'}
    return value, packet


def test_private_immutable_and_public_access(library):
    store, alice, bob = library
    value = {'name': 'Triangle', 'obj': OBJ}
    digest = store.put(value, alice)['digest']
    assert store.put(value, alice)['duplicate']
    for viewer in (None, bob):
        assert [item['name'] for item in store.entries(viewer)] == ['Stanford Bunny']
        assert not store.entries(viewer)[0]['owned']
    for user in (None, bob):
        with pytest.raises(obj_assets.AssetError) as exc:
            store.source(digest, user)
        assert exc.value.status == 404
    other = store.put(value, bob)['digest']
    assert other != digest
    assert store.source(digest, alice) == OBJ.encode()
    with pytest.raises(obj_assets.AssetError):
        store.publish(digest, bob, attribution='credit')
    store.publish(digest, alice, attribution='Test triangle by Alice')
    assert store.get(digest)['readOnly'] and not store.get(digest)['owned']
    assert store.source(digest) == OBJ.encode()


def test_imported_snapshots_and_photo_bind_source(library, tmp_path):
    assets, alice, bob = library
    value, packet = snapshot(assets, alice)
    objects = marble_objects.Store(tmp_path / 'objects', assets).for_account(alice)
    digest = objects.put(value)['digest']
    assert objects.entries()[0]['massKg'] is None
    assert objects.for_account(bob).entries() == []
    with pytest.raises(marble_objects.ObjectError):
        objects.for_account(bob).get(digest)
    wire = _wire(None, packet['positions'], packet['normals'], packet['id'], object_snapshot=value)
    assert marble_photo.decode_upload(wire, objects)[3]['exposure_snapshot'] == value
    with pytest.raises(marble_photo.PhotoError):
        marble_photo.decode_upload(wire, objects.for_account(bob))
    bad = json.loads(json.dumps(value)); bad['derived']['massKg'] = 1
    with pytest.raises(marble_objects.ObjectError, match='certified'):
        objects.put(bad)
    changed = packet.copy(); changed['positions'][0, 0] += .1
    bad = json.loads(json.dumps(value)); bad['geometry_sha256'] = hashlib.sha256(changed.tobytes()).hexdigest()
    with pytest.raises(marble_objects.ObjectError, match='source asset'):
        objects.put(bad)
    with pytest.raises(marble_photo.PhotoError, match='source asset'):
        marble_photo.decode_upload(_wire(None, changed['positions'], changed['normals'], changed['id'], object_snapshot=bad), objects)


@pytest.mark.parametrize('body', [ {'name':'bad','obj':OBJ,'visibility':'public'}, {'name':'bad','obj':'mtllib ../../secret\n'+OBJ}, {'name':'bad','obj':'v 0 0 0\nv 1 0 0\nf 1 2 3'}, {'name':'bad','obj':'v 0 0 0\nv 1 0 0\nv 2 0 0\nf 1 2 3'} ])
def test_invalid_or_external_sources_refused(library, body):
    store, alice, _ = library
    with pytest.raises(obj_assets.AssetError): store.put(body, alice)
    assert [item['name'] for item in store.entries(alice)] == ['Stanford Bunny']


def test_javascript_packet_matches_python(library, tmp_path):
    store, alice, _ = library
    value, packet = snapshot(store, alice)
    asset = store.get(value['design']['source_asset'], alice)
    path = tmp_path / 'asset.json'; path.write_text(json.dumps(asset))
    script = """
import fs from 'node:fs';
import {registerObjAsset,importedObjectGeometry} from './examples/meowdoku/web/marble_imported_object.js';
import {geometrySha256} from './examples/meowdoku/web/marble_object.js';
const asset=registerObjAsset(JSON.parse(fs.readFileSync(process.argv[1],'utf8')));
console.log(await geometrySha256(importedObjectGeometry({source_asset:asset.digest,material_mode:'studio-shell'},0)));
"""
    result = subprocess.run(['node', '--input-type=module', '-e', script, str(path)], cwd=ROOT, check=True, capture_output=True, text=True, timeout=15)
    assert result.stdout.strip() == hashlib.sha256(packet.tobytes()).hexdigest()

def test_http_library_isolation_and_resource_admission(tmp_path, monkeypatch):
    import http.client
    import threading
    from http.server import ThreadingHTTPServer
    from meowdoku import server
    web = tmp_path / 'web'; web.mkdir()
    (web / 'boards.json').write_text('{"boards":[],"levels":{}}')
    sessions = server.Sessions(web, None)
    alice = sessions.accounts.signup('alice', 'test-password-alice')['id']
    bob = sessions.accounts.signup('bobby', 'test-password-bobby')['id']
    tokens = {user: sessions.accounts.create_session(user) for user in (alice, bob)}
    httpd = ThreadingHTTPServer(('127.0.0.1', 0), server.make_handler(sessions))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    def request(method, path, user=None, body=None, extra=None):
        headers = {'Content-Type': 'application/json'}
        if user is not None: headers['Cookie'] = server.ACCOUNT_COOKIE + '=' + tokens[user]
        headers.update(extra or {})
        connection = http.client.HTTPConnection('127.0.0.1', httpd.server_port, timeout=5)
        connection.request(method, path, body=None if body is None else json.dumps(body), headers=headers)
        response = connection.getresponse(); raw = response.read(); status = response.status
        connection.close()
        return status, raw
    try:
        assert request('POST', '/api/obj_assets', body={'name':'T','obj':OBJ})[0] == 403
        status, raw = request('POST', '/api/obj_assets', alice, {'name':'T','obj':OBJ})
        assert status == 201, raw
        digest = json.loads(raw)['digest']
        for user in (None, bob):
            assert [e['name'] for e in json.loads(request('GET', '/api/obj_assets', user)[1])['entries']] == ['Stanford Bunny']
            for suffix in ('', '/source', '/mtl'):
                assert request('GET', '/api/obj_assets/' + digest + suffix, user)[0] == 404
        assert request('GET', '/api/obj_assets/' + digest + '/source', alice) == (200, OBJ.encode())
        assert any(e['digest']==digest and e['owned'] for e in json.loads(request('GET', '/api/account/assets', alice)[1])['obj_assets'])
        sessions.obj_assets.publish(digest, alice, attribution='Alice test fixture')
        assert any(e['digest']==digest and e['readOnly'] for e in json.loads(request('GET', '/api/obj_assets')[1])['entries'])
        assert request('GET', '/api/obj_assets/' + digest + '/source') == (200, OBJ.encode())
        assert json.loads(request('GET', '/api/obj_assets/' + digest)[1])['geometry']['vertices']
        assert request('POST', '/api/obj_assets', body={'name':'Guest', 'obj':OBJ})[0] == 403
        # A body that stalls, or trickles below the minimum rate, gets 408 and
        # releases UPLOAD_LOCK, so the next ordinary import still succeeds.
        import socket, time
        def partial(parts, pause):
            raw = socket.create_connection(('127.0.0.1', httpd.server_port), timeout=10)
            head = ('POST /api/obj_assets HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n'
                    'Content-Length: 100000\r\nCookie: ' + server.ACCOUNT_COOKIE + '=' + tokens[alice] + '\r\n\r\n')
            raw.sendall(head.encode())
            started = time.monotonic()
            try:
                for part in parts:
                    raw.sendall(part); time.sleep(pause)
            except OSError:
                pass
            answer = raw.recv(65536).decode('latin-1')
            raw.close()
            return answer.split(' ', 2)[1], time.monotonic() - started
        monkeypatch.setattr(obj_assets, 'UPLOAD_RECV_TIMEOUT', 0.5)
        status, elapsed = partial([b'{"name"'], 0)
        assert status == '408' and elapsed < 5
        monkeypatch.setattr(obj_assets, 'UPLOAD_RECV_TIMEOUT', 5.0)
        monkeypatch.setattr(obj_assets, 'UPLOAD_GRACE_SECONDS', 0.3)
        monkeypatch.setattr(obj_assets, 'UPLOAD_MIN_RATE', 10**12)
        status, elapsed = partial([b'{'] * 8, 0.2)
        assert status == '408' and elapsed < 5
        status, raw = request('POST', '/api/obj_assets', alice, {'name':'T2','obj':OBJ})
        assert status == 201, raw
        monkeypatch.setattr(obj_assets, 'upload_capacity', lambda _directory: 1)
        assert request('POST', '/api/obj_assets', alice, {'name':'T','obj':OBJ})[0] == 413
    finally:
        httpd.shutdown(); httpd.server_close(); sessions.marble_photos._sweep_stop.set()

def test_guest_public_source_and_photo_admission_without_asset_write(library, tmp_path):
    assets, alice, _ = library
    value, packet = snapshot(assets, alice)
    source = value['design']['source_asset']
    objects = marble_objects.Store(tmp_path / 'objects', assets)
    owner = objects.for_account(alice)
    saved_digest = owner.put(value)['digest']
    guest = objects.for_account(None)
    inline = _wire(None, packet['positions'], packet['normals'], packet['id'], object_snapshot=value)
    retained = _wire(saved_digest, packet['positions'], packet['normals'], packet['id'])
    # Both paths must fail while the real owner's source is private.
    for wire in (inline, retained):
        with pytest.raises(marble_photo.PhotoError) as exc:
            marble_photo.decode_upload(wire, guest)
        assert exc.value.status == 404
    with pytest.raises(marble_objects.ObjectError): guest.validate_source(value)
    assets.publish(source, alice, attribution='Isolated Alice triangle fixture')
    before = {p.name: p.read_bytes() for p in assets.directory.iterdir()}
    assert guest.validate_source(value).tobytes() == packet.tobytes()
    assert guest.get(saved_digest)['design']['source_asset'] == source
    assert guest.entries()[0]['digest'] == saved_digest
    assert assets.source(source, None) == OBJ.encode()
    for wire in (inline, retained):
        positions, ids, _, config, _ = marble_photo.decode_upload(wire, guest)
        np.testing.assert_array_equal(positions.reshape(-1, 9), packet['positions'])
        np.testing.assert_array_equal(ids, packet['id'])
        assert config['geometry_sha256'] == value['geometry_sha256']
    with pytest.raises(obj_assets.AssetError) as exc:
        assets.put({'name':'Unauthorized guest copy', 'obj':OBJ}, None)
    assert exc.value.status == 401
    with pytest.raises(obj_assets.AssetError) as exc:
        assets.publish(source, None, attribution='Guest replacement credit')
    assert exc.value.status == 403
    assert {p.name: p.read_bytes() for p in assets.directory.iterdir()} == before


def test_catalogue_materials_match_javascript_and_refuse_unknown_names(library, tmp_path):
    """studio-catalogue: each OBJ material name is a Studio catalogue material; Python and the JS builder agree."""
    store, alice, _ = library
    obj = ('mtllib parts.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\n'
           'usemtl metal_aluminum\nf 1 2 3\nusemtl black_matte_paint\nf 1 3 4\n')
    mtl = 'newmtl metal_aluminum\nKd 0.7 0.7 0.7\nnewmtl black_matte_paint\nKd 0.02 0.02 0.02\n'
    digest = store.put({'name': 'Two parts', 'obj': obj, 'mtl': mtl}, alice)['digest']
    asset = store.get(digest, alice)
    index = {'metal_aluminum': 10, 'black_matte_paint': 38, 'glass': 0}
    design = {'source_asset': digest, 'material_mode': 'studio-catalogue', 'shell': 'glass'}
    ids = obj_assets.subject_ids(asset, design, index)
    assert ids.tolist() == [10, 38]
    packet = obj_assets.subject_packet(asset, ids)
    path = tmp_path / 'asset.json'; path.write_text(json.dumps(asset))
    script = """
import fs from 'node:fs';
import {registerObjAsset,importedObjectGeometry} from './examples/meowdoku/web/marble_imported_object.js';
import {geometrySha256} from './examples/meowdoku/web/marble_object.js';
const asset=registerObjAsset(JSON.parse(fs.readFileSync(process.argv[1],'utf8')));
const index={metal_aluminum:10,black_matte_paint:38,glass:0};
console.log(await geometrySha256(importedObjectGeometry({source_asset:asset.digest,material_mode:'studio-catalogue'},0,index)));
try{importedObjectGeometry({source_asset:asset.digest,material_mode:'studio-catalogue'},0,{glass:0});console.log('accepted');}
catch(error){console.log(error.message);}
"""
    result = subprocess.run(['node', '--input-type=module', '-e', script, str(path)], cwd=ROOT, check=True, capture_output=True, text=True, timeout=15)
    digest_line, refusal = result.stdout.strip().splitlines()
    assert digest_line == hashlib.sha256(packet.tobytes()).hexdigest()
    assert 'not a Studio catalogue material' in refusal
    with pytest.raises(obj_assets.AssetError, match='not Studio catalogue materials'):
        obj_assets.subject_ids(asset, design, {'glass': 0})
    with pytest.raises(obj_assets.AssetError):
        obj_assets.subject_ids(asset, {**design, 'material_mode': 'mtl'}, index)


def test_an_engine_toy_part_becomes_an_owned_obj_source(library, monkeypatch):
    """POST /api/obj_assets {name, studio_part}: the server writes the machine with engine_toy's machine_obj."""
    engine_toy = Path(os.environ.get('ENGINE_TOY_ROOT', ROOT.parent / 'engine_toy'))
    if not (engine_toy / 'machine_obj.py').exists():
        pytest.skip('engine_toy/machine_obj.py is not beside this checkout; set ENGINE_TOY_ROOT')
    monkeypatch.setenv('ENGINE_TOY_ROOT', str(engine_toy))
    store, alice, bob = library
    digest = store.put({'name': 'Lab scope', 'studio_part': 'crt-oscilloscope', 'yaw_deg': 180}, alice)['digest']
    geometry = store.get(digest, alice)['geometry']
    assert 'metal_aluminum' in geometry['material_names'] and len(geometry['material_ids']) > 1000
    assert store.source(digest, alice).startswith(b'mtllib crt-oscilloscope.mtl')
    with pytest.raises(obj_assets.AssetError):
        store.get(digest, bob)
    with pytest.raises(obj_assets.AssetError, match='No such Studio part'):
        store.put({'name': 'Nothing', 'studio_part': 'no-such-part'}, alice)
    with pytest.raises(obj_assets.AssetError, match='yaw_deg'):
        store.put({'name': 'Lab scope', 'studio_part': 'crt-oscilloscope', 'yaw_deg': float('nan')}, alice)
    with pytest.raises(obj_assets.AssetError):
        store.put({'name': 'Lab scope', 'studio_part': 'crt-oscilloscope', 'obj': 'v 0 0 0'}, alice)
    # a machine page's regions: only for exactly this machine's OBJ, in that OBJ's box
    sha = store.get(digest, alice, geometry=False)['source_sha256']
    mapped = obj_assets.studio_part_regions({'studio_part': 'crt-oscilloscope', 'yaw_deg': 180}, sha)
    roles = {r['role'] for r in mapped['regions']}
    assert roles == {'control', 'label', 'jack', 'screen'}
    lo, hi = mapped['obj_bounds_m']['min'], mapped['obj_bounds_m']['max']
    assert all(lo[a] - 1e-6 <= p[a] <= hi[a] + 1e-6 for r in mapped['regions'] for p in r['points_m'] for a in range(3))
    with pytest.raises(obj_assets.AssetError) as refused:
        obj_assets.studio_part_regions({'studio_part': 'crt-oscilloscope', 'yaw_deg': 0}, sha)
    assert refused.value.status == 409


def test_light_groups_follow_the_loaders_triangle_order():
    obj = "\n".join([
        "v 0 0 0", "v 1 0 0", "v 1 1 0", "v 0 1 0",
        "o plain", "f 1 2 3",
        "o seg_a", "g light:bar_green", "f 1 2 3 4",       # a quad: two triangles
        "o seg_b", "g light:bar_green", "f 1 3 4",
        "o lamp", "g light:lamp", "f 1 2 3",
        "o after", "f 1 2 4"])
    groups, names = obj_assets.Store._light_groups(obj)
    assert names == ["bar_green", "lamp"]
    assert groups == [-1, 0, 0, 0, 1, -1]
