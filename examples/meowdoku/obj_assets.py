"""Immutable owner-scoped OBJ sources, parsed by Spectral's existing importer."""
from __future__ import annotations
from functools import lru_cache
import hashlib
import importlib.util
import json
import math
import os
import shutil
from pathlib import Path
import re
import secrets
import tempfile
import threading
import time
import numpy as np

_DIGEST = re.compile(r'^[0-9a-f]{64}$')
UPLOAD_LOCK = threading.Lock()
# UPLOAD_LOCK is held while the body is read, so one client sending slowly
# must not keep every other import on 503. Each receive may wait at most
# UPLOAD_RECV_TIMEOUT seconds, and the whole body must arrive within
# UPLOAD_GRACE_SECONDS plus length / UPLOAD_MIN_RATE seconds.
UPLOAD_RECV_TIMEOUT = 15.0
UPLOAD_GRACE_SECONDS = 30.0
UPLOAD_MIN_RATE = 64 * 1024
UPLOAD_CHUNK_BYTES = 512 * 1024


def upload_capacity(directory):
    """Admit against current machine headroom, without a fixed OBJ size cap.

    The incumbent importer materializes Python faces, NumPy triangles and
    JSON. Reserve 16 source-body bytes of RAM per uploaded byte and retain
    two GiB for the shared server. The 74 MB dragon OBJ was measured at
    0.71 GiB peak through store, load, and geometry JSON; 16x exceeds that.
    A single upload holds UPLOAD_LOCK during parsing.
    """
    if os.name == 'nt':
        import ctypes
        class MemoryStatus(ctypes.Structure):
            _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong),
                        ('total_phys', ctypes.c_ulonglong), ('available_phys', ctypes.c_ulonglong),
                        ('total_page', ctypes.c_ulonglong), ('available_page', ctypes.c_ulonglong),
                        ('total_virtual', ctypes.c_ulonglong), ('available_virtual', ctypes.c_ulonglong),
                        ('available_extended', ctypes.c_ulonglong)]
        memory = MemoryStatus()
        memory.length = ctypes.sizeof(memory)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
            raise AssetError('Cannot measure available memory for OBJ import', 503)
        available = memory.available_phys
    else:
        try:
            line = next(line for line in Path('/proc/meminfo').read_text().splitlines()
                        if line.startswith('MemAvailable:'))
            available = int(line.split()[1]) * 1024
        except (OSError, StopIteration, ValueError) as exc:
            raise AssetError('Cannot measure available memory for OBJ import', 503) from exc
    temporary = shutil.disk_usage(tempfile.gettempdir()).free
    stored = shutil.disk_usage(Path(directory).parent).free
    memory_budget = max(0, (available - 2 * 1024**3) // 16)
    disk_budget = min(temporary, stored) // 4
    return min(memory_budget, disk_budget)

_BUNNY_OBJ = Path(__file__).with_name('web') / 'stanford-bunny.obj'
_BUNNY_DIGEST = '17da289976dbf54a2992a6bb170a9429c704ec8e565b91e5aaaf22f26b67b6c6'
_BUNNY_CREDIT = 'Stanford Bunny, Stanford Computer Graphics Laboratory (Stanford Scan). OBJ conversion and hole repair by Morgan McGuire, Computer Graphics Archive. https://graphics.stanford.edu/data/3Dscanrep/ https://casual-effects.com/data/ https://github.com/burito/models/tree/e55a5f84fe6d140a87b7df741077e3fa69e98f9a/bunny'


@lru_cache(maxsize=1)
def _bunny_source():
    data = _BUNNY_OBJ.read_bytes()
    if hashlib.sha256(data).hexdigest() != _BUNNY_DIGEST:
        raise AssetError('Bundled Stanford Bunny identity mismatch', 500)
    return data.decode('ascii')


class AssetError(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status

class Store:
    def __init__(self, directory, accounts, spectral_root):
        self.directory = Path(directory)
        self.accounts = accounts
        self.spectral_root = Path(spectral_root)
        self.lock = threading.Lock()
        self._loader = None
        self._upload_lock = threading.Lock()
        self._upload = None

    def _checked_upload(self, token, account_id):
        upload = self._upload
        if not upload or upload['token'] != token or upload['owner'] != account_id:
            raise AssetError('OBJ upload session unavailable', 404)
        return upload

    def begin_upload(self, account_id, name, obj_bytes, mtl_bytes):
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 80:
            raise AssetError('Name must be 1..80 characters')
        if any(type(n) is not int or n < 0 for n in (obj_bytes, mtl_bytes)) or not obj_bytes:
            raise AssetError('OBJ upload byte counts are invalid')
        if obj_bytes + mtl_bytes > upload_capacity(self.directory):
            raise AssetError('OBJ exceeds current server memory or disk headroom', 413)
        with self._upload_lock:
            old = self._upload
            if old and old['state'] in ('receiving', 'processing'):
                if old['state'] == 'processing' or time.monotonic() - old['updated'] < 900:
                    raise AssetError('Another OBJ import is running', 503)
                old['obj'].close(); old['mtl'].close()
            self._upload = {'token': secrets.token_hex(16), 'owner': account_id,
                            'name': name.strip(), 'obj': tempfile.TemporaryFile(),
                            'mtl': tempfile.TemporaryFile(), 'expected': {'obj': obj_bytes, 'mtl': mtl_bytes},
                            'received': {'obj': 0, 'mtl': 0}, 'state': 'receiving',
                            'updated': time.monotonic(), 'result': None, 'error': None}
            return {'token': self._upload['token'], 'chunkBytes': UPLOAD_CHUNK_BYTES}

    def append_upload(self, token, account_id, kind, offset, data):
        with self._upload_lock:
            upload = self._checked_upload(token, account_id)
            if upload['state'] != 'receiving' or kind not in ('obj', 'mtl'):
                raise AssetError('OBJ upload is not receiving this source')
            if type(offset) is not int or offset != upload['received'][kind]:
                raise AssetError('OBJ upload chunk offset mismatch')
            if not data or len(data) > UPLOAD_CHUNK_BYTES or offset + len(data) > upload['expected'][kind]:
                raise AssetError('OBJ upload chunk exceeds its declared source length', 413)
            upload[kind].write(data)
            upload['received'][kind] += len(data)
            upload['updated'] = time.monotonic()
            return {'received': upload['received'][kind]}

    def finish_upload(self, token, account_id):
        with self._upload_lock:
            upload = self._checked_upload(token, account_id)
            if upload['state'] != 'receiving' or upload['received'] != upload['expected']:
                raise AssetError('OBJ upload is incomplete')
            upload['state'] = 'processing'
            upload['updated'] = time.monotonic()
        def process():
            try:
                upload['obj'].seek(0); upload['mtl'].seek(0)
                value = {'name': upload['name'], 'obj': upload['obj'].read().decode('utf-8', errors='replace')}
                if upload['expected']['mtl']:
                    value['mtl'] = upload['mtl'].read().decode('utf-8', errors='replace')
                with UPLOAD_LOCK:
                    result = self.put(value, account_id)
                error = None
            except Exception as exc:
                result = None
                error = str(exc) or type(exc).__name__
            finally:
                upload['obj'].close(); upload['mtl'].close()
            with self._upload_lock:
                upload['result'], upload['error'] = result, error
                upload['state'] = 'failed' if error else 'complete'
                upload['updated'] = time.monotonic()
        threading.Thread(target=process, name='studio-obj-import', daemon=True).start()
        return {'status': 'processing'}

    def upload_status(self, token, account_id):
        with self._upload_lock:
            upload = self._checked_upload(token, account_id)
            return {'status': upload['state'], 'result': upload['result'], 'error': upload['error']}

    def abort_upload(self, token, account_id):
        with self._upload_lock:
            upload = self._checked_upload(token, account_id)
            if upload['state'] == 'receiving':
                upload['obj'].close(); upload['mtl'].close()
                upload['state'] = 'aborted'
            return {'status': upload['state']}

    @staticmethod
    def _light_groups(obj):
        """Each triangle's declared light group, in the loader's order (its
        fan triangulation, file order): a `g light:<name>` line names the
        group of the faces after it, until the next `o` or `g` line. A part
        that wants its separate emissive pieces counted as one light when a
        photograph's light budget is short declares one (engine_toy writes
        them for an LED bar meter's colour zones and a lamp button's cap and
        window). Returns (per-triangle group index or -1, group names)."""
        names, index, current, out = [], {}, -1, []
        for raw in obj.splitlines():
            line = raw.strip()
            if not line or line[0] not in 'fgoFGO':
                continue
            parts = line.split()
            key = parts[0].lower()
            if key == 'f' and len(parts) >= 4:
                out.extend([current] * (len(parts) - 3))
            elif key in ('o', 'g'):
                name = ' '.join(parts[1:])
                if key == 'g' and name.startswith('light:') and len(name) > 6:
                    current = index.setdefault(name[6:], len(names))
                    if current == len(names):
                        names.append(name[6:])
                else:
                    current = -1
        return out, names

    def _parse(self, obj, mtl, *, geometry=True):
        # Text inputs only: mtllib is never resolved against a server path.
        if self._loader is None:
            spec = importlib.util.spec_from_file_location('studio_obj_loader', self.spectral_root / 'camera_designer' / 'obj_loader.py')
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self._loader = module.load_obj
        try:
            vertices, ids, pbr, names, material_terms = self._loader(obj, mtl, with_mtl_terms=True)
        except (ValueError, IndexError, OverflowError) as exc:
            raise AssetError(str(exc)) from exc
        if not len(vertices) or not np.isfinite(vertices).all() or not np.isfinite(pbr).all():
            raise AssetError('OBJ has no finite triangles or materials')
        # Zero-area native triangles cannot shade or have a face normal. Keep
        # the original OBJ source unchanged, and omit only those exact faces
        # from the render geometry, preserving all remaining face order.
        keep = np.ones(len(vertices), dtype=np.bool_)
        for start in range(0, len(vertices), 65536):
            tri = vertices[start:start + 65536].astype(np.float64)
            cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            keep[start:start + len(tri)] = np.linalg.norm(cross, axis=1) != 0
        omitted = int(len(keep) - np.count_nonzero(keep))
        groups, group_names = self._light_groups(obj)
        if len(groups) != len(keep):
            groups, group_names = [-1] * len(keep), []
        groups = np.asarray(groups, dtype=np.int64)
        if omitted:
            vertices = vertices[keep]
            ids = ids[keep]
            groups = groups[keep]
        if not len(vertices):
            raise AssetError('OBJ has no nondegenerate triangles')
        if not geometry:
            return None
        return {'vertices': vertices.reshape(-1).tolist(), 'material_ids': ids.tolist(),
                'pbr': pbr.reshape(-1).tolist(), 'material_names': list(names),
                'material_terms': list(material_terms),
                'omitted_degenerate_triangles': omitted,
                **({'light_groups': groups.tolist(), 'light_group_names': group_names} if group_names else {})}

    def _record(self, digest):
        if not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
            raise AssetError('OBJ asset unavailable', 404)
        if digest == _BUNNY_DIGEST:
            return {'owner': 'studio-example', 'name': 'Stanford Bunny', 'obj': _bunny_source(),
                    'mtl': None, 'visibility': 'public', 'attribution': _BUNNY_CREDIT}
        try:
            value = json.loads((self.directory / (digest + '.json')).read_text(encoding='utf-8'))
        except FileNotFoundError:
            raise AssetError('OBJ asset unavailable', 404) from None
        source = {k: value[k] for k in ('owner', 'name', 'obj', 'mtl')}
        if self._digest(source) != digest:
            raise AssetError('Stored OBJ identity mismatch', 500)
        if self.accounts.owner_of('obj_asset', digest) != value['owner']:
            raise AssetError('OBJ asset unavailable', 404)
        return value

    @staticmethod
    def _digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')).hexdigest()

    def get(self, digest, account_id=None, *, geometry=True):
        value = self._record(digest)
        if value['visibility'] != 'public' and account_id != value['owner']:
            raise AssetError('OBJ asset unavailable', 404)
        out = {'digest': digest, 'name': value['name'], 'visibility': value['visibility'],
               'owned': account_id == value['owner'], 'readOnly': True,
               'source_sha256': digest if digest == _BUNNY_DIGEST else hashlib.sha256(value['obj'].encode('utf-8')).hexdigest(),
               'has_mtl': value['mtl'] is not None, 'attribution': value.get('attribution', ''),
               'mechanicsCertified': False}
        if geometry:
            out['geometry'] = self._parse(value['obj'], value['mtl'])
        return out

    def source(self, digest, account_id=None, *, mtl=False):
        self.get(digest, account_id, geometry=False)
        value = self._record(digest)['mtl' if mtl else 'obj']
        if value is None:
            raise AssetError('OBJ has no MTL source', 404)
        return value.encode('utf-8')

    def entries(self, account_id=None):
        out = [self.get(_BUNNY_DIGEST, account_id, geometry=False)]
        for path in self.directory.glob('*.json'):
            try:
                out.append(self.get(path.stem, account_id, geometry=False))
            except AssetError as exc:
                if exc.status != 404:
                    raise
        return sorted(out, key=lambda item: item['name'].casefold())

    def put(self, value, account_id):
        if account_id is None:
            raise AssetError('Log in to add an OBJ asset', 401)
        if isinstance(value, dict) and 'studio_part' in value:
            value = studio_part_source(value)
        if not isinstance(value, dict) or set(value) not in ({'name', 'obj'}, {'name', 'obj', 'mtl'}):
            raise AssetError('Expected name, obj and optional mtl text')
        if not isinstance(value['name'], str) or not 1 <= len(value['name'].strip()) <= 80:
            raise AssetError('Name must be 1..80 characters')
        if not isinstance(value['obj'], str) or not value['obj'] or ('mtl' in value and not isinstance(value['mtl'], str)):
            raise AssetError('OBJ and MTL must be text')
        self._parse(value['obj'], value.get('mtl'), geometry=False)
        source = {'owner': account_id, 'name': value['name'].strip(), 'obj': value['obj'], 'mtl': value.get('mtl')}
        digest = self._digest(source)
        with self.lock:
            self.directory.mkdir(parents=True, exist_ok=True)
            path = self.directory / (digest + '.json')
            duplicate = path.exists()
            if not duplicate:
                if len(self.accounts.assets_for_user(account_id, 'obj_asset')) >= 128:
                    raise AssetError('OBJ library is full', 413)
                # Existing account registry is the ownership authority. A failed
                # claim is never interpreted as authorization for a different user.
                self.accounts.claim(account_id, 'obj_asset', digest)
                if self.accounts.owner_of('obj_asset', digest) != account_id:
                    raise AssetError('Cannot claim OBJ asset', 403)
                self._write(path, {**source, 'visibility': 'private'})
            self.get(digest, account_id, geometry=False)
        return {'digest': digest, 'duplicate': duplicate}

    def _write(self, path, value):
        fd, name = tempfile.mkstemp(prefix='.obj-', dir=self.directory)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as handle:
                json.dump(value, handle, ensure_ascii=False, allow_nan=False)
            os.replace(name, path)
        finally:
            Path(name).unlink(missing_ok=True)

    def publish(self, digest, verified_owner_id, *, attribution):
        """Operator-only publication after explicitly verifying the real owner.

        No HTTP visibility mutation exists. Public assets remain immutable.
        """
        if digest == _BUNNY_DIGEST:
            raise AssetError('Bundled examples are read-only', 403)
        with self.lock:
            value = self._record(digest)
            if verified_owner_id != value['owner']:
                raise AssetError('Verified owner does not own this OBJ', 403)
            if not isinstance(attribution, str) or not attribution.strip():
                raise AssetError('Public asset attribution is required')
            value.update(visibility='public', attribution=attribution)
            self._write(self.directory / (digest + '.json'), value)
        return self.get(digest, verified_owner_id, geometry=False)


def subject_ids(asset, design, index):
    """Per-face Studio material ids, as web/marble_imported_object.js assigns them.

    studio-shell: the design's shell material on every face. studio-catalogue:
    each OBJ material name is a Studio catalogue material and each face takes
    its catalogue row."""
    mode = design.get("material_mode")
    faces = len(asset['geometry']['vertices']) // 9
    if mode == "studio-shell":
        return np.full(faces, index[design["shell"]], dtype='<u4')
    if mode == "studio-catalogue":
        names = asset['geometry']['material_names']
        missing = [name for name in names if name not in index]
        if missing:
            raise AssetError(f"OBJ materials are not Studio catalogue materials: {', '.join(missing)}")
        rows = np.asarray([index[name] for name in names], dtype='<u4')
        return rows[np.asarray(asset['geometry']['material_ids'], dtype=np.int64)]
    raise AssetError("Choose the Studio shell override or Studio catalogue materials")


def subject_packet(asset, shell):
    """Use the supplied float32 face order and geometric flat normals.

    ``shell`` is one material id for every face, or one id per face."""
    positions = np.asarray(asset['geometry']['vertices'], dtype='<f4').reshape(-1, 9)
    tri = positions.astype(np.float64).reshape(-1, 3, 3)
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lengths = np.asarray([math.hypot(*row) for row in cross])
    normals = np.repeat((cross / lengths[:, None])[:, None, :], 3, axis=1).astype('<f4').reshape(-1, 9)
    packed = np.empty(len(positions), dtype=[('positions', '<f4', (9,)), ('normals', '<f4', (9,)), ('id', '<u4')])
    packed['positions'], packed['normals'], packed['id'] = positions, normals, shell
    return packed


def _engine_toy():
    """engine_toy beside this repository (web_export's rule), or ENGINE_TOY_ROOT."""
    import sys
    root = (Path(os.environ["ENGINE_TOY_ROOT"]).resolve() if os.environ.get("ENGINE_TOY_ROOT")
            else Path(__file__).resolve().parents[3] / "engine_toy")
    if str(root) not in sys.path:
        sys.path.append(str(root))
    return root


def studio_part_source(value):
    """{name, studio_part, yaw_deg?} -> {name, obj, mtl}: an engine_toy machine as an OBJ source.

    The part is one of studio_parts.studio_part_catalog()'s parts or instruments (the same catalogue
    web_export gives Studio); engine_toy/machine_obj.py writes it, one group per body, each named
    by its Studio catalogue material. The result is stored like any uploaded OBJ."""
    if set(value) - {'name', 'studio_part', 'yaw_deg'} or not isinstance(value.get('studio_part'), str):
        raise AssetError('Expected name, studio_part and optional yaw_deg')
    yaw = value.get('yaw_deg', 0.0)
    if isinstance(yaw, bool) or not isinstance(yaw, (int, float)) or not math.isfinite(yaw) or abs(yaw) > 360:
        raise AssetError('yaw_deg must be a finite angle within one turn')
    _engine_toy()
    import machine_obj
    from studio_parts import studio_part_catalog
    catalog = studio_part_catalog()
    entries = {entry['key']: entry for entry in [*catalog['parts'], *catalog.get('instruments', [])]}
    if value['studio_part'] not in entries:
        raise AssetError('No such Studio part', 404)
    obj, mtl = machine_obj.part_obj(entries[value['studio_part']], float(yaw))
    return {'name': value.get('name'), 'obj': obj, 'mtl': mtl}


def studio_part_regions(value, source_sha256):
    """{studio_part, yaw_deg?} -> {regions, obj_bounds_m}: the machine page regions of that
    engine_toy machine (engine_toy/machine_obj.py part_regions), in the coordinates of the OBJ
    it writes, and that OBJ's box.

    The scene asset must be that exact OBJ: its source digest is compared with the
    OBJ machine_obj writes for the same part and turn, so regions never describe a
    different machine than the one photographed."""
    if (not isinstance(value, dict) or set(value) - {'studio_part', 'yaw_deg'}
            or not isinstance(value.get('studio_part'), str)):
        raise AssetError('Expected studio_part and optional yaw_deg')
    yaw = value.get('yaw_deg', 0.0)
    if isinstance(yaw, bool) or not isinstance(yaw, (int, float)) or not math.isfinite(yaw) or abs(yaw) > 360:
        raise AssetError('yaw_deg must be a finite angle within one turn')
    _engine_toy()
    import machine_obj
    from studio_parts import studio_part_catalog
    catalog = studio_part_catalog()
    entries = {entry['key']: entry for entry in [*catalog['parts'], *catalog.get('instruments', [])]}
    if value['studio_part'] not in entries:
        raise AssetError('No such Studio part', 404)
    entry = entries[value['studio_part']]
    obj, _mtl = machine_obj.part_obj(entry, float(yaw))
    if hashlib.sha256(obj.encode('utf-8')).hexdigest() != source_sha256:
        raise AssetError('The scene asset is not this Studio part at this turn', 409)
    # The OBJ's own box: the importer recentres and rescales the mesh uniformly, so
    # this box and the asset geometry's box fix where each region lands.
    points = [[float(x) for x in line.split()[1:4]] for line in obj.splitlines() if line.startswith('v ')]
    bounds = {'min': [min(p[a] for p in points) for a in range(3)],
              'max': [max(p[a] for p in points) for a in range(3)]}
    return {'regions': machine_obj.part_regions(entry, float(yaw)), 'obj_bounds_m': bounds}
