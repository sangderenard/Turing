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
import tempfile
import threading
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


def upload_capacity(directory):
    """Admit against current machine headroom, without a fixed OBJ size cap.

    The incumbent importer materializes Python faces, NumPy triangles and
    JSON. Reserve 64 source-body bytes of RAM per uploaded byte and retain
    two GiB for the shared server. A single upload holds UPLOAD_LOCK so two
    concurrent imports cannot each spend the same headroom.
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
    memory_budget = max(0, (available - 2 * 1024**3) // 64)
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

    def _parse(self, obj, mtl, *, geometry=True):
        # Text inputs only: mtllib is never resolved against a server path.
        if self._loader is None:
            spec = importlib.util.spec_from_file_location('studio_obj_loader', self.spectral_root / 'camera_designer' / 'obj_loader.py')
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self._loader = module.load_obj
        try:
            vertices, ids, pbr, names = self._loader(obj, mtl)
        except (ValueError, IndexError, OverflowError) as exc:
            raise AssetError(str(exc)) from exc
        if not len(vertices) or not np.isfinite(vertices).all() or not np.isfinite(pbr).all():
            raise AssetError('OBJ has no finite triangles or materials')
        # Check in chunks so validation does not duplicate the entire mesh as
        # float64 scratch arrays just when the source exceeds the former cap.
        for start in range(0, len(vertices), 65536):
            tri = vertices[start:start + 65536].astype(np.float64)
            cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            if np.any(np.linalg.norm(cross, axis=1) == 0):
                raise AssetError('OBJ contains a degenerate triangle')
        if not geometry:
            return None
        return {'vertices': vertices.reshape(-1).tolist(), 'material_ids': ids.tolist(),
                'pbr': pbr.reshape(-1).tolist(), 'material_names': list(names)}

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


def subject_packet(asset, shell):
    """Use the supplied float32 face order and geometric flat normals."""
    positions = np.asarray(asset['geometry']['vertices'], dtype='<f4').reshape(-1, 9)
    tri = positions.astype(np.float64).reshape(-1, 3, 3)
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lengths = np.asarray([math.hypot(*row) for row in cross])
    normals = np.repeat((cross / lengths[:, None])[:, None, :], 3, axis=1).astype('<f4').reshape(-1, 9)
    packed = np.empty(len(positions), dtype=[('positions', '<f4', (9,)), ('normals', '<f4', (9,)), ('id', '<u4')])
    packed['positions'], packed['normals'], packed['id'] = positions, normals, shell
    return packed
