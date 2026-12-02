import time

import numpy as np
import pytest

from meowdoku.obj_assets import AssetError, Store


class Accounts:
    def __init__(self):
        self.owners = {}

    def assets_for_user(self, user, kind):
        return [key for key, owner in self.owners.items() if owner == user]

    def claim(self, user, kind, digest):
        self.owners[digest] = user

    def owner_of(self, kind, digest):
        return self.owners.get(digest)


def test_chunked_obj_uses_the_existing_store_and_private_asset(tmp_path):
    accounts = Accounts()
    store = Store(tmp_path / 'assets', accounts, tmp_path)
    store._loader = lambda obj, mtl: (
        np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                  [[0, 0, 0], [0, 0, 0], [0, 0, 0]]], dtype=np.float32),
        np.array([0, 0], dtype=np.int32), np.zeros((1, 16), dtype=np.float32), ['plain'])
    obj = b'v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n'
    mtl = b'newmtl plain\n'
    token = store.begin_upload(7, 'triangle.obj', len(obj), len(mtl))['token']
    with pytest.raises(AssetError, match='unavailable'):
        store.upload_status(token, 8)
    assert store.append_upload(token, 7, 'obj', 0, obj[:10])['received'] == 10
    with pytest.raises(AssetError, match='offset mismatch'):
        store.append_upload(token, 7, 'obj', 0, obj[10:])
    store.append_upload(token, 7, 'obj', 10, obj[10:])
    store.append_upload(token, 7, 'mtl', 0, mtl)
    assert store.finish_upload(token, 7)['status'] == 'processing'
    for _ in range(200):
        status = store.upload_status(token, 7)
        if status['status'] != 'processing':
            break
        time.sleep(.01)
    assert status['status'] == 'complete', status
    digest = status['result']['digest']
    assert store.get(digest, 7, geometry=False)['name'] == 'triangle.obj'
    geometry = store.get(digest, 7)['geometry']
    assert geometry['omitted_degenerate_triangles'] == 1
    assert len(geometry['material_ids']) == 1
    assert store.source(digest, 7) == obj
    assert store.source(digest, 7, mtl=True) == mtl
