"""Exact displayed Studio scene -> compiled product for the existing Nodus queue.

The build owns no session or renderer. The queue admits, authorizes and commits
the result; the browser still has to execute and stage the product before use.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import gzip
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import zlib


SCHEMA = "turing.studio-scene-physics-request.v1"
PRODUCT_SCHEMA = "turing.studio-scene-physics-product.v1"
COMPRESSED_PRODUCT_SCHEMA = "turing.studio-scene-physics-product.gzip.v1"
MAX_EXPANDED_RESULT_BYTES = 512 * 1024 * 1024
MAX_RESULT_BYTES = 48 * 1024 * 1024
MAX_CAPTURE_BYTES = 256 * 1024 * 1024
MAX_COMPRESSED_BYTES = 24 * 1024 * 1024
SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def decode_capture(request):
    """Recover the exact browser capture after the bounded Nodus request hop."""
    if "capture" in request:
        if not isinstance(request["capture"], dict):
            raise ValueError("Studio capture must be an object")
        return request["capture"]
    encoded, claimed = request.get("capture_gzip_b64"), request.get("capture_sha256")
    if (not isinstance(encoded, str) or len(encoded) > (MAX_COMPRESSED_BYTES + 2) * 4 // 3 + 4
            or not isinstance(claimed, str) or not SHA256.fullmatch(claimed)):
        raise ValueError("bounded compressed Studio capture and SHA-256 are required")
    try:
        compressed = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as error:
        raise ValueError("Studio capture is not valid base64") from error
    if len(compressed) > MAX_COMPRESSED_BYTES:
        raise ValueError("compressed Studio capture exceeds its transport budget")
    inflater = zlib.decompressobj(wbits=16 + zlib.MAX_WBITS)
    try:
        raw = inflater.decompress(compressed, MAX_CAPTURE_BYTES + 1)
        if len(raw) <= MAX_CAPTURE_BYTES:
            raw += inflater.flush(MAX_CAPTURE_BYTES + 1 - len(raw))
    except zlib.error as error:
        raise ValueError("Studio capture gzip is invalid") from error
    if (len(raw) > MAX_CAPTURE_BYTES or not inflater.eof or inflater.unconsumed_tail
            or inflater.unused_data):
        raise ValueError("Studio capture gzip is incomplete or exceeds its expanded budget")
    if hashlib.sha256(raw).hexdigest() != claimed:
        raise ValueError("Studio capture SHA-256 differs from the browser bytes")
    try:
        capture = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("Studio capture is not valid UTF-8 JSON") from error
    if not isinstance(capture, dict):
        raise ValueError("Studio capture must be an object")
    return capture


def build_scene_request(request):
    if (not isinstance(request, dict) or request.get("schema") != SCHEMA or
            set(request) not in ({"schema", "capture"},
                                 {"schema", "capture_gzip_b64", "capture_sha256"})):
        raise ValueError("an exact displayed Studio capture is required")
    from meowdoku.studio_scene_prepare import build_visible_scene

    capture = decode_capture(request)
    with TemporaryDirectory(prefix="studio-scene-physics-") as scratch:
        built = build_visible_scene(capture, scratch)
        receipt = built["receipt"]
        files = {name: (Path(built["directory"]) / name).read_bytes().decode("utf-8")
                 for name in receipt["files"]}
    product = {"schema": PRODUCT_SCHEMA, "receipt": receipt, "files": files}
    validate_compiled_bundle(product)
    return pack_compiled_bundle(product)


def pack_compiled_bundle(product):
    """Lossless transport of the exact capture/compiler receipts through Nodus.

    A default detail-48 Studio die capture is already 60 MB. Its geometry is
    data, not a reason to reject physics after successfully compiling it.
    The queue keeps its existing byte budget; compression changes no artifact.
    """
    validate_compiled_bundle(product)
    raw=json.dumps(product,allow_nan=False,separators=(",", ":")).encode("utf-8")
    if len(raw)<=MAX_RESULT_BYTES:return product
    if len(raw)>MAX_EXPANDED_RESULT_BYTES:raise ValueError("compiled Studio product exceeds expanded transport budget")
    envelope={"schema":COMPRESSED_PRODUCT_SCHEMA,"bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest(),
              "gzip_base64":base64.b64encode(gzip.compress(raw,compresslevel=1,mtime=0)).decode("ascii")}
    if len(json.dumps(envelope).encode())>MAX_RESULT_BYTES:
        raise ValueError("compressed Studio product exceeds the Nodus result budget")
    return envelope


def unpack_compiled_bundle(product):
    if isinstance(product,dict) and product.get("schema")==COMPRESSED_PRODUCT_SCHEMA:
        if (set(product)!={"schema","bytes","sha256","gzip_base64"} or
                type(product["bytes"]) is not int or not 0<product["bytes"]<=MAX_EXPANDED_RESULT_BYTES or
                not isinstance(product["sha256"],str) or not SHA256.fullmatch(product["sha256"]) or
                not isinstance(product["gzip_base64"],str) or len(product["gzip_base64"])>MAX_RESULT_BYTES):
            raise ValueError("invalid compressed Studio product envelope")
        try:compressed=base64.b64decode(product["gzip_base64"],validate=True)
        except (ValueError,binascii.Error) as error:raise ValueError("invalid Studio product base64") from error
        inflater=zlib.decompressobj(wbits=16+zlib.MAX_WBITS)
        try:raw=inflater.decompress(compressed,product["bytes"]+1)
        except zlib.error as error:raise ValueError("invalid Studio product gzip") from error
        if (len(raw)!=product["bytes"] or not inflater.eof or inflater.unused_data or inflater.unconsumed_tail or
                hashlib.sha256(raw).hexdigest()!=product["sha256"]):
            raise ValueError("compressed Studio product differs from its receipt")
        try:product=json.loads(raw)
        except (UnicodeDecodeError,json.JSONDecodeError) as error:raise ValueError("invalid Studio product JSON") from error
    validate_compiled_bundle(product)
    return product


def validate_compiled_bundle(product):
    """Check every persisted compiler byte before account-owned publication."""
    if (not isinstance(product, dict) or set(product) != {"schema", "receipt", "files"}
            or product["schema"] != PRODUCT_SCHEMA):
        raise ValueError("invalid compiled Studio product")
    receipt, files = product["receipt"], product["files"]
    if (not isinstance(receipt, dict) or receipt.get("schema") != "turing.studio-compiled-candidate.v1"
            or receipt.get("stage") != "compiled-not-executed" or not isinstance(files, dict)
            or set(files) != set(receipt.get("files", {}))):
        raise ValueError("compiled Studio receipt is incomplete")
    for name, record in receipt["files"].items():
        if (not isinstance(name, str) or not name or name.startswith(".") or ".." in name
                or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-" for ch in name)
                or not isinstance(record, dict) or not isinstance(files[name], str)):
            raise ValueError("invalid compiled Studio artifact")
        raw = files[name].encode("utf-8")
        if len(raw) != record.get("bytes") or hashlib.sha256(raw).hexdigest() != record.get("sha256"):
            raise ValueError("compiled Studio artifact differs from its receipt")
    if receipt.get("manifest") not in files or receipt.get("capture") not in files:
        raise ValueError("compiled Studio manifest or capture is absent")
    if sum(record["bytes"] for record in receipt["files"].values()) > MAX_EXPANDED_RESULT_BYTES:
        raise ValueError("compiled Studio artifacts exceed the expanded result budget")
    return True
