"""Exercise real TLS, vhost redirects and pinned regional addresses with a sealed test bundle."""
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import ssl
import threading

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
import pytest

ENTRY = Path(__file__).resolve().parents[1] / "examples/meowdoku/deploy/Prove-Page-Products.py"
module_spec = importlib.util.spec_from_file_location("prove_page_products", ENTRY)
prove = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(prove)


@pytest.fixture
def product(tmp_path):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "fixture")])
    now = datetime.now(timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - timedelta(days=1))
            .not_valid_after(now + timedelta(days=1))
            .add_extension(x509.SubjectAlternativeName([x509.DNSName("site.test"), x509.DNSName("product.test")]), False)
            .sign(key, hashes.SHA256()))
    ca, pem = tmp_path / "ca.pem", tmp_path / "key.pem"
    ca.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    pem.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                      serialization.NoEncryption()))
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(ca, pem)
    files = {"index.html": b"<canvas></canvas>", "shader.wgsl": b"fixture product bytes"}
    route = "/site/programs/example/versions/v1/"
    bundle = tmp_path / route.strip("/")
    bundle.mkdir(parents=True)
    for path, body in files.items():
        (bundle / path).write_bytes(body)
    (bundle / "bundle.json").write_text(json.dumps({
        "schema": "turing-program-bundle-v1", "page": {"path": "index.html", "url": route + "index.html"},
        "artifacts": [{"path": path, "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()}
                      for path, body in files.items()]}))
    args = ["--page-id", "a" * 32, "--bundle-dir", str(bundle), "--ca", str(ca)]

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            hostname = self.headers["Host"].split(":")[0]
            if hostname == "site.test":
                self.send_response(307)
                self.send_header("Location", self.server.destination + self.path)
                self.end_headers()
                return
            path = self.path.rsplit("/", 1)[1] or "index.html"
            body = self.server.assets[path]
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    servers = []
    with ExitStack() as stack:
        for region, addr in (("home", "127.0.0.1"), ("oracle", "127.0.0.2")):
            server = ThreadingHTTPServer((addr, 0), Handler)
            stack.callback(server.server_close)
            server.socket = ctx.wrap_socket(server.socket, server_side=True)
            server.assets = dict(files)
            port = server.server_port
            server.destination = f"https://product.test:{port}"
            args += ["--" + region, f"https://site.test:{port}", "--" + region + "-address", addr,
                     "--" + region + "-product", server.destination]
            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01})
            thread.start()
            stack.callback(thread.join)
            stack.callback(server.shutdown)
            servers.append(server)
        yield args, servers


def test_each_public_product_route_matches_local_bytes(product, capsys):
    args, _ = product
    prove.main(args)
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["origins"]["home"]["assets"] == receipt["origins"]["oracle"]["assets"]
    assert len(receipt["origins"]["home"]["assets"]) == 5


def test_rejects_same_size_corruption_on_oracle(product):
    args, servers = product
    servers[1].assets["shader.wgsl"] = b"x" * len(servers[1].assets["shader.wgsl"])
    with pytest.raises(ValueError, match="SHA-256"):
        prove.main(args)


def test_rejects_redirect_to_home_even_if_bytes_match(product):
    args, servers = product
    servers[1].destination = servers[0].destination
    with pytest.raises(ValueError, match="expected 307"):
        prove.main(args)
