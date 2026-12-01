"""Compare both hosts' publicly served product bytes with the sealed local Turing bundle.

Run with the service Python. For each host supply its HTTPS site origin and a distinct
IP address of its own front. If its site uses a product origin, supply that origin too.
The registration and runtime Git heads are separate receipts. A redirect is checked
exactly. TLS to the product vhost stays pinned to the same front. Use --ca for a
private front's CA. Only anonymous GETs are made.
"""
import argparse
import hashlib
import http.client
import ipaddress
import json
from pathlib import Path
import socket
import ssl
import sys
from urllib.parse import quote, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from meowdoku import authored_pages


def origin(value):
    parsed = urlsplit(value)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
            or parsed.password is not None or parsed.path not in ("", "/") or parsed.query or parsed.fragment):
        raise argparse.ArgumentTypeError("expected an HTTPS origin")
    try:
        port = parsed.port
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error
    if port == 0:
        raise argparse.ArgumentTypeError("invalid port")
    hostname = parsed.hostname
    if ":" in hostname:
        hostname = "[" + hostname + "]"
    return "https://" + hostname + (f":{port}" if port is not None else "")


def fetch(host, address, path, size, context):
    target = urlsplit(host)
    port = target.port or 443
    conn = http.client.HTTPSConnection(target.hostname, port, timeout=15, context=context)
    # Pin the physical front while preserving the public Host, SNI and certificate validation.
    with socket.create_connection((str(address), port), timeout=15) as raw:
        try:
            conn.sock = context.wrap_socket(raw, server_hostname=target.hostname)
            conn.request("GET", path, headers={"Accept-Encoding": "identity", "Cache-Control": "no-cache"})
            with conn.getresponse() as reply:
                if reply.status != 200:
                    return reply.status, reply.getheader("Location"), None
                digest = hashlib.sha256()
                received = 0
                while received <= size:
                    chunk = reply.read(min(65536, size + 1 - received))
                    if not chunk:
                        break
                    received += len(chunk)
                    digest.update(chunk)
                if received != size:
                    raise ValueError(f"{host}{path}: received {received} bytes, expected {size}")
                return reply.status, None, digest.hexdigest()
        finally:
            conn.close()


def verify_host(site, product, address, routes, context):
    receipt = []
    for path, (size, expected) in routes.items():
        status, location, digest = fetch(site, address, path, size, context)
        if product:
            if status != 307 or location != product + path:
                raise ValueError(f"{site}{path}: expected 307 to {product}{path}, received {status} {location}")
            status, _, digest = fetch(product, address, path, size, context)
        if status != 200 or digest != expected:
            raise ValueError(f"{product or site}{path}: received HTTP {status}, SHA-256 {digest}; expected {expected}")
        receipt.append({"path": path, "bytes": size, "sha256": digest})
    return {"site": site, "product": product or site, "front_ip": str(address), "assets": receipt}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--page-id", required=True, help="released authored_pages ID")
    for host in ("home", "oracle"):
        parser.add_argument("--" + host, type=origin, required=True)
        parser.add_argument("--" + host + "-address", type=ipaddress.ip_address, required=True)
        parser.add_argument("--" + host + "-product", type=origin)
    parser.add_argument("--ca", type=Path)
    args = parser.parse_args(argv)
    if not authored_pages.PAGE_ID.fullmatch(args.page_id):
        parser.error("expected a 32-character lowercase hex page id")
    if args.home_address == args.oracle_address:
        parser.error("home and Oracle must name distinct front addresses")
    _, route, inventory, _ = authored_pages._bundle_inventory(args.bundle_dir)
    # Verify the iframe entry and the paths used by the versioned program itself.
    routes = {"/p/" + args.page_id + "/": inventory["index.html"]}
    for path, item in sorted(inventory.items()):
        routes[quote(route + path)] = item
        routes["/p/" + args.page_id + "/" + quote(path)] = item
    context = ssl.create_default_context()
    if args.ca:
        context.load_verify_locations(cafile=str(args.ca))
    results = {}
    for name in ("home", "oracle"):
        site, product = getattr(args, name), getattr(args, name + "_product")
        if product and urlsplit(product).hostname == urlsplit(site).hostname:
            parser.error(f"{name} product hostname must differ from its site hostname")
        results[name] = verify_host(site, product, getattr(args, name + "_address"), routes, context)
    print(json.dumps({"page_id": args.page_id, "bundle_route": route, "origins": results}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, http.client.HTTPException, authored_pages.PageError) as error:
        sys.exit(f"Product parity failed: {error}")
