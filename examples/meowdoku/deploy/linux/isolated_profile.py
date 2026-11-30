"""Print an isolated Oracle acceptance profile for apache_supervisor.py.

Use a service-owned mode-0700 staging root containing web/ (the complete
staged release), blank.canvas (an empty Nodus V4 canvas) and optionally
mail/config.json. Each profile role starts stopped. The generator starts
no children, chooses no public origin and never reads a live account store.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    for name in ("turing", "speaktome", "engine-toy", "python", "nodus", "native"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--spectral", type=Path, help="staged Spectral tree containing the service Python native module")
    parser.add_argument("--mail-turing", type=Path, help="Python source tree containing the mail service")
    parser.add_argument("--first-port", default=38660, type=int,
                        help="four consecutive private loopback ports for the two sites, console and mirror")
    parser.add_argument("--messenger-host", type=Path,
                        help="offscreen native Nodus host for the staged home messenger canvas in a private network namespace")
    routing = parser.add_mutually_exclusive_group()
    routing.add_argument("--router", type=Path, help="private local udp_router executable for the two router roles")
    routing.add_argument("--routed", action="store_true", help="attach consumers to an existing private loopback control port")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if root.stat().st_uid != os.geteuid() or root.stat().st_mode & 0o077:
        parser.error("staging root must be private to the service user")
    last_offset = 9 if args.router or args.routed else 3
    if not 1024 <= args.first_port <= 65535 - last_offset:
        parser.error("port range must fit unprivileged TCP and UDP ports")
    web = root / "web"
    canvas = root / ("canvas-products/messenger.canvas" if args.messenger_host else "blank.canvas")
    for path in (web / "boards.json", web / "law.wasm", web / "law.abi.json", canvas):
        if not path.resolve().is_relative_to(root) or not path.is_file():
            parser.error(f"missing private staging input: {path}")
    if args.messenger_host:
        if hashlib.sha256(canvas.read_bytes()).hexdigest() != "a91fa0da1b6289b3e4cbdc4b1afe983c25d7dd90a9c38cc5895bcbca6ade7b8f":
            parser.error("messenger acceptance requires the verified home four-contract canvas (see runbook)")
        reserved = {47611, 47613, 47615, 47617}
        if reserved.intersection(range(args.first_port, args.first_port + last_offset + 1)):
            parser.error("profile ports overlap a saved messenger contract")
    elif canvas.read_text().split() != "CANVAS V4 1 1 56 OFFSET 0 0".split():
        parser.error("console acceptance requires an empty canvas")
    py = str(args.python.absolute())  # preserve the selected venv launcher
    turing = str(args.turing.resolve())
    nodus = args.nodus.resolve()
    native = args.native.resolve()
    env = {"PYTHONPATH": str(args.engine_toy.resolve()), "PYTHONDONTWRITEBYTECODE": "1",
           "SPEAKTOME_REPO": str(args.speaktome.resolve()), "HOME": str(root),
           "TURING_ACCELERATOR_CACHE_DIR": str(root / "cache"),
           "NODUS_TENSOR_CORE": str(native / "libnodus_tensor_core.so")}
    control = root / "control"
    instances = []
    for index, route in enumerate(("a", "dev")):
        state = root / route
        instances.append(dict(name="acceptance-" + route, kind="meowdoku", route=route,
                              python=py, code_root=turing, bind="127.0.0.1", port=args.first_port + index,
                              state_dir=str(state), accounts_db=str(state / "sql/accounts.db"),
                              args=["--condition-dir", str(state / "condition"), "--no-wasm", "--web-dir", str(web)]))
    if args.spectral:
        spectral = args.spectral.resolve(strict=True)
        if not (spectral / "camera_designer/studio_photo_geometry.py").is_file():
            parser.error("Spectral staging tree must contain the Studio geometry validator")
        for instance in instances:
            instance["env"] = {"SPECTRAL_ANALYZER_ROOT": str(spectral)}
    worker = root / "worker"
    instances.append(dict(name="acceptance-worker", kind="command", code_root=turing, state_dir=str(worker),
                          args=[py, "examples/meowdoku/deploy/task_worker.py", "--state-dir", str(worker),
                                "--web-dir", str(web), "--cron-jobs-dir", str(worker / "cron")]))
    if args.mail_turing:
        mail = root / "mail"
        config = mail / "config.json"
        safe = {"domain": "isolated.invalid", "listen_host": "127.0.0.1",
                "provider_host": None, "credential_file": None}
        if not config.resolve().is_relative_to(root) or json.loads(config.read_text()) != safe:
            parser.error("mail/config.json must be the isolated mail configuration in the runbook")
        instances.append(dict(name="acceptance-mail", kind="command", code_root=str(args.mail_turing.resolve()),
                              state_dir=str(mail), args=[py, "examples/meowdoku/deploy/mail_service.py",
                              "--config", str(config), "--mail-db", str(mail / "mail.db"),
                              "--accounts-db", str(mail / "accounts.db"), "--mail-jobs-dir", str(mail / "queue"),
                              "--no-receiver"], env={"PYTHONPATH": env["PYTHONPATH"] + os.pathsep + turing}))
    console = args.first_port + 2
    token = control / "run/console/acceptance-console.console.secret"
    lib = str(native / "libnodus_headless.so")
    console_spec = dict(tool=str(nodus / "tools/run_canvas.py"), canvas=str(canvas), rate=10,
                        console_port=console)
    if args.messenger_host:
        executable = args.messenger_host.resolve(strict=True)
        if not executable.is_file() or not os.access(executable, os.X_OK):
            parser.error("messenger host must select an executable file")
        console_spec.update(tool=str(executable), native=True, acquire=[
            "gui.proof:4:54000", "studio.product:4:7200", "cron:4:36000", "userlist:4:3600"])
    instances.append(dict(name="acceptance-console", kind="nodus", python=py,
                          nodus=console_spec, env={"NODUS_HEADLESS_TEST_DLL": lib,
                                     "NODUS_HEADLESS_LIB": lib}))
    instances.append(dict(name="acceptance-mirror", kind="command",
                          args=[py, str(nodus / "demo_canvas_tables.py"), "--mode", "server", "--host", "127.0.0.1",
                                "--port", str(console + 1), "--attach-console", f"127.0.0.1:{console}",
                                "--console-token-file", str(token)], env={"CANVAS_TABLES_LIB": str(native / "libcanvas_tables.so")}))
    if args.router or args.routed:
        router_port = args.first_port + 4
        control_address = f"127.0.0.1:{router_port}"
        if args.router:
            executable = args.router.resolve(strict=True)
            if not executable.is_file() or not os.access(executable, os.X_OK):
                parser.error("router must select an executable file")
            for name, port in (("router", router_port), ("router-radio", router_port + 1)):
                instances.append(dict(name="acceptance-" + name, kind="command",
                                      args=[str(executable), "127.0.0.1", str(port)]))
        relay = root / "relay"
        config = relay / "config.json"
        expected = {"host": "127.0.0.1", "router": control_address,
                    "first_port": args.first_port + 7, "last_port": args.first_port + 9}
        if not config.resolve().is_relative_to(root) or json.loads(config.read_text()) != expected:
            parser.error(f"expected private relay/config.json to contain {json.dumps(expected)}")
        broker = root / "broker"
        key = broker / "secrets/nodus_link.key"
        if not key.resolve().is_relative_to(root) or not key.is_file() or key.stat().st_size != 32:
            parser.error("create a private broker key with meowdoku.link_tickets.create_key")
        instances.append(dict(name="acceptance-relay", kind="command", code_root=turing, state_dir=str(relay),
                              args=[py, "examples/meowdoku/relay.py", "--db", str(relay / "accounts.db"),
                                    "--config", str(config)]))
        instances.append(dict(name="acceptance-broker", kind="command", code_root=turing, state_dir=str(broker),
                              args=[py, "examples/meowdoku/link_broker.py", "--state-dir", str(broker),
                                    "--router", control_address, "--port", str(args.first_port + 6)]))
    for instance in instances:
        instance["env"] = {**env, **instance.get("env", {})}
        instance["autostart"] = False
    print(json.dumps(dict(supervisor_python=py, state_dir=str(control), hosted_tasks=[], instances=instances), indent=2))


if __name__ == "__main__":
    main()
