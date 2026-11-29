"""Print an isolated Oracle acceptance profile for apache_supervisor.py.

Use a service-owned mode-0700 staging root containing web/ (the complete
staged release), blank.canvas (an empty Nodus V4 canvas) and optionally
mail/config.json. Each profile role starts stopped. The generator starts
no children, chooses no public origin and never reads a live account store.
"""
import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    for name in ("turing", "speaktome", "engine-toy", "python", "nodus", "native"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--mail-turing", type=Path, help="Python source tree containing the mail service")
    parser.add_argument("--first-port", default=38660, type=int,
                        help="four consecutive private loopback ports for the two sites, console and mirror")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if root.stat().st_uid != os.geteuid() or root.stat().st_mode & 0o077:
        parser.error("staging root must be private to the service user")
    if not 1024 <= args.first_port <= 65532:
        parser.error("first port must allow four unprivileged TCP ports")
    web = root / "web"
    canvas = root / "blank.canvas"
    for path in (web / "boards.json", web / "law.wasm", web / "law.abi.json", canvas):
        if not path.resolve().is_relative_to(root) or not path.is_file():
            parser.error(f"missing private staging input: {path}")
    if canvas.read_text().split() != "CANVAS V4 1 1 56 OFFSET 0 0".split():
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
    instances.append(dict(name="acceptance-console", kind="nodus", python=py,
                          nodus=dict(tool=str(nodus / "tools/run_canvas.py"), canvas=str(canvas),
                                     rate=10, console_port=console), env={"NODUS_HEADLESS_TEST_DLL": lib,
                                     "NODUS_HEADLESS_LIB": lib}))
    instances.append(dict(name="acceptance-mirror", kind="command",
                          args=[py, str(nodus / "demo_canvas_tables.py"), "--mode", "server", "--host", "127.0.0.1",
                                "--port", str(console + 1), "--attach-console", f"127.0.0.1:{console}",
                                "--console-token-file", str(token)], env={"CANVAS_TABLES_LIB": str(native / "libcanvas_tables.so")}))
    for instance in instances:
        instance["env"] = {**env, **instance.get("env", {})}
        instance["autostart"] = False
    print(json.dumps(dict(supervisor_python=py, state_dir=str(control), hosted_tasks=[], instances=instances), indent=2))


if __name__ == "__main__":
    main()
