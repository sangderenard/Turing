"""Resolve the Oracle apex service's published folder before exporting or switching its front."""
import argparse
import shlex
import subprocess
from pathlib import Path
import sys
from urllib.parse import urlsplit

DEPLOY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEPLOY))
from apache_supervisor import Instance, StatePaths, Supervisor, load_instances


def definitions(conf):
    values = {}
    for line in conf.read_text().splitlines():
        if line.lstrip().startswith("Define "):
            _, name, value = shlex.split(line, comments=True)
            values[name] = value
    return values


def publication_folder(stack, front, checkout, state):
    """Use the installed supervisor's instance selection and the site's actual upstream port."""
    config = definitions(stack)
    supervisor_root = Path(config["SPEAKTOME_STACK_TURING"]).resolve(strict=True)
    # Instance resolves relative code_root and state_dir against its supervisor's worktree.
    # This module is loaded from the checkout being published. A different supervisor checkout
    # may launch it explicitly via code_root; resolve those relative settings before constructing it.
    instance_file = Path(config["SPEAKTOME_STACK_INSTANCES"])
    paths = StatePaths(Path(config["SPEAKTOME_STACK_STATE"]))
    supervisor = Supervisor(paths.accounts_db, instance_file, paths)
    upstream = urlsplit(definitions(front)["SPEAKTOME_SITE_UPSTREAM"])
    if upstream.hostname != "127.0.0.1" or not upstream.port:
        raise ValueError("expected an Oracle loopback site upstream with an explicit port")
    candidates = [spec for spec in load_instances(instance_file)
                  if spec.get("enabled", True) and spec.get("kind") == "meowdoku"
                  and spec.get("port") == upstream.port]
    if len(candidates) != 1:
        raise ValueError(f"expected one enabled Meowdoku instance on {upstream.port} in {instance_file}")
    spec = candidates[0].copy()
    spec["code_root"] = str(supervisor_root / spec.get("code_root", "."))
    for key in ("state_dir", "accounts_db", "speaktome_root"):
        if spec.get(key):
            spec[key] = str(supervisor_root / spec[key])
    child = Instance(spec, supervisor)
    if not child.code_root.samefile(checkout):
        # A deliberately separate deployment tree can serve this release if its tracked code agrees.
        def git(root, *args):
            return subprocess.check_output(["git", "--no-optional-locks", "-C", str(root), *args],
                                           text=True).strip()

        if (Path(git(child.code_root, "rev-parse", "--show-toplevel")).resolve() != child.code_root.resolve()
                or git(child.code_root, "rev-parse", "HEAD") != git(checkout, "rev-parse", "HEAD")
                or git(child.code_root, "status", "--porcelain", "--untracked-files=no")):
            raise ValueError(f"{child.name} runs a different revision or tracked edits at {child.code_root}")
    options = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    options.add_argument("--web-dir", type=Path, default=Path("build/meowdoku/web"))
    options.add_argument("--accounts-db", type=Path, default=child.paths.accounts_db)
    options.add_argument("--port", type=int)
    options.add_argument("--bind")
    args, _ = options.parse_known_args(child.command()[2:])
    if args.port != upstream.port or args.bind not in ("127.0.0.1", "0.0.0.0"):
        raise ValueError(f"{child.name} is configured for {args.bind}:{args.port}, upstream is {upstream.netloc}")
    if child.paths.root.resolve() != state.resolve():
        raise ValueError(f"{child.name} serves state {child.paths.root}; intended state is {state}")
    if not (child.code_root / args.accounts_db).samefile(StatePaths(state).accounts_db):
        raise ValueError(f"{child.name} uses an accounts database outside the intended state")
    folder = (child.code_root / args.web_dir).resolve()
    if not (folder / "boards.json").is_file():
        raise ValueError(f"{folder}/boards.json is missing; web_export --skip-boards requires baked boards")
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("state", type=Path)
    parser.add_argument("--stack", type=Path, default=Path("/etc/apache2/conf-enabled/oracle-stack.conf"))
    parser.add_argument("--front", type=Path, default=DEPLOY / "apache/oracle-front.conf")
    args = parser.parse_args()
    try:
        print(publication_folder(args.stack, args.front, args.checkout, args.state))
    except (KeyError, OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"REFUSED Oracle publication: {error}")
