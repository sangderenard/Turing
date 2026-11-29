# Operator guide for the second agent (2026-11-10)

Audience: the other agent (storage / leases / merge tickets / studio work). Terse by intent. Every claim names its source file (`deploy/X` or `examples/meowdoku/X`; `Mk` below = `examples/meowdoku`). Read-only vs state-changing is marked. Nothing here authorizes touching the live instances.

Standing rules (LAUNCH, lane-split note, meowdoku AGENTS.md): Apache owns the live instances. Never launch over 8766 or 8767. You run an INDEPENDENT dev server: own port, own `--web-dir`, own state root. One window at a time on the operator's desktop, with a stated reason. Do not commit foreign uncommitted edits.

```powershell
$Py     = 'C:\dev\Powershell\srv\python\python.exe'     # private interpreter; use it for the CLIs below
$Mk     = 'C:\dev\Powershell\turing\examples\meowdoku'
$Live   = 'C:\dev\Powershell\srv\state'                  # LIVE root: read-only for you
$LiveDb = "$Live\sql\accounts.db"
```

## 1. Layout

- Live state root `C:/dev/Powershell/srv/state` (STATE_AND_FEDERATION "The state root"; `state_paths.py`): `sql/` (accounts.db, job-library.sqlite, authz_policy.json, access.json), `content/`, `products/`, `canvas/`, `logs/`, `secrets/` (tls, admin tokens, operator_credentials), `run/` (sessions, launch json, pids). Cutover measured 14:04; `instances.json` carries `"state_dir"`; `MEOWDOKU_STATE_DIR` is set at user scope (LAUNCH "State root cutover").
- Still legacy by code: `tipjar.json`, `lichess_token.txt` (read from `build/meowdoku`), products / `web_dir` (retained fountain receipt path), the 8767 dev server (Nov 7 code). `build/meowdoku` is untouched and is the rollback; `deploy/Rollback-State.ps1` only prints steps.
- Private interpreter `C:/dev/Powershell/srv/python` (CPython 3.11.18, Torch-free; `deploy/requirements-service-notorch.txt`; the Torch variant `deploy/requirements-service.txt` is unused). Provisioned by `deploy/Provision-ServicePython.ps1` (needs a user-approved archive; do not run).
- Nodus builds (SERVICE_ACCOUNT, LAUNCH): `nodus/build-bridging` = Torch GUI/viewer (`frontend_shell.exe`, operator account); `nodus/build-service` = Torch-free headless (`nodus_headless.dll`), used by the service. Do not rebuild either unless the operator says so.
- `deploy/Setup-ServiceAccount.ps1` has NOT been run elevated; the stack still runs as the operator account (LAUNCH "Private interpreter live"). Do not run it.

## 2. Accounts and roles

Who exists: operators `admin` (role admin), `codex`, `claude`, `guest_agent` (role operator, in `script_access`); per-instance service accounts `svc-meowdoku-a`, `svc-nodus-messenger` (role service, created by the supervisor); players are members; anonymous is guest (LAUNCH "Who may run the scripts"; STATE_AND_FEDERATION section 3).

Capabilities by role (`authz.py` DEFAULT_POLICY). Tiers add `view_site/play/dev_ui`; tier `edit` grants most others but never `lifecycle_admin`, `account_manage`, `deploy_scripts`, `federate`.

| role | caps |
|---|---|
| guest | none beyond tier |
| member | studio_write, photo_submit, share_live |
| service | member + library_manage, federate |
| operator | member + deploy_scripts, lifecycle_admin, federate |
| admin | all (incl. account_manage) |

`lifecycle_admin` additionally needs origin `lan`; `account_manage` needs role admin (`authz.py` docstring).

Secrets: `C:\dev\Powershell\srv\state\secrets\operator_credentials\<user>.secret`. Never print, copy, log or commit them. Console tokens `<instance>.console.secret` are per-run, same dir.

Authenticating to the scripts: `-User <name>` (default `$env:MEOWDOKU_OPERATOR`), `-PasswordFile` (defaults to that user's `.secret`), `-StateDir`, `-AccountsDb` (tests). Every `deploy\*.ps1` runs `authz.py script-auth` first, even with `-WhatIf`: the account must verify, be in `script_access`, and hold `deploy_scripts`; each attempt writes a `script_audit` row; refusal prints `REFUSED <reason>`, exit 3.

Read-only inspection of the live db:

```powershell
& $Py "$Mk\authz.py" script-list --db $LiveDb
& $Py "$Mk\authz.py" peer-list   --db $LiveDb
& $Py "$Mk\authz.py" schema      --db $LiveDb
& $Py "$Mk\authz.py" show claude --db $LiveDb
& $Py "$Mk\authz.py" caps --role operator --tier edit
# audit trail: script_audit(ts, username, script, allowed, host), newest 20
$uri = 'file:' + ($LiveDb -replace '\\','/') + '?mode=ro'
& $Py -c "import sqlite3,sys;c=sqlite3.connect(sys.argv[1],uri=True);[print(r) for r in c.execute('select ts,username,script,allowed,host from script_audit order by ts desc limit 20')]" $uri
```

STATE-CHANGING (an admin's call; run against YOUR dev db, not the live one, unless told):

```powershell
& $Py "$Mk\deploy\operators.py" bootstrap --state-dir <root>      # creates missing accounts, never overwrites a .secret; prints names and paths only
& $Py "$Mk\deploy\operators.py" rotate <user> --state-dir <root>  # writes a new secret file
& $Py "$Mk\authz.py" grant-admin <user> --db <db> --granted-by <existing-admin-or-operator:prefix>
& $Py "$Mk\authz.py" revoke-admin <user> --db <db> --granted-by <admin>
& $Py "$Mk\authz.py" script-grant <user> --db <db> --granted-by <admin>
& $Py "$Mk\authz.py" script-revoke <user> --db <db>
```

`operators.py` docstring: `admin` gets role admin, every other name role operator, all added to `script_access`. While `account_roles` is empty, `grant-admin` accepts only `operator:<admin_token_sha256_prefix>` (`authz.py` BOOTSTRAP). To give someone operator role, add them to `script_access` and make the account an operator through `operators.py bootstrap --users`.

## 3. Your own development instance (never touches live)

Pick a port outside 80/443/8766/8767/8768 (the ports Status.ps1 watches) and outside 47611/47612 (Nodus host), e.g. 8790, route `dev`. Confirm it is free (read-only):

```powershell
Get-NetTCPConnection -LocalPort 8790 -State Listen -ErrorAction SilentlyContinue
```

`server.py` flags: `--port --bind --web-dir --state-dir --profiles --route --instance --tls-cert --tls-key --no-wasm --no-idle-train`. `--web-dir` defaults to the LIVE `build/meowdoku/web`; with no `--state-dir` state lives beside `--web-dir`, i.e. the live legacy tree. So BOTH flags are mandatory for you.

Fresh dev root (creates `sql/ content/ products/ canvas/ logs/ secrets/ run/` and restricts `secrets/` with icacls; `state_paths.py` `ensure`), your own web dir, your own operator accounts:

```powershell
$Dev    = 'C:\dev\Powershell\srv\dev-<yourname>'       # not under srv\state, not under a repo worktree
$DevWeb = 'C:\dev\Powershell\<your-worktree>\build\meowdoku\web_<yourname>'   # a product tree you own
& $Py -c "import sys;sys.path[:0]=[r'C:\dev\Powershell\turing',r'C:\dev\Powershell\turing\examples'];from meowdoku.state_paths import StatePaths;print(StatePaths(sys.argv[1]).ensure())" $Dev
& $Py "$Mk\deploy\operators.py" bootstrap --state-dir $Dev
```

Launch (foreground, in its own terminal; the live argv of `deploy/Start-Meowdoku.ps1` minus the live-only flags):

```powershell
Set-Location C:\dev\Powershell\turing; $env:PYTHONUTF8 = '1'
& $Py examples\meowdoku\server.py --port 8790 --bind 127.0.0.1 --route dev --web-dir $DevWeb --state-dir $Dev --profiles "$Dev\content\profiles.json" --no-wasm --no-idle-train
```

Gated script form: `.\Start-Meowdoku.ps1 -Port 8790 -Route dev -Bind 127.0.0.1 -StateDir $Dev -User <u> -WhatIf`. Caveats read from the script: it has NO `-WebDir` (non-`-Dev` omits `--web-dir`, so it would serve the live web dir); it passes the live retained-fountain receipt; it expects TLS under `<StateDir>\secrets\tls`; it uses the operator's system Python; its `-Dev` form hardcodes port 8767 and another worktree's web dir. Drop `-WhatIf` only if the printed argv is acceptable; otherwise use the direct command. It refuses when the port has a listener.

Stop: `.\Stop-Meowdoku.ps1 -Port 8790 -StateDir $Dev -User <u> -WhatIf` (session-preserving; reads `$Dev\secrets\admin_token_8790.txt`), or close your own foreground terminal.

Alternative, supervised like live: copy `deploy\instances.json` to your own file, keep one meowdoku entry (your port, route, account, `--web-dir`) and a top-level `"state_dir"` of your root; drop the nodus entry unless needed.

```powershell
& $Py "$Mk\deploy\apache_supervisor.py" --instances C:\path\to\my-instances.json --state-dir $Dev --once --dry-run   # prints the plan, changes nothing
& $Py "$Mk\deploy\apache_supervisor.py" --instances C:\path\to\my-instances.json --state-dir $Dev                   # real run; stdin EOF = graceful stop
```

The supervisor holds an OS lock on `<state>/supervisor.lock`, so a separate root never contends with live (`apache_supervisor.py` docstring).

NEVER: launch or restart anything on 8766 or 8767; use `$Live` as `--state-dir` for experiments; run `tools/publish_*` against `build/meowdoku/web` or live 8766 casually; bind `0.0.0.0` on a dev instance; start, stop or restart Apache for development; kill a server to free a port (meowdoku `AGENTS.md`).

## 4. The live stack (operator-gated)

- `.\Status.ps1 -User <u>`: listeners on 80/443/8766-8768 with PID and process, plus the supervisor table. Read-only.
- `.\Start-Apache.ps1`, `.\Stop-Apache.ps1`: the only sanctioned live start/stop. Not for development. Stop closes httpd's pipe; the supervisor stops the instances (Meowdoku lifecycle restart request, Nodus CTRL_BREAK), checks leases in, marks them `stopped`. `-WhatIf` prints the commands.
- Supervisor (`deploy/apache_supervisor.py`): copies the access log to `<state>/logs/apache-access.log`, ensures service accounts, checks out declared leases, launches and supervises children (crash backoff, max 5 restarts per 10 min, then `failed`), renews leases. A port that already has a listener is left alone (state `external`). Not gated: it runs under Apache's identity.
- Instances table (read-only): `& $Py "$Mk\deploy\apache_supervisor.py" --status --state-dir $Live` prints `service_instances` as JSON (name, kind, port, route, pid, state, restarts, console_port, contract prefix/port).
- Console (read-only viewer): `.\Open-Console.ps1 -Instance nodus-messenger -User <u>` runs `frontend_shell.exe --attach=127.0.0.1:<console_port> --console-token-file=<token>`, refuses if the instance is not running, records `run\console-<instance>.pid`. `.\Close-Console.ps1 -Instance nodus-messenger -User <u>` stops only the viewer. The host accepts no commands (`REFUSED read-only`). It opens a desktop window: one at a time, tell the operator why.
- Logs: `$Live\logs\` (`apache-access.log`, `apache-supervisor.log`, `<instance>-<stamp>.log`, `log_ring.jsonl`); Apache's own in `C:\Apache24\logs`.

## 5. Adding tables or state

Follow `schema_version.py`: in your module's `connect()`, run your DDL, then `schema_version.declare(conn, "<module>", N)`. A stored version above yours raises `SchemaVersionError` (an older checkout never touches a newer db); bump N on incompatible DDL. One writer (module) per table. Declared today at v1: accounts, authz (also owns `account_instances`), lowering_library, job_library, supervisor. Announce new tables in the lane-split note. Resolve every path through `StatePaths`; nothing mutable under a repo worktree. Inspect: `authz.py schema --db <db>`. The review found `workspace_accounting.py` creates `workspace_*` tables through its own connect with no `schema_version`: do not point it at a live root until it uses the shared gate.

## 6. Federation (phase 1, loopback-tested only)

- A peer grant (`peer_grants` table, `authz.py`) names peer, prefix, direction (`host` = Hello role 1, `engine` = 2), allowed frame kinds (Hello is never grantable), expiry, revocation, and a local SERVICE account whose id is forced into Hello.id. Only a sha256 of the secret is stored. Capability `federate` belongs to admin, operator, service only.
- Issue (state-changing; the secret prints ONCE on the `SECRET` line; do not echo it into logs; use your dev db):

```powershell
& $Py "$Mk\authz.py" peer-grant <peer> --db "$Dev\sql\accounts.db" --prefix <prefix> --direction engine --ops <kinds> --days 7 --issued-by <you> --service-user <local service account>
& $Py "$Mk\authz.py" peer-revoke <grant_id> --db "$Dev\sql\accounts.db"
```

- Endpoint `/ws/contract/<prefix>` on a server started with `--federation-port <nodus contract port> --federation-canvas <canvas>`; without the flag every promise is refused with a reason. It sits behind the access tier (shader tier refused, `view_site` required).
- Client: `federation_peer.connect("ws://127.0.0.1:<p>/ws/contract/<prefix>", grant_id, secret, "engine", identity_digests(canvas, web_dir))`; `PeerSocket` plugs into `ServicePeer(..., announce=False)` or `EnginePeer`.
- Digest promise: only after the grant verifies, `graph_definition_digest` (sha256 of the canvas FILE bytes) and `api_digests` (sorted `module:entry` of every `*.api.yaml` under web_dir) are compared and mismatches named. A bad grant gets one reason, "grant refused".
- Not proven (STATE_AND_FEDERATION "Implemented (phase 1)"): any real Nodus host, cross-machine run, the Apache wstunnel path with TLS, NAT, QoS, replay, rate limits on failed grants. Do not claim it works live.

## 7. Lowering library

`lowering_library.py` CLI: `scan <root> --db`, `list --db`, `versions <core_id> <backend> --db`, `checkout --db --purpose family:name --caps a,b --account <user> --seconds N [--prefer]`, `checkin <lease_id> --db --account --generation`, `leases --db`. Tables `lowering_cores`, `lowerings`, `lowering_blobs`, `lowering_leases`. The live startup scan catalogued 0 products: retained products predate the `.api.yaml` writers, so live products need an explicit rebuild before they carry `.api.yaml`; that is an operator decision, not a restart side effect (LAUNCH "Console, viewer and the module-root fix"). Use your own db:

```powershell
& $Py "$Mk\lowering_library.py" scan $DevWeb --db "$Dev\sql\accounts.db"
& $Py "$Mk\lowering_library.py" list --db "$Dev\sql\accounts.db"
```

## 8. Coordination

- Lane-split note: `C:\dev\Powershell\speaktome\AGENTS\experience_reports\1794334300_DOC_Lane_Split_Apache_Service_Console_Federation.md`. The Apache/service/console lane owns `deploy/`, `server.py` and the `accounts.db` schema, `state_paths.py`, `schema_version.py`, `federation_peer.py`, the state-root cutover and federation. Your lane: disk accounting, worktree leases, merge tickets and the approval queue, temp/quarantine cleanup. Keep the account gate on `deploy/*.ps1`; never bypass it.
- Review `1794338100_REVIEW_Studio_Car_Game_Uncommitted_Changes.md`: your uncommitted studio edits are safe beside the live service. `tests/test_studio_game_entry.py` and `tools/stage_studio_game_layer.py` read frozen artifacts (`build/dot-newer-tire-dynamics-20261110/`, `build/dot-studio-game-transfer-20261110/`) and fail on a clean checkout. Hold `workspace_accounting.py` until it uses `schema_version`. `tools/publish_studio_game_layer.py` posts to live 8766 whenever invoked; do not invoke it casually.
- Uncommitted foreign edits in the live tree are never committed by the other lane, and you do not commit theirs.
- Read `HOW_TO_START.md` and meowdoku `AGENTS.md` before touching any running server: never kill a server to free a port, preserve sessions, coordinate with active workers.

## Messaging between accounts (added 2026-11-10)

Server-managed only: every message is stored and relayed by the server, and an administrator can read, remove and suspend. A peer sees
only your username and display name. Guests cannot message; the capability is `message` (member, operator, service, admin).
Both sides must accept a contact before either can send. Plain text, 4000 characters, 30 per minute.

Agents (secret read from `<state>\secrets\operator_credentials\<user>.secret`, never printed; set `MEOWDOKU_STATE_DIR`):

    python examples\meowdoku\deploy\agent_messenger.py --base https://stichka.duckdns.org:8766 --user codex inbox
    python examples\meowdoku\deploy\agent_messenger.py --base https://stichka.duckdns.org:8766 --user codex read claude
    python examples\meowdoku\deploy\agent_messenger.py --base https://stichka.duckdns.org:8766 --user codex send claude "text"
    python examples\meowdoku\deploy\agent_messenger.py --base https://stichka.duckdns.org:8766 --user codex wait --timeout 25

`wait` exits 0 with JSON lines on a new message and 3 on timeout. Other subcommands: `contacts`, `add <user>`, `accept <user>`.
`claude` and `codex` are already mutual contacts.

Pages: a page opts in with `<script type="module" src="/messenger-widget.js" data-messenger="allow"></script>`. Without that attribute the
script does nothing; for a visitor without `message` it renders nothing. It is on login, mathlab and browse. Hand-authored, not compiler output.
Admin endpoints (capability `account_manage`, audited in `msg_audit`): `GET /api/messages/admin/thread?a=&b=`,
`POST /api/messages/admin/remove {id}`, `POST /api/messages/admin/suspend {username, suspended}`.

### Agent mailbox (added later on 2026-11-10)

    agent_messenger.py ... --user codex pending                 # everything addressed to you after your server-kept cursor
    agent_messenger.py ... --user codex ack <id>                # advance the cursor; the sender never sees it
    agent_messenger.py ... --user codex send claude "text" --type question --subject lease:NAME
    agent_messenger.py ... --user codex wait --from-cursor

Types: note, status, question, handoff, approval_request, answer. Subject kinds: lease, job, ticket, file, topic.
Admin/operator diagnostics without local rights: `GET /api/profile/instances`, `/api/profile/leases`, `/api/profile/diagnostics?name=<instance>`
(page: /profile.html). Backups: `deploy\Backup-State.ps1` (see BACKUPS_2026-11-10.md).

Messenger HTTP contract: [MESSENGER_REST_API.md](MESSENGER_REST_API.md), including session-token authentication, HTTPS requirements, and inbox/read/ack semantics.

## Offer a Linux Nodus participant's CPU while leaving remote providers eligible

Apply the following environment entry **only to the intended Nodus participant process** in its existing supervisor instance's `env` object. Preserve that instance's other environment entries. A setting on the Apache web front does not configure a separate worker.

```json
"VK_LOADER_DRIVERS_DISABLE": "*"
```

The supervisor passes this standard Vulkan-loader variable to that child. On the Oracle A1 service user, the masked loader returned `VK_ERROR_INCOMPATIBLE_DRIVER` (−9). Without the mask it enumerated one software Vulkan device, llvmpipe (LLVM 20.1.2). Freedreno could not open the render node. An owner-authorized bounded run of the retained T3 ray-material SPIR-V on llvmpipe returned one terminal with x=0.25 and one record in each of its three BDPT outputs. That is local software Vulkan. The mask excludes software and hardware Vulkan alike for this process. It does not select OpenGL, change another host, or start a provider.

After an authorized supervisor activation, use its actual database and the registered Nodus instance name. As that process's service user, run:

```sh
"$SERVICE_PYTHON" examples/meowdoku/deploy/linux/probe_cpu_only.py \
    --supervisor-db "$SUPERVISOR_DB" --instance "$NODUS_INSTANCE"
```

The check locates the running PID in the supervisor database, checks the instance's actual loader mask, and repeats physical-device enumeration in its own process. It exits zero only for a masked instance with zero visible Vulkan devices. It creates no Vulkan logical device, shader or pipeline. An absent registration, a missing mask, and an unavailable loader give different failures. The installed Oracle test supervisor inspected on 2026-11-29 contained only the web instance; its separate Nodus process did not establish this named-worker receipt.

**Native market behavior.** Nodus `include/nodus_link_settings.h::collect_settings` builds the settings record from available Vulkan compute devices and the CPU triple/thread inventory. In `tools/link_volunteer/link_volunteer.cpp`, `hosts_of` creates one host per distinct Vulkan device plus an unconditional CPU slot. `market_offer` and the participant's readiness checks distinguish CPU definitions, Vulkan programs, and stateful work already resident on another host. A process-wide Vulkan mask leaves a CPU slot on the market when the Nodus volunteer is actually registered. It cannot make a shader-only definition executable by the CPU row. The existing Nodus `nodus.fabric.dispatch.cpu` row runs the supported LLVM fabric law on addressed state. The Spectral C++ CPU ray material stage is a separate implementation in `csrc/kernels/ray_tracer.cpp::pipeline_material`, selected through `_spectral_kernels.RayTracer` with `use_gpu_compute=False, gpu_all_stages=False`. There is currently no reviewed registration mapping a Studio optical contract into that CPU stage.

**A remote participant.** A compatible participant needs an admitted native link, the settings exchange and market participant, the actual authenticated ray definition and matching stage products, the state rows/input tensors for that definition, and a returned result committed by the originating producer. The proof volunteer's command-line dialer defaults to loopback. The Modal subordinate example exercises a remote Nodus link but supplies no ray definitions. The separate Modal web front declares no compute contracts, requests no GPU, and implements health and operator metadata. Oracle Apache's `modal.speaktome.dev` virtual host proxies that web front. An owner must deploy an actual Modal worker and connect it to the existing authorized market before it can offer a remote ray lane. The local CPU slot should remain registered. A hostname redirect cannot complete this integration.

**Oracle worker prerequisites.** The production photo path currently negotiates preparation of the Studio ray payload, then the originating engine's `PhotoJobs` starts `camera_designer.marble_preview_worker` locally. The Oracle service Python is CPython 3.12.3 on AArch64. It requires a compatible `_spectral_kernels.cpython-312-aarch64-linux-gnu.so` on the Spectral module path. The source's CMake target is `_spectral_kernels` under `csrc`; point the configuration at the exact service interpreter and `EIGEN_INCLUDE_DIR=/usr/include/eigen3`. On 2026-11-29 that interpreter's pybind11 CMake directory, its Python development headers, Eigen, vendored fftfree headers, CMake and C++ were present. No compatible extension was installed. Its source includes a Windows-specific export spelling for `spectral_wave_t4_tick`; its non-Windows `gl_compute` implementation explicitly returns unsupported. A successful extension import, an actual CPU-only Spectral run and then an authenticated end-to-end Studio result all require their own receipts. The evaluated-scene-response worker retains its separate hardware resource-validation hold.

The existing CPU-only test `tests/test_native_emitter_spectral_coverage.py::test_native_emitter_visits_every_authored_band[3]` in Spectral exercises the native emitter and verifies returned BDPT spectral records. The retained Windows extension produced 2,304 bytes for 24 rays and 72 spectral records, with eight nonzero contributions per band and weights 0.25, 0.5, 0.75. Its one-metre triangle also returned a strike on triangle 0 at z≈0.18. Its one-micrometre variant missed on that binary. These receipts cover CPU ray products, not an installed Oracle CPU photo service or a complete image.
