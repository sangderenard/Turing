# Python rows that do not compile: shipping files (route 2) and pulling repositories (route 3)

Written 2026-12-24 by the chip-rows-turing session. Nothing here is built. The owner's answer for now is that the three
rows that cannot compile by their nature stay on this PC; this page is the facts for changing that later.

## 1. Route 2, proven by running (on this PC)

Method (`python-rows-tools/route2.py ROW`): run the row's callable in a fresh interpreter on fixed inputs with its state fed
back; record every workspace file loaded by the end of the calls (imports inside function bodies included); copy exactly
those files, and every data file they opened, into an empty folder laid out by import root; run the same calls in a second
fresh interpreter (`-s -P`, all `PYTHON*`, `NODUS*`, `TURING*` variables removed) whose path holds only that copy; compare
every result, and list any workspace file the second run opened (none did, apart from the test script itself reading
`freight_lift_control.pyabi` for its port names). Both runs use `PYTHONHASHSEED=0`; section 1a says why. The file lists are in `python-rows-route2/<row>.files.txt`.

| Row callable | Calls | Workspace files | Size | Third-party packages loaded | Copy-only run equals this PC |
|---|---|---|---|---|---|
| `_nodus_slime_stage.stage` | 10 (two RK4 steps) | 1 | 2 KB | numpy | yes |
| `fab_chips.sheet_cycle` | 40 ticks, two tapes | 3 (`fab_chips.py`, `fab_kpath.py`, `pcb.py`) | 98 KB | numpy | yes |
| `fab_chips.sheet_cutter_cycle` | 40 | same 3 | 98 KB | numpy | yes |
| `fab_chips.printer_cycle` | 40 | same 3 | 98 KB | numpy | yes |
| `office_printer.print_packet` | 8 | 84 (22 engine_toy, 61 turing/src, the row) | 1.88 MB | numpy, torch, torchgen, networkx, tqdm, colorama, typing_extensions | yes |
| `freight_lift_control.step` | 60 | 99 (37 engine_toy, 61 turing/src, the row) | 2.42 MB | same seven | yes |
| `_nodus_dt_policy.steer` | 30 | 64 (63 turing/src, the row) | 1.22 MB | same seven | yes |
| `generator_engine_chip.three_phase_plant` | 25 | 354 (339 Python, 13 C sources and headers, 2 YAML) | 18.4 MB | numpy, torch, torchgen, cffi, pycparser, sympy, mpmath, networkx, joblib, pygame, yaml, tqdm, colorama, typing_extensions, pkg_resources | yes, with the hash seed fixed |

What the proof does and does not show:

- It shows the file list is complete for the calls made. It ran on Windows x86-64, so it does not show the row runs on
  Linux ARM. I did not look at Oracle (not mine to touch), so whether numpy or torch are installed there is not checked.
- `three_phase_plant`: the first list was made from loaded modules and missed `c_backend/ctensor_ops.h` and 12 other C files
  that Turing's C tensor backend reads at import. The list now has them. Without `nodus_tensor_core.dll` beside it (this PC
  finds it in `nodus/build/Release`) the copy-only run compiled that C backend with gcc at start-up, so a worker needs
  either a C compiler or a tensor core library built for it. The answers were the same either way.
- `print_packet`, `freight` and `dt_policy` also open `nodus_tensor_core.dll` here; without it they gave the same results.
- `print_packet`, `freight`, `dt_policy`: the 61 to 63 Turing files and torch arrive through module-level imports
  (`pcb` → Turing's AbstractTensor → torch). `print_packet` itself only unpacks six integers, does arithmetic and packs
  six. Shipping it by route 2 means installing torch on the worker for a row that never calls it.
- `win32` and `_distutils_hack` also appear in every run; they are start-up hooks of this PC's Python, not needs.
- Not run: `fab_chips.fabricator_pickup_row`, `_nodus_studio_sampled_visibility.sample`, `speaktome_bridge.exchange`
  (section 2 says why).
- Besides the files, every Python row needs a CPython 3.11 with these packages on the worker, and its generated binding
  has this PC's absolute `SOURCE` path compiled in. The binding is the main session's side.

Recommendation, per row:

- Slime stage and the three cycle rows: route 2 is small (1 to 3 files and numpy) and proven here. If a worker has
  CPython 3.11 and numpy they can go as files now; they are also the nearest to compiling once bytes-as-words is in.
- `print_packet`, `freight_lift_control.step`, `_nodus_dt_policy.steer`: do not ship as files; wait for the compiler.
  Route 2 would put torch on the worker for three rows of scalar arithmetic.
- `three_phase_plant`: stays on this PC, in one process. Its state is not whole in its `engine` pin (section 1a), so it
  cannot be moved to another process, as files or compiled, without a jump in the engine's state.

## 1a. Found on the way: the plant engine's state pin does not carry the whole engine

`generator_engine_chip.py` says "The state pin carries the sim: each call restores the span into the chip's own sim object".
Two separate faults, both shown on this PC:

1. **State is missing from the pin.** `pin_handover.py`: 25 calls in one process; the pin after call 12 is then given to a
   new process, which makes the other 13 calls. 0 of 13 calls agree, even with the same `PYTHONHASHSEED`: at the first call
   119.2 rpm where the uninterrupted run has 130.6, at the last 284.2 where it has 370.5, and `running` is 1 where it is 0.
   In one process the simulator object is kept in the module dictionary `_SIMS`, which hides this. Which fields are
   missing was not traced.
2. **The pin's layout differs between processes.** The same calls in two processes give the same ten numeric outputs, but
   32 to 39 of the 4,100 doubles sit in different slots: `node_omega` and `net_torque` (322 nodes each) and, in one
   comparison, two `out_circuit_*` spans. With `PYTHONHASHSEED=0` in both the pins are identical. Cause of the first two
   (read): `engine_toy/drivetrain_graph.py:3633` keeps `_node_ids` as a `frozenset` of strings and `engine_state.py`
   iterates it. The `out_circuit_*` spans were not traced.

Consequence: the engine does not resume correctly when its process is replaced. That should include reopening a saved house,
which was not tested. Not changed: it is engine_toy source, outside this task.

## 2. The three rows that cannot compile by what they are (read, and checked against the source; none was run)

**`speaktome_bridge.exchange`** (`chip.speaktome-bridge.firmware`). It parses a JSON request and makes blocking HTTPS calls
(5 s timeout) to the SpeakToMe service through `speaktome_mcp.rest.Rest`, or drives `speaktome_mcp.server.Server`. Its
connection is a module global. It reads five environment variables, one of which names a secret file for the Resident
account. To run off this PC it would need: `speaktome_bridge.py`, `speaktome/speaktome_mcp/{__init__,rest,server}.py`
and whatever those import; a Python with `ssl`; the service's address reachable from there; and the Resident account's
secret on that machine. The owner has ruled no key of this PC on Modal. Proposal: it stays on the machine that holds
the account, which is this PC. It is the house's line to its own service, not work to share out.

**`fab_chips.fabricator_pickup_row`** (`chip.server.panel_order`). Its state is a module global
`_panel_jobs = PanelJobController(Path(drive), json.loads(manifest))` from `engine_toy/server_os.py` (1,259 lines): the
installed Fabricator's operating system. It reads and writes job files under the `drive` folder (22 file operations in
that file), uses `yaml`, `shutil`, `subprocess`, and imports inside its methods `fab_support`, `chip_programmer`,
`board_layout`, `fab_process`, `workbench`, `office_store`, `house_stock`, `stock`, `printed_parts`, `learning_chips`
and Turing's `src.compiler.abstract_ui_tools`. Off this PC it would need the whole `engine_toy` tree and Turing (route
3), and the drive folder would have to live on that machine, which splits the Fabricator's files from the house that
shows them. Proposal: it stays on this PC. If the Fabricator server is ever to run elsewhere, that is a decision about
where its drive lives, before any question of files.

**`_nodus_studio_sampled_visibility.sample`** (`nodus.studio.geometry.sampled_visibility`). A wrapper around
`_spectral_kernels.RayTracer`, which is `spectral-analyzer/_spectral_kernels.cp311-win_amd64.pyd`: a Windows x86-64
binary, not tracked by Git, that cannot load on Linux ARM. It also reads `pbr.f32` from the `folder` its port names, keeps
the scene in a module global, and waits inside the call (a loop with `sleep(.001)` and a 60 s deadline) for the tracer
to drain. The parts that only compute are `Scene.prepare` (triangle assembly with numpy) and the ray setup in
`Scene.view` (`camera_designer.studio_transport_parity.studio_pixel_rays`); the tracing itself is the binary. Off this
PC it would need `_spectral_kernels` built for that machine, the package folder with `pbr.f32` present there, and
`camera_designer` and `material_db` from spectral-analyzer (14 files, 3.6 MB at import, with numpy and torch).
Proposal: it stays on this PC. The portable form of this work is the native ray rows, not this Python row.

## 3. Route 3: Nodus pulls the repositories

What a pull could reach today (read with `git rev-list --count origin/<branch>..<branch>` on 2026-12-24):

| Tree a row needs | Repository | Local default is ahead of GitHub by |
|---|---|---|
| `engine_toy` (921 tracked files) | outer `nogodsnomasters` | 84 commits |
| `turing/src` | Turing | 47 commits |
| `speaktome/speaktome_mcp` | speaktome | 14 commits |
| `camera_designer`, `material_db` | spectral-analyzer | 4 commits; `_spectral_kernels` is build output, not in Git |
| row tools | Nodus | the working branch is not on GitHub at all |

So a worker that pulled today would run older laws than this PC, silently. A push is the owner's alone.

If route 3 is ever wanted, the smallest form that stays honest, as a proposal to talk through and not a design to build:

1. A Python row's descriptor names its source by repository and path inside it, not by an absolute path of this PC.
2. A kit that carries such a row names the exact commit of each repository the row was laid from.
3. The worker fetches that commit into its own cache folder and puts it on the row's path. A commit that the remote
   does not have is a refusal that says so in the kit report (as "was not built there" does today), never a fallback to
   whatever branch is there.
4. No secret is ever in a repository or a kit. A row that needs one (the bridge) is not eligible.
5. It serves rows whose needs are only Python files and installable packages: `three_phase_plant`,
   `freight_lift_control.step`, `_nodus_dt_policy.steer`, `print_packet`. It does not serve the three rows of section 2.

Which rows need route 3 at all: none strictly, since route 2 now has a proven list for each of the eight. The largest,
`three_phase_plant` (354 files), is the one where a pull would be simpler than a shipped list. The compile candidates are better served by the compiler session; the three rows of section 2 are not served by any route without a decision
about where their files, binary or secret live.
