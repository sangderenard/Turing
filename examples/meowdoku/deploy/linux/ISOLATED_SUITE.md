# Oracle isolated service profile

Run as the private service user. Use an existing service-owned mode-0700 staging directory with a complete, writable copy of the intended Meowdoku web release at `web/`. The worker refreshes the manual there. The game processes share this web root for sequential acceptance and have separate SQL and condition directories. Keep the working directory, web assets and writable children on the private staging filesystem. The normal game entry can compile missing products during startup. Use the supervisor's dry run to inspect the profile before scheduling any builds.

On the measured Oracle A1 release, the full installed web plus matching home-published law, pilot, predictor, shell and weights produced a 445-file root. Home's law Wasm SHA-256 was `1008a0b1582cd92d1e7492d62da79d1a2d068c438373111c1b1fc339184da8cd`, and the accompanying ABI was `75060b446e18f6c925f106aa443cda53fddfb0ba0ef296f07aab0e569f966942`. Use the binary and ABI from the same release. The current service preparation functions verify source digests against the running checkout. The canonical `engine_toy` path supplies `symbolic_parts` for the graph and predictor paths.

After preparing the staged web directory, use the source tree containing this profile:

```sh
umask 077
# STAGE is the private directory containing web/. PROFILE is the checked-out isolated_profile.py.
printf 'CANVAS V4\n1 1 56\nOFFSET 0 0\n\n' > "$STAGE/blank.canvas"
PYTHON=/srv/powershell/srv/service-venv/bin/python
"$PYTHON" "$PROFILE" "$STAGE" \
  --turing /srv/powershell/turing --speaktome /srv/powershell/speaktome \
  --engine-toy /srv/powershell/engine_toy --python "$PYTHON" \
  --nodus /srv/svc/nodus-ports --native /srv/svc/nodus-ports/build-ports \
  > "$STAGE/acceptance-instances.json"
"$PYTHON" /srv/svc/turing/examples/meowdoku/deploy/apache_supervisor.py \
  --instances "$STAGE/acceptance-instances.json" --once --dry-run
```

Change the paths to select another checkout or retained native directory. Use `--first-port` to select a private port range. The base profile uses offsets 0 through 3. The routed profile also uses offsets 4 through 9 as described below. The default is 38660. Stop each owner-selected test process when its acceptance finishes. This profile does not register itself with Apache. All roles start stopped. The blank Nodus host uses its private authenticated loopback console, and the mirror reads that console through the prebuilt ARM64 canvas library. The task worker uses an empty private queue with no cron port or hosted accounts. For independent interactive tests, use separate staging roots, port ranges and web copies.

### Studio module and geometry admission

The `--spectral PATH` profile option sets the web roles' existing `SPECTRAL_ANALYZER_ROOT`. Point it to a complete private Spectral source release containing the matching Python extension beside `camera_designer/`. The A1 receipt used CPython 3.12.3, Spectral native sources `19c847eecb05a436a36794304366b2fdcf3880f3`, GCC, the selected service interpreter's pybind11, system Eigen at `/usr/include/eigen3`, and system OpenGL linkage for symbols shared by the CPU extension. The native WGL context factory is unavailable on Linux. The isolated build used:

```sh
cmake -S "$SPECTRAL/csrc" -B "$SPECTRAL/build" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF -DEIGEN_INCLUDE_DIR=/usr/include/eigen3 \
  -DPython3_EXECUTABLE="$PYTHON"
cmake --build "$SPECTRAL/build" --config Release --target _spectral_kernels --parallel 1
```

The verified ARM64 module `_spectral_kernels.cpython-312-aarch64-linux-gnu.so` had SHA-256 `10d08c9bc68474e37437e565fad14484d080031d35a6bd8ec39e68b7045346ef`. The installed A1 Sessions instance passed that selected path to its PhotoJobs instance. PhotoJobs admitted all 45,091 triangles of the saved MRP1. The native CPU ray returned 23 columns through Nodus; the separate CPU virtual-film reference produced a 16×16 PNG, with 65 nonblack display pixels. The ordinary PhotoJobs exposure worker still calls its desktop OpenGL context, shutter/sensor estimator and HDR texture readback. Neither the module selection nor this admission changes that worker. Keep the private stage separate from installed application trees until the owner promotes a complete release.

A creator POST to `/api/marble_photo` checks the saved object, validates the packet and resolves ownership before reporting capacity. A worker explicitly configured with `SDL_VIDEODRIVER=dummy` returns HTTP 503 for a new exposure. An authorized caller can still reopen its retained completed job. The Studio client displays the server error. An unset display variable, the Nodus Vulkan capability mask and a Modal operator health response do not select this behavior.

| Stage | Studio worker contract | A1 CPU evidence |
| --- | --- | --- |
| Scene and materials | `prepare_photo_geometry` validates MRP1 and prepares triangle order, normals, material inputs, sphere regions and emitters. | `native_t5_scene_inputs` supplies geometry and band material data to native CPU traversal. The saved scene produced both strike and miss rows. |
| Forward transport | `_gpu_ray_field_prebuilt` takes geometry, shade, material table, native PBR tensors, regions, source contexts and film basis. `_gpu_pump_prebuilt` advances the 96³ forward field with the configured bounce budget. | This is the first missing estimator output. Native CPU strike and miss rows contain per-ray observations. The T5 virtual film produces focal-plane pixels. Neither supplies the worker’s advancing forward-field state. `ForwardFieldPublisher` copies existing estimator state. |
| Shutter and sensor | The worker prepares timed frames in Python. Within each frame it advances transport and `SensorAccumulator` for the selected lanes, film response and sensor strips. Sampled black pixels count toward coverage. | The CPU trial uses its own emitter rays, sensor sweep and BDPT connection. It produces no Studio per-frame, per-lane band exposures or sampled-pixel coverage. Cooperative intersection participation still requires the original worker. |
| Preview and HDR | `_snapshot` reads scalar exposure and coverage from the sensor textures. Fixed three-band processing uses `sensor_to_linear_srgb` and `render_linear_srgb`. Eight bands use `project_spectral_exposure`. The worker writes preview PNGs and finalized NPZs with the applicable linear exposures, film parameters, color profile and geometry metadata. | The existing color transformations can be reused when those sensor measurements are present. The saved A1 virtual-film PNG and linear array exercise a different estimator. The inspected Modal operator advertised no GPU and no contracts; it cannot currently claim a complete Studio exposure. |

For the saved one-second fixed-three-band MRP1 (SHA-256 `ea54e0468e5194fd1766fb90a2ae8f5cc7e72178b2c9bdb3ab0a3213defe494e`), A1 executed the worker's actual CPU preparation, including `prepare_photo_geometry` with the default `prepare_sources=True` and `_build_gpu_bvh`. It produced 4,098 twelve-float baked source records, one scale context, 32,767 twelve-float BVH nodes and 45,091 triangle indices. The source-record, node and index SHA-256 prefixes were `0bfa837329d6`, `496ffd0a8209` and `3af259c03be5`. This particular packet selected the base forward program; the optional opaque PBR, region and directional composers were inactive. Its complete UTF-8 shader was 78,476 bytes (`08e8f87ec00d259bfd84ac4b4fd6cae9308e83b471ef7ab3c40b158394e6a8ff`).

To continue at that boundary, preserve the complete selected program's `main` and its caller-owned state. The production forward pass selects a baked root with the original ray ID and seed. In ordinary exterior segments it samples from both ends at a spacing derived from `uVolumeStepMeters`, applies the position-dependent Beer transmission, medium scattering and step size, then applies phase coherence and direct-band integer quantization before the additive voxel write. Scale contexts have their own wave/near-field path; hit emission is deposited separately. The optional directional observer instead integrates segment throughput over clipped voxel lengths and cannot supply those counts. T5 CPU focal-plane deposition and native wave-grid sampling likewise return other products. The still worker accumulates across batches until a field clear; live can start a fresh field for a sweep. Preserve the pump seed, batch offsets, and the worker's shutter and field-clear boundaries.

Turing's existing GLSL-to-AST reader accepted that exact source without source shortfalls when given the unsigned one-channel three-dimensional sampler types. Its separate GLSL interface reflector refused the `TriGeom` SSBO member at source line 123. The reflection check alone does not establish a refusal of the compiler's public lowering route. The required CPU product is an AArch64 LLVM row for the selected whole forward program, bound to the same source records, material/geometry state, counters and retained R32UI images. The inspected ARM64 Spectral extension exposes no such Studio field row. Producing it requires the normal Turing compiler and a matching product ABI, followed by a CPU run measuring the actual field after the initial forward batch and after the next pump. Rebuilding the existing T5 extension alone would repeat the previous product.

To include the idle mail role, supply `--mail-turing PATH` to the generator, pointing to the checkout containing `examples/meowdoku/deploy/mail_service.py`. Under the stage create `mail/config.json` containing:

```json
{"domain":"isolated.invalid","listen_host":"127.0.0.1","provider_host":null,"credential_file":null}
```

The generated command has `--no-receiver` and no mail-table port. It creates a private database and queue. The installed A1 application checkout used on 2026-11-29 lacked this entry point. The isolated acceptance used the home Meowdoku Python package from Turing `24be64dfb75ee1fe8eb7c87ab0a64a2a90d90eb9`.

## Router, relay and training dependencies

The two router roles use Nodus' standalone C++17 `udp_router` target in `tools/udp_router/CMakeLists.txt`. Relay and link broker both connect to its local TCP control socket. Isolated acceptance requires a private router bound to `127.0.0.1`, unused control and UDP ports, and a fresh local database and broker state. Set `--router /path/to/udp_router` for both loopback router processes plus their consumers. Select `--routed` for the relay and broker when an isolated control listener already exists (including an SSH forward). Default profile output omits these roles. Relative to the base port, +4 and +5 are router/radio TCP control, +6 is broker UDP, and +7 through +9 are relay UDP. Select a disjoint block for concurrent profiles.

Create `$STAGE/relay/config.json` under the private root. For the default port block its contents are `{"host":"127.0.0.1","router":"127.0.0.1:38664","first_port":38667,"last_port":38669}`. Adjust these values together when choosing another base. Use the normal key creator once for the isolated broker:

```sh
umask 077
PYTHONPATH="$TURING/examples" "$PYTHON" -c 'from pathlib import Path; import sys; from meowdoku import link_tickets; link_tickets.create_key(Path(sys.argv[1]) / "broker/secrets")' "$STAGE"
```

Set `NODUS_UDP_ROUTER` to the verified executable for the existing relay regression suite or use its default Nodus build path. The real A1 consumers can be exercised using a loopback reverse SSH forward of router TCP control: the retained home router owns the UDP sockets and the A1 services own the private account database and broker key. This arrangement passed a relay round trip with exact bytes and authenticated peer introductions verified by both home clients. The subsequent all-Oracle proof used the ARM64 product described below.

At Nodus `2e14f0972453a683227fda882cdd65e92dd9b45e`, upstream had no release or Actions artifacts. There was no installed ARM64 router on the inspected A1 paths. The standalone project implements POSIX sockets but links `ws2_32` unconditionally. Nodus `c40921977457884762419bf1a6499c1257eb3adf` guards that library by platform. The following normal commands built the A1 release in one CPU slot:

```sh
cmake -S tools/udp_router -B build-router -DCMAKE_BUILD_TYPE=Release
cmake --build build-router --config Release --target udp_router
```

For a single-config Linux generator, package `build-router/udp_router` as an AArch64 Linux executable. The standalone project provides no install or package rule. The A1 Release product had SHA-256 `1bd2dc50f9475756bba32d7846dd33b7bf285494af22b6ee9bfc4a85a27e941e` and linked libstdc++, libgcc_s, libc and libm. In a loopback-only A1 namespace, this ARM64 socket owner served an exact relay round trip and two authenticated broker introductions. The two focused suites passed all nine tests on A1.

The training driver calls `compile_row_product_graph` and needs the intended history and training canvas. The actual messenger additionally needs its messaging canvas and matching rows. The isolated blank-console proof covers the mirror infrastructure. The training roles were stopped in the home supervisor inventory on 2026-11-29.

## Saved service canvases

For the four actual home messenger contracts, stage only the static 1,476-byte `turing/build/meowdoku/canvas/messenger.canvas` at `$STAGE/canvas-products/messenger.canvas`. Its SHA-256 is `a91fa0da1b6289b3e4cbdc4b1afe983c25d7dd90a9c38cc5895bcbca6ade7b8f`. Add `--messenger-host /srv/svc/nodus-native/66dcbb5a/frontend_shell` to the profile command. For this selection run the profile with a supervisor that supports `nodus.native` (verified from Turing `24be64df`). In its dry run the console command must start with the frontend executable and contain `--offscreen`. Both installed A1 supervisors examined before promotion incorrectly prefixed this ELF with Python and omitted `--offscreen`.

Use a new Linux network namespace with only the loopback interface up for acceptance, because the saved file retains its original four ports. The actual native A1 frontend acquired `gui.proof` (47611), `studio.product` (47613), `cron` (47615) and `userlist` (47617) from these exact bytes. Each port accepted a connection; its authenticated local mirror returned HTTP 200 with a 13,110-byte PNG. The home process likewise listened on these four ports; its instance declaration additionally names mail, which is absent from this saved graph. The profile attaches no compile host, cron performers, service accounts, live credentials, or exec-row declarations.

The 489-byte home `training.canvas` (SHA-256 `c8306b5ede0b0f4796f75135ee454302cc4851d654e70e6bbe86b53e63ae2837`) names `imported.tensor_network_row.c` with five inputs and one prediction output. A1's native graph definition failed on that plugin row. Home retains a Windows C backend `product-c/backend/tensor_network_row.dll` and the registered tool wrapper `module-library/bin/imported_tensor_network_row_c.dll`. No matching ARM64 backend/wrapper was found. The normal training entry also binds the product to its dataset hash and requires its saved canvas and weight checkpoint together on resume. The private-console acceptance distributes none of the history, weights, account databases or credentials and starts no training job.

### Home and staged role inventory

The full private `native-instances.json` contains ten entries, all with `autostart=false`. The following receipts come from isolated runs of the named roles. The service identities, production queues and delivery endpoints remain owner-controlled.

| Home roles | Staged Oracle evidence |
| --- | --- |
| `meowdoku-a`, `meowdoku-dev` | Separate state directories and loopback entrypoints for the two game sites. The staged release pairs the law and ABI and includes the canonical graph/predictor dependency. |
| `nodus-messenger`, `nodus-ui-mirror` | Native frontend acquired the four ports in the actual messenger canvas; the attached mirror returned a PNG. The declared home mail port is absent from those canvas bytes. |
| `task-worker`, `mail` | The private worker starts against an empty queue. Mail starts with the staged application entry, a private database, no receiver and no provider. |
| `udp-router`, `udp-router-radio` | Both generated ARM64 commands ran concurrently in one isolated loopback namespace on control ports 38664 and 38665. Each returned READY and OPENED. Each reported a BATCH carrying its own named UDP datagram. Radio traffic against a real station was outside this check. |
| `relay`, `link-broker` | Real A1-controlled sockets passed the relay round trip and authenticated two-peer introductions using disposable accounts and a private broker key. |
| `nodus-training`, `nodus-training-ui-mirror` | Both home declarations have autostart disabled. Their A1 equivalents have no staged training host to attach to. The home mirror attaches to the training console on 47616 and serves its own HTTP port 47620. |

### Reproducing the inference row for the training host

The saved training canvas uses the ordinary two-layer **inference** product. Five float64 input buffers carry features (2×6), input weights (6×4), hidden bias (2×4), output weights (4×3) and output bias (2×3). The prediction buffer is 2×3. The trained weights are data supplied to that ABI. The private startup test requires the loadable plug-in and saved canvas; it does not require real account credentials.

Home's `product-c/backend/tensor_network_row.dll` has SHA-256 `524f26c354efe782a2a7e53d24447089751becc09fb452b2a7848028e4b980b5`. Its registered `module-library/bin/imported_tensor_network_row_c.dll` has SHA-256 `3af2e020f9671b34ec6d64212c44a98afbdd10b92713787f526535544ec47be9`. The package's ROOT and source are absolute Windows paths. The retained generated C++ wrapper loads the absolute backend DLL only under `_WIN32`. The generated wrapper and backend must be produced for Linux together. The inspected Oracle source at Nodus `32c0891c6dfc09c6492418d74a4f378b75a2098e` includes the POSIX importer (`dlopen`, `dlsym`, `dlclose`); its paired `build-ports` directory has `libnodus_headless.so`, `libnodus_tensor_core.so` and `libcanvas_tables.so`. No matching ARM64 row package, backend or wrapper was found in the inspected service roots or readable temporary and optional product directories.

The normal producer is Nodus `tools/compile_tensor_network_row.py`. Its `request` selects `examples/tensor_network_row.py:tensor_network_row`, the shaped program ABI and the C backend. Under a separately scheduled build, the upstream isolated proof is `python -m tools.prove_tensor_network_row PRIVATE_OUTPUT --turing-root TURING_SOURCE --native-nodus-root MATCHING_NODUS_SOURCE` from the Nodus root with the paired native libraries selected. It uses `compile_row_product_graph`, compiles the backend, adopts its buffer manifest, generates and loads the native wrapper, and compares a synthetic inference against eager AbstractTensor. Linux end-to-end execution of this producer is pending; retain its actual product manifest, adoption receipt, native backend and complete module library together. A future start-only check can load that package and inspect the saved graph without starting the trainer.

The home supervisor's entry `tools/train_aapl_continuous.py` always invokes `compile_row_product_graph` before restoring the canvas. It opens a qualification run, checks the history digest and requires both canvas and weights when resuming. Starting that entry to inspect the row would compile and begin a real training run. The mirror depends on the trainer's authenticated console; the messenger mirror receipt proves the ARM64 mirror mechanism only.

