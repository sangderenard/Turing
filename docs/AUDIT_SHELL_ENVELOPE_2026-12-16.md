# Audit: the desktop shell does the graph's work

Date: 2026-12-16. Scope: `src/compiler/machine_desktop_runtime/` (about 33,000 lines) at Turing `cc67f4505`,
plus the nodus headless interface it embeds (`nodus/include/nodus_headless_abi.h`, nodus `286c6a6`).
Read-only audit. No code was changed.

## The rule this audit checks

The shell is a shell: universal, the same for any graph. The graph (nodus canvases, tables, rows) does all
the work. The graph may talk to the shell, but nothing outside the graph does work, and tables, rows and
canvases never drive nodus. Nodus runs them, never the reverse.

## Verdict

The rule is broken everywhere, in five different ways:

1. **A row steps nodus.** The Phong worker row runs the renderer, and the renderer steps the house root
   graph from inside that row (details in section 1). This is the inversion the rule forbids outright.
2. **The clock is used as a remote call.** About 25 host functions publish a request, then step a graph
   repeatedly until the answer appears. Several of them run every frame.
3. **The host injects step dt into the graph, repeatedly.** Each 1/120 s sub-tick steps the root graph
   twice with the full dt, and input events, rendering and captures add more steps on top.
4. **Rows call back into host code.** The host stores `std::function` callbacks in board structs, and rows
   call them mid-tick to do walking, drawing, still capture, popups and culling.
5. **The simulations live in the shell.** Walking and collision, irrigation hydraulics, house power, pond
   terrain, weather, excavation, slime particles, light thermals, inventory and lighting policy are all
   shell C++. In many cases the laws already exist graph-side in `nogodsnomasters/engine_toy`.

Only about 7% of the runtime is what a universal shell would contain.

## Size by category (approximate; reviewers' line counts, rounded)

| Category | Lines | Share | What it is |
|---|---|---|---|
| DOMAIN | ~12,400 | ~37% | Simulation and game logic done in the shell |
| BESPOKE | ~6,400 | ~19% | Shell code that knows machines by name, schema, chip id, IP |
| VERIFY | ~6,400 | ~19% | Verification and receipt code compiled into the shell binary |
| GRAPH_SIDE + CLOSURE | ~2,100 | ~6% | Rows defined in the shell, mostly facades over shell code |
| ENVELOPE | ~2,500 | ~7% | Legitimately generic: window, GL, FBOs, draw execution, ports |
| CLOCK_RPC call sites | ~600 | ~2% | Small in lines, but on the hottest paths |

Categories overlap at the edges. Treat the shares as orders of magnitude.

## 1. Re-entrancy: a row steps its own ancestor graph

Verified by reading the code; not yet observed at runtime.

- `PhongShaderJob` (`studio_property_view.cpp:3040`) is an `ITool`. It is registered as GPU work row
  `nodus.volunteer.work.nodus.studio.phong.opengl.<n>` in the compute rack canvas
  (`studio_map_machine.cpp:2410-2423`). That rack canvas is nested inside the house (`add_canvas(parent,…)`, 2441).
- Its `execute_stack` (3079) calls `run`, which calls `renderer_->draw(...)` (3194). `draw` defaults to
  `filter_view = true`, so it calls `update_view` → `ViewRack::update`.
- `ViewRack::update` calls `nodus_headless_step(c.root, 1/120)` up to 24 times
  (`studio_view_rack.cpp:1129-1131`). `c.root` is the house root (`studio_view_rack.cpp:849`,
  `studio_map_machine.cpp:6797`).
- The same draw also reaches `ViewRack::shadow_casters`, which steps root up to 24 more times
  (`studio_view_rack.cpp:1168-1171`).
- On a still capture the row calls `renderer_->hdr`. That reaches `camera->capture`, `run_hdr` / `hdr_frame`
  and `map_machine->idle(1/120)`, and all three step root.

Net effect: a row inside a nested canvas advances the whole house, including the canvas it is part of.
While this runs, the main thread sits in `submit_phong`'s step loop on the rack canvas, so the two are
held in lockstep only by the shared `access` mutex.

Related inversions that touch host state or the nodus ABI mid-tick without stepping:
- **Phong board** (`studio_map_machine.cpp:914-926`): `board->draw` / `board->resolve` closures. The draw
  closure blocks the stepping thread on a condition variable until the window thread draws
  (`studio_property_view.cpp:1771-1812`, which also spawns a `std::jthread` per frame).
- **WalkCollideTool** (564-636): runs the shell's `WalkWorld` physics. Through `run_resident` (7028) it
  writes MapState table fields mid-tick.
- **AvatarProjector** (638), **GameEventTool sink** (962, 7381) and **TerrainGeometryTool** (1011): write
  host state, or apply host policy.
- **HdrCircuit::capture_tick** (1822-1971): calls host still-job callbacks.
- **Slime core row** (3583): reads a root-graph table field while the rack ticks.
- **ViewRack `BoardRow` lambdas** (`studio_view_rack.cpp:120-176, 536-731`):
  - do culling, occlusion, importance sorting and tile scheduling;
  - call `camera_field` → `nodus_headless_module_object_field` on the canvas being stepped;
  - run a host-held Python ray tracer, with a 60 s spin, inside the filter row (186-245);
  - the filter table is Free mode, so these lambdas run on worker threads and share `Circuit` state with
    the host.
- **VideoMatrix `Switch`** and **Blueprint `Publisher`/`Receiver`** rows (`studio_blueprint_machine.cpp:218-270, 588-764`):
  write host members and do file I/O inside the tick.

## 2. Host-injected step dt

This section is about one thing only: the `dt` argument the shell passes to `nodus_headless_step`. It is
not local time (each room's own clock) and not game time. Neither of those is a simulation dt,
and nothing here measures them. The defect is that the shell steps the graph at all. Counting how much dt
it injects only shows the scale.

The frame loop (`studio_property_view.cpp:11727-11765`) runs a fixed 1/120 s accumulator, up to 12 sub-ticks
per frame. In every sub-tick:

- `scene.move_doors(dt)` → `MapMachine::walk(doors)` → `nodus_headless_step(root, dt)`
  (`studio_map_machine.cpp:7480`). This step also carries host pumps: slime, curtains, tones, sheet
  motion, learning, `simulation_dt` writes.
- Then either `scene.walk(dt, …)` → `MapMachine::walk(walk)` → `nodus_headless_step(root, dt)` again,
  or `map_machine->idle(dt)` → `nodus_headless_step(root, dt)` (7752).

So the shell injects at least **2 × dt per 1/120 s sub-tick**. On top of that, these inject more:
- every mouse-motion or pad-look event: `look` → `walk` → step(root, 1/120);
- `use`, `stop`, `reset`, `place`: the same;
- a room crossing: `traverse`, `studio_map_machine.cpp:8117`;
- an AI walk: `submit_ai_walk`, up to 4 × 1/120;
- the AI-receiver path: up to 4 × 1/120;
- light and console controls;
- every rendered frame: `ViewRack::update` (24), `shadow_casters` (24), `send_video` (24) and `run_phong` (24),
  each at 1/120. That is up to 96 extra injected steps per rendered frame in the worst case;
- a still capture: one root step per exposure tile per light group (`ViewRack::capture`, 1250-1276);
- at load: `BlueprintMachine::boot` steps root up to 2000 times at 1/120.

The shell also steps or feeds dt to these outside root:
- Side graphs stepped on their own: `game_io_graph`, `pond_wire`, `pond_clock_wire`, `edit_machine`, and
  the coax RestRoute canvas.
- `panel_order.graph` is a child of root but is stepped independently too, so it is stepped twice.
- `TerrainClock` (`studio_terrain.h:11-20`).
- `HousePower` (`studio_house_power.cpp`) runs its own 0.25 s chunks and an Engine Sim child process.
- `Irrigation` runs fixed 0.25 s substeps.
- Light boards take dt from a host-written `simulation_dt` field instead of the tick
  (`studio_map_machine.cpp:1637`).

Each of these is the host deciding when graph content runs, or handing it a step size. Under the
owner's rule, nodus is never driven by its content or by the shell. Nodus schedules every table itself.

## 3. Clock used as a remote call (CLOCK_RPC)

The pattern is always the same: publish a request, then loop `nodus_headless_step` until a reply
appears, then read it. `nodus_headless_step` is a full tick plus a wait for the thread manager
(`nodus/src/headless/nodus_headless_abi.cpp:2258`). In the nodus source this is described as an
"observation boundary" for tests and Python callers, not a frame clock.

| Function | File:line | Graph | dt | Steps | When |
|---|---|---|---|---|---|
| `ViewRack::update` | view_rack 1085-1131 | root | 1/120 | ≤24 | every frame the view changes; also from the Phong row |
| `ViewRack::shadow_casters` | view_rack 1156-1181 | root | 1/120 | ≤24 (45 s for stills) | every frame with shadow views |
| `ViewRack::select_camera_head` | view_rack 1215-1232 | root | 1/120 | ≤16 | input |
| `ViewRack::capture` | view_rack 1250-1276 | root | 1/120 | 1 per tile | still capture |
| `MapMachine::run_phong` | map 7536 | root or board | 1/120 | ≤24 | every frame on the `board` route |
| `MapMachine::resolve_phong` | map 7600 | board | 1/120 | ≤24 | exposure resolve |
| `ComputeRack::submit_phong` | map 2286-2319 | rack canvas | 0 | spin, 1 ms sleep, ≤45 s | every frame on the default `library` route, blocking |
| `ComputeRack::service_images` | map 2321-2361 | rack canvas | 0 | 2 | every frame |
| `ComputeRack::hdr_frame` | map 2800-2829 | root | 1/120 | ≤16 | HDR request |
| `BlueprintMachine::send_video` | blueprint 911-921 | root | 1/120 | ≤24 | every frame the wall projector exists |
| `BlueprintMachine::control` | blueprint 923-927 | root | 1/120 | 1 | input |
| `BlueprintMachine::boot` | blueprint 787-866 | root | 1/120 | ≤2000 | load |
| `exchange_signal` | map 1079-1095 | game_io / pond side graphs | 1/120 | ≤4 | every input event, pond, popups |
| `RestRouteService::query` | map 1428-1441 | coax canvas | 1/120 | ≤24 | REST reads, image spool |
| `socket_card_outputs` | map 5816-5835 | root | 0 | 1 per call | weather 4 per 0.25 s, pond up to 4 per 0.125 s, terrain 2-4 per soil tick |
| `pond_clock_hz` | map 5850-5870 | pond_clock_wire | 1/120 | 4 | about 8 Hz |
| `stock_command` | map 4378-4389 | panel_order.graph | 0 | 1 | per frame via learning and programmer, plus every fabricator terminal command |
| `exchange_edit_work` | map 5078-5160 | edit_machine | 0 | 1 | per soil edit and excavation |
| `set_rack_table_mode` | map 6033 | root | 0 | 1 | input; the host also rewrites exec modes |
| `slime_control` | map 3661-3673 | root | 0 | 1 | input |
| `light_control` / `light_panel_control` | map 7763-7819 | root | 1/120 | 1, ≤24, ≤12 | input |
| `console_action` / `console_panel_input` | map 8021-8040 | root | 1/120 | 1 | input |
| `submit_ai_walk` | map 7352-7376 | root | 1/120 | ≤4 | per frame |
| `dimmer_control` / `tone_control` | map 5872-5928 | root | 0 | 1 | input; also toggles a table out of Free mode and back |
| `printer_wifi_exchange` | map 6328-6480 | root | 0 | ≤6 | input |
| `machine_shell decode` | machine_shell 415-434 | bench | 1/60 | every 2 ms, ≤30 s | load, file drop |
| `normalize_still` | view 489-615 | filesystem | — | polls a file, ≤60 s | still capture |

## 4. The host rewires the graph from table state

Topology changes driven by gameplay happen in the shell, not as graph operations:
- `refresh_socketed_boards` (`studio_map_machine.cpp:5737-5803`) rebinds rows twice per frame.
- `use_inventory_part` (5026-5068) adds and removes FIFO edges for cables.
- `printer_wifi_*` swaps rows and removes edges.
- Curtain cards unplug edges.
- `VideoMatrix::seat_*_dvi`, `attach_tv` and `attach_vcr` add and remove edges at runtime.
- `RackPage` and `HouseClockPage` rewrite exec modes and skip counts.

nodus already has a mechanism for a graph to change itself: hook ports (`nodus/include/canvas_hook.h`),
which support PushRow, SetRowState, ModuleAction and AddEdge. Topology changes should go through that,
driven by rows.

## 5. Domain work in the shell, and where it should live

| Domain | Shell location | Graph-side material that already exists (`nogodsnomasters/engine_toy`) |
|---|---|---|
| Walk controller and collision | scene 4894-5172 (`WalkWorld`), fallback sim 1508 | `house_walk.py` (surfaces, doors, boxes, step 0.046), `house_resident.py` (walk_collide PCB). The motion itself is missing |
| Doors and curtains | scene 57-108, 1555-1601; map 7115-7274 | `house_walk.py` door data, `curtain_parts.py` |
| Irrigation hydraulics | scene 3040-3250 | `garden_services.py`, `soil_profile_rows.py` (ratings only). The simulation is missing |
| Pond terrain cellular automaton | scene 3704-4135 | `excavation_water.py` (balance and collapse laws), `pond_rows.py` |
| Weather and sun | scene 3305-3366 | `weather_rows.py` |
| Excavation | scene 3525-3704, 4136-4180 | `house_excavation.py`, `house_terrain.py` |
| Wall press / construction | scene 4181-4726 (spawns a build worker process) | `house_terrain.py` (`surface_heave`) |
| House power | `studio_house_power.cpp` (all of it) | `house_electrical.py`, `power_room_*` |
| Slime particles | map 3155-3526, `studio_slime_particles.h` | `slime_chip.py` |
| Light thermals and servo | map 1529-1797 | light board firmware (called per cell from shell loops) |
| Lighting and shadow policy | view 1427-1552, 1933-1958, 2105-2117 | none yet |
| Inventory, pickup, placement | map 251-562, 4702-5450; scene 1800-2892 | `house_inventory.py` (listing only) |
| Map console, occupants | map 669-794, 7928-8019 | none yet |
| Machine UI pages (11 of them) | view 4605-6750 | none yet; would become graph-rendered surfaces |
| Input semantics (about 25 keys, gamepad remaps, popups) | view 11197-11700 | game_io graph exists but can only veto events |

## 6. What the universal shell keeps

These pieces are already generic and would stay:
- **Window and context:** SDL, the GL context and swap (`machine_shell.cpp` `Window`, 1747-1756).
- **GPU service:**
  - `Program`, FBO / MSAA / readback (`studio_property_view.cpp` 407-478, 2005-2041, 3431-3447);
  - executing indirect draw lists (`draw_materials` 1984-2001, `shadow_pass` 1379-1409);
  - fence-synced video slots and blits (`poll_video` / `present_video` 2939-3022).
- **Port plumbing:** `nodus_headless_canvas_port_publish` / `_consume`, the `field_of` / `read_setting`
  helpers (machine_shell 210-288), `VideoMatrix::select` (a good pattern).
- **One fixed step per frame:** `machine_shell.cpp` `step_bench` 336-357 is the right shape.
- **Audio paced by graph output ports:** machine_shell 1809-1823.
- **Generic chrome:** `PageSurface` (view 4563-4603), and the canvas inspector in `HouseClockPage`,
  minus the parts that write graph config.

The shell is missing three generic pieces:
1. A raw-input port: SDL events forwarded unchanged.
2. A "present the frame the graph produced" path that runs without a round trip.
3. A generic package loader in place of the ~150 hard-coded record keys in the `Scene` constructor.

## 7. A gap in nodus

The headless interface only offers a blocking step. `nodus_headless_step` always calls
`gp_canvas_wait_for_thread_manager`. The interactive nodus editor uses the asynchronous `gp_canvas_step`
underneath, but headless hosts can't reach it. A shell built on the headless interface therefore has no
way to start a tick and keep presenting. That is part of why everything ended up hand-pumped.

Needed: a non-blocking begin-tick call plus a completion poll, or a nodus-owned free-running clock that
the shell only observes.

## Fix plan

Ordered so each phase is measurable and leaves the house working.

### Phase 0: make the violations visible and stop new ones
1. **nodus, re-entrancy guard:** `nodus_headless_step` refuses, loudly, when called from a thread-manager
   worker thread, or while any canvas in the same tree is mid-tick. Section 1 then fails fast instead of
   silently re-ticking the house.
2. **Shell, step counter:** count root steps and world seconds advanced per frame, and show them next to
   FPS. The target is exactly 1 step and world dt = wall dt.
3. **nodus:** add the non-blocking step described in section 7.

### Phase 1: one clock
4. Remove `nodus_headless_step` from `MapMachine::walk` for every op except a single per-frame clock call.
   Walk, look, use and stop become port publishes, consumed on that one step. Delete the duplicate
   `idle` step. The world now runs at wall speed.
5. Fold the side graphs into root as nested canvases on the same clock: `game_io_graph`, `pond_wire`,
   `pond_clock_wire`, `edit_machine` and the coax RestRoute canvas. Stop stepping `panel_order.graph`
   separately.
6. Light boards use the tick's dt, not `simulation_dt`.

### Phase 2: replace every CLOCK_RPC with ports
7. For every row of the table in section 3: publish now, read the reply on a later frame. Specific changes:
   - The renderer consumes the latest published camera plan and caster masks instead of asking for them.
   - `submit_phong` publishes and returns. The shell presents whichever video slot has a signalled fence.
     This also restores the double-buffered pipeline that was built but bypassed.
   - `send_video` becomes a frame port read on the normal step.
   - `machine_shell decode` replies asynchronously.
8. Delete the `board` Phong route (`run_phong`, `invoke_phong`) entirely. The `library` route covers it.

### Phase 3: remove closures; rows stop calling host code
9. `PhongShaderJob` executes a draw packet (draw lists, light records, shadow views) produced by the
   graph. It never calls `Renderer::draw` and never reaches `ViewRack::update`. This removes the
   re-entrancy in section 1.
10. Remove `board->draw` / `board->resolve`, the `WalkCollideTool` resident/controller lambdas,
    `AvatarProjector`, the `GameEventTool` sink, the `HdrCircuit` still callbacks, the `BoardRow` lambdas,
    and the `VideoMatrix` / Blueprint rows that write host members. Each becomes a row with its own table
    state plus an output port.
11. Topology changes go through hook ports (section 4), requested by rows, not done by the shell.

### Phase 4: move the domain into the graph
12. In order of per-frame cost and existing graph-side support:
    1. walk controller (the laws and data exist);
    2. weather / pond / terrain / excavation (the laws exist);
    3. lighting and shadow policy;
    4. house power;
    5. irrigation;
    6. slime;
    7. inventory and placement;
    8. map console;
    9. machine UI pages, as graph-rendered surfaces.

### Phase 5: make the shell generic
13. Generic package loader. Table-class schemas and machine names leave the shell.
14. The renderer becomes a generic GPU service. Studio-specific uniforms (`uPhongDigits`, `uMonitor*`,
    `uRoster*`, `uLabTv*`, `uBlueprint*`) come from a graph-supplied uniform/material table.
15. Raw input port. Keymaps and popup logic move into the graph.
16. Move the ~6,400 lines of verification code into a separate harness binary that drives the shell through
    its ports.

Phases 0 and 1 are small and should bring the biggest immediate gains: speed, and no host-injected
steps. Phase 3, item 9, removes the forbidden inversion. Phases 4-5 are the long migration.

## Open points needing runtime confirmation

- Whether `PhongShaderJob::execute_stack` runs synchronously inside the rack canvas tick or on a separate
  volunteer worker thread. Either way it is a row stepping root; the answer only changes whether it
  deadlocks or races.
- How often `ViewRack::update` takes the stepping branch in practice: it returns early when the pose,
  view and geometry are unchanged.
- Windows `sleep_for(1ms)` resolution under SDL3, which affects `submit_phong`'s latency floor.
- `phong_exposure_peak.comp` has no references in either repo and may be orphaned.

## Addendum: the timing branch, checked against this audit

Checked 2026-12-16 against the branches the timing agent pushed. The Turing work is
`codex/studio-property-walk` at `113890bc9`, which has `cc67f4505` (the audit base) as an ancestor.

- **Step sites.** There are still 47 at the tip.
  - `ViewRack::update` now takes one `nodus_headless_step(root, 1/120)` per changed view
    (`studio_view_rack.cpp:1408`, unconditional) instead of a loop of up to 24.
  - The unchanged-view poll now steps root at 1/120 whenever a shadow request, a shadow reply or guidance
    is outstanding (1355-1357).
  - Fewer steps per frame, but every moving frame now leaks a fixed 1/120 s. It is still reachable from the
    Phong worker row, so the re-entrancy in section 1 remains.
- **The shell grew.** There are about 6,040 more lines across the runtime since the audit base:
  - `studio_property_view.cpp` +2,221;
  - `studio_map_machine.cpp` +1,761;
  - `studio_property_scene.cpp` +1,295;
  - new `studio_route_trace.cpp/.h` +309.
- **Room clocks are not a time-base defect.** Local time is per room: each room's clock passes at its own
  rate, so real time is room-dependent. In the room clock (`studio_map_machine.cpp` ~3749, `tick_clock`),
  `seconds[room] += elapsed * rate(room)`, and `rate()` halves per room of distance from the priority room.
  The `nodus.timing.system_clock` row (`module_library/source/tools/timing_system_clock.cpp`, nodus
  `9bc22d2`) only supplies the reference reading those clocks advance from. The `timing_gate` law
  (`engine_toy/timing_card.py`) consumes a room's seconds. Local time, game time and simulation dt are three
  separate quantities. An earlier version of this addendum lumped them together and called this a defect;
  that was wrong and has been withdrawn.
  - The only finding here is the audit's usual one: the room clock is a row implemented in shell C++
    (`studio_map_machine.cpp`), not a row shipped with the graph.
- **Benchmarks.** The 640×360 numbers (12.74 → 10.47 ms, 8.22 → 8.07 ms) and the 14 → 2 Slime windows came
  from `machine_shell --verify` with `idle(1/120)` plus draw-path root steps. The agent has withdrawn
  them as gameplay evidence, and that is correct.
- **Checkpoint branches.** `nogodsnomasters` `codex/fabricator-rest-machine` and
  `codex/dec16-audit-checkpoint-house-root`, and `speaktome` `codex/dec16-audit-checkpoint-speaktome`, are
  47-53 commits behind their default branches.
  - Diffed against the tips they appear to delete about 22-23k lines.
  - Diffed from their merge bases, the real changes are small: 62/14 and 180/15 lines.
  - Merge them; don't reset onto them.
- **No credential-like strings** in any pushed diff.
