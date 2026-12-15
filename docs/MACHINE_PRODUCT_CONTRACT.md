# Machine product: one origin, every target

Schema `turing.machine-product.v1`. Code: `src/compiler/machine_product.py`.

A machine product is what a machine (one instrument, or a bench or rack of
them) is, written once, with nothing in it that belongs to one target. Every
target (the web page that runs today, the desktop program linked with Nodus,
later SDL on a phone) is built from the origin and from nothing else. A
target adds compiled code and a host; it never adds machine knowledge.

It extends the application product (`application_product.py`,
`turing.application-product.v1`): that record launches one compiled program;
a machine is a network of compiled programs with a presentation, so its origin
names a network, its kinds, its presentation and its IO, and each target is a
`TargetProduct` in the same sense.

Every file is a `ProductFile`: a contained relative path and its SHA-256. An
origin is valid only when every file it names is present with that hash.

## 1. What the origin holds

```
machine-product.json
  schema, identity, label
  frame            samples per packet (every FIFO carries frames of this size)
  network          the KPN
  kinds            {kind: KindContract}
  instances        {placement: kind}
  settings         {"<placement>/<column>": start value, shared column: value}
                   (the setup applied; `dt` and other shared columns unprefixed)
  audio            [{placement, column, channel}]   where each played column plays
  presentation     the AbstractUI page model and its views
  io               what any host must supply
  targets          {name: TargetProduct}   (added by target writers)
```

### 1.1 Network (the KPN is a Nodus canvas)

`network.canvas` is a CANVAS V4 document (Nodus's own save format, written by
`nodus_canvas_kpn`), and it is the bench: a MODULE per machine, a port
(contact) per socket, an EDGE per cable, port to port. A module's contacts
are its sockets, inputs then outputs, in socket-identity order; a socket a
law reads or writes has a float64 contract (a FIFO of frame packets of its
column), one no law models yet (the reference clock) an untyped one, so its
cable is still an edge. Only a ground lead has no port. The C++ host loads
this document into Nodus, and Nodus runs it.

The web target is not Nodus. Its runtime (`machine_web_runtime`) is a
JavaScript prototype that reads the same canvas file for its wiring and
writes the page's patching back into it (`bench_core.canvasWithCables`);
its processes, FIFOs and scheduling are its own code, not Nodus's. That the
two behave alike is a claim to be tested against Nodus running the canvas,
not something the shared file establishes. `network.contacts` maps every
socket to `[module, contact]`, so a host joins a cable it is given at run
time to the same contacts; `network.modules` names each module's placement.

The canvas is the graph description, as the dt system's piece contract has
one (`examples/llvm_dt_system.py`, `dt_graph`'s node tree). Between machines
the graph is the edges. Inside a machine it is its law rows (`turing.law.
<stage key>`), in the order the machine computes a sample.  The web
prototype takes its list of stages from these rows (`bench_core.canvasSteps`)
rather than from a list of its own.

Semantics, the same on every target:

- a packet is `frame` float64 samples of one column, one writer per edge;
- a process runs a frame when every edge it reads holds a packet and every
  edge it writes has room (blocking reads, bounded writes), so results do not
  depend on how processes are placed on threads;
- each hop delays a signal by one frame;
- an input socket may declare `delay_frames` (a tape monitor's return, whose
  playback trails its record): every edge into it starts with that many
  silent packets, on the web and in Nodus. Only such an edge may close a
  loop of machines; a loop without one is refused, by the bench's composer
  and by the web runtime;
- a socket with a `closure` reads its normal partner's column while nothing
  is plugged into it.

A module's Tool row names `engine_toy.<kind>`: the kind's process law
(section 1.2). The web target realizes it as Wasm stages; the desktop target
as a Nodus CPU law row in the same canvas.

### 1.2 Kinds (the laws, target-neutral)

```
KindContract
  stages      [{stage, run: sample|frame|texel, law: ProductFile, batch?}]   dt order
              (a texel stage declares the rows its batch core runs a call)
  parameters  {column: default}
  state       {column: next column}         (x <- x_next after each sample)
  previous    {column: of}                  (column <- of at the previous sample)
  sockets     {socket: {column, flow: in|out, closure?, delay_frames?}}
  lookups     {column: {media, kind, at, grid}}
  media       {name: {kind: image|audio, sets, start?: ProductFile}}
  audio       [column]                      (the columns it plays; where: the origin's audio)
  displays    [{column, setting}]           (what a host shows moving)
  meters      [{column, zero, sweep_deg}]   (needles)
  screen      {samples, grid, span, landing, clock, draw: {target: ProductFile}}?
              (texel stages; `draw` is the screen's host module per target)
  power       the setting that starts and stops the process
```

`law` files hold each stage's equations exactly (SymPy `srepr`, one
`Eq(lhs, rhs)` list). They are the origin of every compiled form: a target
compiles from these files, and a compiled stage is cached under the digest of
its law file and its compiler revision. Nothing compiles from a module's
source text.

The process law of a kind is its `sample` and `frame` stages in dt order;
`texel` stages belong to the screen and run where the screen is drawn.

One frame of a process, the same on every target (the web's reference is
`machine_web_runtime/bench_core.js` `Process.frame`):

1. for each sample k of the frame:
   a. every input column a cable brings takes packet[k];
   b. every lookup column takes its medium's value at the `at` columns as they
      stand (the previous sample's values);
   c. the `sample` stages run in dt order, each reading what the stages
      before it wrote this sample; a `x_next` output also sets `x`;
   d. every `previous` column takes its `of` column;
2. the `frame` stages run in dt order over the frame's kept columns
   (stateless, `frame` rows a call);
3. the output packets are the output sockets' columns over the frame.

### 1.3 Presentation (AbstractUI)

The presentation is the control graph of the spectral-analyzer document
work (`spectral-analyzer/controls.py`, `camera_software/control_layout.py`),
which a machine already is: every placement is an owner (an OBJECT) with
the five peer axes, filled from the origin, never authored twice:

| axis | from |
|---|---|
| controls | the placement's knobs and switches (`settings`, regions `knob`/`pointer`) |
| actions | AbstractUI action edges (adjust, select, patch, load, power) |
| shaders | the kind's `screen.draw` and its meters' needles |
| inputs / outputs | the kind's `sockets`: the canvas's FIFO endpoints |

and every region is both a rectangle drawn and its click route
(`ControlLayoutDesign.route_at`), so what is drawn and what owns an event
cannot drift apart.

`presentation.model` is the AbstractUI machine-page model
(`abstract_ui_machine_page`): instances, settings, cables, action edges.
`presentation.views` are the machine's photographs, each `{name, image,
regions}`: a picture taken square-on by the Studio camera and the region map
the same render returned (every control, pointer, label area, socket, readout,
meter, screen and drive in the picture's pixels, with the way each faces).
A view is target-neutral: the web lowers it to HTML over the picture; a GL
host draws the picture as a texture and the regions as hit areas and overlays.

**The zoom.** While a control is in use (dragged, its turn pad open, hovered
or focused) both hosts show a small live copy of its view tucked into the
bottom corner away from it (a quarter of the width, at most 280 points), framed on the control and the shaders that name or show
its state (its label, its switch pointer), with a margin of 0.8 of that box.
The copy is the same projection at the zoom's scale: the web page projects
each view twice and `present()` paints both; the shell calls `draw_view` with
the zoom's fit, clipped to the panel. It stays 1.2 s after the control is
let go. Its picture is the view's photograph (a copy blit), so it is no
sharper than that photograph. A sharper picture is a Studio crop of the same
camera at a higher sensor scale: the headless Phong render's `sensor_window`
at an integer upscale, stored as patches in the
`turing.studio-phong-animation-regions.v1` form the incandescent meter's
keys use (`examples/meowdoku/studio_phong_bake.py`), one patch per control
group, so a zoom tier composites exactly as the meter's keyed patches do.
That tier is not baked yet.

### 1.4 IO (what a host must supply)

Requests in `shell_io` vocabulary (`ShellIOCapability`), each with the
attributes a host needs:

| capability | attributes | from |
|---|---|---|
| `pointer`, `keyboard` | | every page |
| `display_double_buffer` | the views' sizes | the views |
| `files` | one input file port per medium: `{placement, media, kind}` | kinds' media |
| `audio_output` | `{channels: [{column, channel}], rate: host, frame}` | kinds' audio |

Audio is paced by the device: a host plays one frame per frame the device
takes, and that pace propagates back through the network's bounded FIFOs.
Without a running device the speakers run on the host's clock.

## 2. Targets

A target writer reads an origin, writes its realization beside it, and adds
one `targets` entry. It may not read the machine's Python.

### 2.1 `web`

`execution.kind = "machine-web-runtime"`: `index.html` (the AbstractUI page
over the views), the runtime modules (`bench_core.js` process network,
`bench_host.js` workers, `bench_worker.js`, `bench_page.js`, `bench_audio.js`
worklet, the screen's draw), and `bench.json`, the runtime manifest: the
origin's network and kinds with each stage's compiled Wasm (`stages/`). Host:
workers as threads, MessageChannels as FIFOs across them, an audio worklet as
the device.

### 2.2 `desktop`

`execution.kind = "machine-desktop-host"`: one native program. It links the
Nodus engine statically (`canvas_tables_static`, `nodus_runtime`,
`NODUS_HEADLESS_STATIC`: the image `frontend_shell` is), so the canvas runs in
the program's own process and no Nodus instance is started. The program:

- registers each machine kind's rows before it loads the canvas: the kind's
  table class and machine table are printed by
  `tools/build_machine_table.py` (`nodus.table-class.v1`,
  `nodus.machine-table.v1`), each stage a CPU law row
  (`cpu_fabric_dispatch_tool.h`, `nodus.cpu-law-row.v1` written by
  `tools/build_law_nodus_row.py`) compiled from the origin's law files;
- loads the origin's canvas through `nodus_headless_load_file`; rows found in
  the file bind to the programs registered under their ids;
- turns a setting by writing its field in the machine's table object
  (`nodus_headless_module_object_field`, every value of the field), not
  through the canvas;
- reads audio channels, screen landings and displays from the bench canvas's
  output canvas ports;
- presents the views with SDL (owner, 2026-12-10: SDL and the region maps,
  no browser or server): the photographs, their regions the hit areas; and
  plays `audio_output` on an SDL audio device. Readouts, needles and lamps
  are not drawn by the host: they are laws choosing baked Phong exposures
  (the texture contract, designed separately).

**Pacing: the dt system through Nodus (owner, 2026-12-10).** A law is paired
with a dt state, and the dt state sets the window it runs ahead. A greedy
KPN left alone runs every process as far ahead of real time as its FIFOs
allow. The native side is designed against a dt-system feature of Nodus
that is assumed to exist (a parallel thread is compiling the parametric dt
system now): each process's stages are laws registered with the dt system,
their state columns are its parameters (it saves and restores them), and
its window bounds how far a process runs ahead of the sinks. The machine
product supplies what that needs and nothing more: per stage, its law, its
state pairs, its parameters and its run (`sample`, `frame`, `texel`); per
process, the `frame` it advances by; per edge, the packet. It does not
choose a window or write a scheduler.

The web keeps its own JavaScript FIFOs (`machine_web_runtime`: bounded
MessageChannel credits, paced by the audio device) until the dt system
offers a generic WebAssembly form; then the web target moves onto it and
this section applies to both.

Until then, the law-row mapping below is the substrate the dt system
drives on the native side.

A machine is one stateful Nodus table (`nodus/include/table_object.h`,
owner 2026-12-10). The table's representative class is the machine's columns,
printed by Turing; the table holds one object of it, and every row of the
table reads and writes that object's fields by name. The state is the
table's, not a row's, so any row can be replaced while the machine keeps its
state. The table runs on a thread of its own (exec mode Free), as every
machine has a worker of its own on the web. Its rows, in order
(`nodus/tests/machine_table_test.cpp` runs them):

| rows | what they do |
|---|---|
| one Input row per input socket | the cable's packet onto the stack, in socket order |
| feed write (`law_feed_write`, object mode) | each packet into its field |
| feed previous (`law_feed_previous`) | each previous-sample field from its `of` field, carrying the last value in the field's extra element |
| one CPU law row per `sample` stage | in the kind's order, `steps` = `frame`, `batch` = 1, on the fields; its state pairs carried in the object between packets |
| one CPU law row per `frame` stage | after the sample stages, in the kind's order, `steps` = 1, `batch` = `frame` |
| feed read (`law_feed_read`, object mode) | each output's field as a packet, the first output on top |
| one Output row per output | output sockets, then the screen's landing columns, each its own port |

The class (`build_machine_table.py`'s docstring has the rules): every column
once; per-sample columns hold `frame` values, previous-sample columns
`frame + 1`, a stage's state input 1, a parameter 1 or `frame` when a frame
stage reads it (the host writes a setting into every value). A stage reading
an earlier stage's state input reads that stage's next-state field (the
web's store holds it as soon as the stage ran); an output that is one of its
law's inputs unchanged (`passthrough`) is read from that input's field.

| origin | Nodus |
|---|---|
| a machine | one stateful table, its class the machine's columns |
| a cable | an EDGE of the bench canvas between two machine tables' ports, F64 packets of `frame` samples |
| a setting turned | its field written in the table's object before the next packet |
| power off / on | the table's rows unbound / bound; its outgoing edges carry silent packets |
| audio, screen landings, displays | output ports the host reads; a screen's texel stages run in the host's draw |

Checked 2026-12-10: the whole lab scope (11 stages, 2 previous columns, 4
inputs, 10 outputs) as one table matches the web's scope process over 16
frames, the preamp outputs exactly, every landing column within 7.8e-16
relative, at 12.8x to 18.8x real time on one thread.

**Media and lookups** (owner, 2026-12-10: media load whole into memory). A
medium is loaded whole into a Nodus tensor (image `[channels, height, width]`,
its channels R, G, B and alpha, each lookup reading one; audio
`[channels, samples]`; float32 as the web holds them); the
machine's field for the medium (`uint64`) holds its handle, so any size loads
without changing the class. A lookup is a declaration on the first sample
stage's law row (`CpuLawLookup`, `cpu_fabric_dispatch_tool.h`): before each
step the row reads the medium at the positions the table's fields hold, by
the web's own rule (`bench_core.Process.lookup`), into the field the law
reads. The laws do not change. Checked: the raster source (picture) and the
sampler (both channels) each match the web exactly over 16 frames.

**The bench** (`tools/build_machine_bench.py`, `nodus.machine-bench.v1`):
every machine with its kind's table, its settings, the media it starts with,
and the cables, taken from the origin's network canvas (an edge between two
law columns, output to input, as `bench_core.network` takes them). A host
adds it with `add_machine_bench` (`nodus/include/machine_table.h`): every
machine one table, every cable a lossless edge, every input no cable reaches
a port the host feeds (silence), every screen landing and speaker column an
output port. A cable into a delayed input starts with its silent packets
(the machine table's `delayed` line), published while the bench is built;
only such a cable may close a loop. Free mode subscribes every reader at the
oldest packet before any table runs, so the seed is read first
(`ThreadManager::run_loop`); a scheduled mode subscribes an Input row at the
newest packet when it first runs, so a bench seeded this way runs in Free.
Checked 2026-12-10: the racked colour A/V bench (9 machines, 7 kinds, 23
cables, the receiver's tape monitor loop) matches the web's bench run over
16 frames in Free: the speakers exactly, every landing column within 3e-15
relative.

Running each stage over the whole frame before the next (rows) instead of
sample by sample (the web) gives the same values when no stage reads a later
stage's output of the same frame: checked for every kind of the CRT bench
2026-12-10 (none does). A kind that did would need its state pair instead.

**The shell.** `src/compiler/machine_desktop_runtime/machine_shell.cpp` is the
program; it builds in the Nodus tree as a host (`-DNODUS_HOSTS=<that
directory>`), so it links that tree's engine, SDL3 and OpenGL.

The property walk uses the same executable. Lower the enclosed Machine Sim
property exported with `--native-physics` and the Marble Studio asset folder.

```text
python -m src.compiler.machine_studio_property_target studio-property.json studio-assets output
machine_shell --studio-property output/studio-property.sdl.txt
```

The target builds the placed traversal canvas and compiles the MapState row
with Nodus. `--map-origin` and `--map-product` reuse existing products. The
target verifies the fields against the placed map machine's PCB contract.
For the full property, set `NODUS_PROGRAMMER_DISK` to a writable Fabricator
drive, `NODUS_PROGRAMMER_PYTHON` to the installed Machine Sim Python, and
`NODUS_PROGRAMMER_TURING` to the Turing checkout. Add `engine_toy` and the
build environment's site packages to `PYTHONPATH` for the placed Fabricator
Python rows. The generator check runs with `NODUS_VERIFY_GENERATOR=1` and
`--verify=output/generator-check.txt` on a fresh property save.

The rack power check uses `NODUS_VERIFY_RACK_POWER=1` with `--verify`. It
disconnects a placed cord through the inventory board and checks the strip,
neighboring outlet, room supply, and utility reading. The garden shovel uses
**E** to dig, **F** to fill, and **Shift+F** to settle loose soil in the aimed
bed. The garage shop stations use **E** and save the completed operations
beside the property. `house-plan.json` preserves the authored layout for a
later export with `--plan`.

Aim at the shed programmer, irrigation meter, or wheelbarrow and press **E**
to open its panel. The programmer can swap or eject cards, start a cycle, and
select one live metric for all slots. The meter limits flow to the installed
pipe and regulator ratings. The wheelbarrow can assign soil profiles to
individual beds within its four slots. Irrigation and soil card state persist
beside the property. `NODUS_VERIFY_IRRIGATION=1` exercises the installed
controls, an overloaded header, and save and restore.

Aim at the clinical lab's front wall or one of the two movable shared
partitions. Hold **Page Up** to push or **Page Down** to pull. The shared
HousePlan solver sets the travel limit and the lab's displaced soil while the
key is held. Release the key to save a new edition and rebuild the property
with its plumbing and wiring. Keep the Studio authoring Python environment,
its source checkouts, and its asset directory available to the packaged
standalone. The standalone selects a rebuilt edition under `wall-edits` once
it opens successfully. `NODUS_VERIFY_WALL_PRESS=preview` checks held motion and
room contact with `--verify`. Use `commit` to include rebuilding and reopening
the edited property.
`NODUS_VERIFY_WALL_PRESS=pull` checks inward travel on a rebuilt edition
with a berm. `NODUS_VERIFY_INVENTORY_UI=1` checks the selected hotbar slot and
the carried-inventory page with the installed shed shovel.

The standalone target bakes the installed generator with PyInstaller in the
build environment. It finds Engine Sim in the adjacent checkout or at
`ENGINE_TOY_ROOT`. To reuse an existing Engine Sim product, build the worker
from `engine_toy` with `TURING_ROOT` set to the Turing checkout.

```sh
python -m PyInstaller --onedir --name generator-engine \
  --paths "$TURING_ROOT" \
  --add-data "$TURING_ROOT/src/common:src/common" \
  --add-data "$TURING_ROOT/configs:configs" \
  --exclude-module torch --exclude-module tensorflow --exclude-module IPython \
  --exclude-module matplotlib --exclude-module pytest generator_engine_row.py
```

Pass `dist/generator-engine/generator-engine` (or `generator-engine.exe` on
Windows) to the property target with `--generator-engine-product`. The
installer bundles the executable with its support files. Its `EngineCycleSim`
owns the starter, crank angle, and speed. The shell feeds alternator shaft
torque back to it and uses measured speed for transfer.

The walk requires OpenGL 4.3. Click to capture the mouse, move with WASD, and
press E to operate the door in front of the camera. Escape releases the
mouse. Add `--verify=output/walk-check.txt` to check the Studio house entrance
and save native frames. Both targets read the same authored door tracks and
walk surfaces. SDL uploads the unique meshes once, runs the compiled Living
Map world physics step, and draws the Studio Phong shader with instanced
transforms and the preview sun shadow map.

`src/compiler/machine_desktop_target.py` writes what it reads from the origin
alone: the bench (`tools/build_machine_bench.py`), the views' photographs, the
host's exec-row declarations and `<identity>.desktop.txt`
(`nodus.machine-desktop.v1`). The shell:

- runs the bench canvas with every machine table in exec mode Free;
- decodes media through Nodus's own exec rows (`exec_row.h`, the host's
  declarations: FFmpeg reading the file on stdin, writing raw float32 or RGBA
  on stdout), each a table of the same canvas with a port in and a port out.
  A picture becomes `[4, lines, pixels]`, its channels R, G, B and alpha
  (the frame store's lookups read one channel each), a sound stereo
  `[channels, samples]` at the bench's rate; its handle goes into the
  machine's medium field, the rate field and the field its loading sets (the
  sound's length) are written as the web's loading writes them. The bench's
  starting media and the views' photographs go through the same decoder;
- turns a control by writing its machine's field (every element), with the
  page's rule: a knob adds or multiplies by its step per detent, a switch
  steps through its positions;
- feeds silence to every input no cable reaches, plays the speakers' audio
  ports through SDL, and runs the bench only as far ahead of the sound card as
  a few frames;
- shows the view's photograph letterboxed, its regions the click routes
  (Tab: the other side; a dropped file goes to the drive under the pointer);
- headless (`--frames=N`), runs N frames as the sound card would pull them;
  `--drop=<placement>,<file>` loads a file as a drop on that drive does and
  `--set=<placement>/<column>=<value>` writes a setting as a control does.
  Checked 2026-12-10: a stereo WAV dropped on the sampler, PLAY on and the
  receiver on SOURCE, plays from the speakers at its own 2:1 channel ratio.

Open:

- **colour tubes**: a screen of its own, one deflection and three guns (the
  raster generator's Z R, Z G and Z B, or a colour vector source's), its
  phosphor stage evaluated per shadow-mask hole (one sample per triad dot,
  the mask blocking every other beam position) rather than on a dense grid,
  so its cost goes with the mask's hole count.
- **a keyer**: the compositor the video signal's KEY wire is for (fill and
  key over a background).
- **the screen's draw** on the desktop: the texel and phosphor stages as
  compute (GLSL) or CPU law rows, and the phosphor presented as a texture in
  the view's screen region.

## 3. Rules

- The origin is written by one function from a machine; every target reads
  it. A target that needs something the origin does not hold extends this
  contract; it does not reach back into the machine.
- Names are the laws' own: columns, sockets, settings `<placement>/<column>`.
- Compiled code is keyed by law digest and compiler revision, per target.
- A host may place processes on any threads; the network's results may not
  change with placement (checked on the web by `bench_check.mjs`: one host
  and a host per machine give identical landings and audio).
