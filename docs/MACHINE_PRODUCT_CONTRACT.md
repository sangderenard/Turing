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
- each hop delays a signal by one frame; an edge that closes a loop starts
  with one silent packet;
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
  sockets     {socket: {column, flow: in|out, closure?}}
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

### 2.2 `desktop` (contract; the host is the next work)

`execution.kind = "machine-desktop-host"`: one native program. It links the
Nodus engine statically (`canvas_tables_static`, `nodus_runtime`,
`NODUS_HEADLESS_STATIC`: the image `frontend_shell` is), so the canvas runs in
the program's own process and no Nodus instance is started. The program:

- before it loads the canvas, gives its law rows their library, as
  `nodus/tests/law_row_canvas_test.cpp` does: one `KernelLibrarySession`, a
  Card, a Put of every feed (parameters and settings, state, samples), and
  `register_law_program(law, feed write, feed read)` for every stage of every
  placement (ids `nodus.law.cpu.<placement>.<stage>`, one feed base each), each
  law a CPU law row (`cpu_fabric_dispatch_tool.h`, layout
  `nodus.cpu-law-row.v1` written by `tools/build_law_nodus_row.py`) compiled
  from the origin's law files;
- loads the origin's canvas through `nodus_headless_load_file`; rows found in
  the file bind to the programs registered under their ids;
- turns a setting by a Put to its parameter feed (library request 2), not
  through the canvas;
- reads audio channels, screen landings and displays from the bench canvas's
  output canvas ports;
- presents the views with SDL and GL (the AbstractUI page lowered to GLSL:
  pictures as textures, regions as hit areas, readouts, pointers and needles
  drawn by shader), and plays `audio_output` on an SDL audio device.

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

A placement is a canvas of its own: its sockets are that canvas's ports (IN
and OUT), and it runs as a canvas row (`canvas_row`) of the bench canvas, on
a thread of its own (exec mode Free), as every machine has a worker of its
own on the web. Inside, each stage is built as Nodus's law-row precedent
builds it (`nodus/tests/law_row_canvas_test.cpp`: feed write -> law -> feed
read, canvas mint blanks, lossless tensor FIFOs):

| origin | Nodus |
|---|---|
| each `sample` stage | its own CPU law row, in dt order, `steps` = `frame`, `batch` = 1, `state` pairs from `kinds.state`, parameters from `parameters` and `settings`; one stage's output feed is the next stage's input feed in the state library (feeds are library addresses, `cpu_fabric_dispatch_tool.h`), so the rows chain without copies |
| each `frame` stage | a CPU law row with `batch` = `frame`, `steps` = 1, after it |
| a cable | an EDGE of the bench canvas between two machine rows' ports, F64 packets of `frame` samples |
| the packets into a stage | joined into its feed write's one packet by an `abstract_tensor_cat` row |
| a stage's feed read `[feeds, frame]` | split into one packet per column by `abstract_tensor_gather` rows |
| a setting turned | a parameter feed `Put` (library request 2) before the next packet |
| power off / on | the module's rows unbound / bound; its outgoing edges carry silent packets |
| audio, screen landings, displays | output canvas ports the host reads; a screen's texel stages run in the host's draw |

Open in this contract before the host can be generated:

Running each stage over the whole frame before the next (rows) instead of
sample by sample (the web) gives the same values when no stage reads a later
stage's output of the same frame: checked for every kind of the CRT bench
2026-12-10 (none does). A kind that did would need its state pair instead.

- **lookups** (step 1b) read a medium at a position the law computed the
  sample before. On the web the host does it between samples; in a law row
  steps run inside the library, so the medium must enter the law as a
  tensor input and the lookup become a gather the law performs. That
  changes the kinds' laws (a declared gather over a media column), not the
  host.
- **previous** (step 1d) is a state pair in law-row terms (`of` as the next
  state of `column`); it maps onto `state` without a law change.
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
  and three hosts give identical landings and audio).
