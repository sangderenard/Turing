// A bench of instruments as a Kahn process network (bench.json: an
// engine-toy.bench-package.v1 with its compiled stages). Pure: no DOM, runs
// in a worker or in Node.
//
// Each instrument is a process: its own laws over its own columns, one
// frame (`pkg.frame` samples) at a time. Each cable is an edge, a FIFO of
// frame packets (one Float64Array of that many samples) with one writer:
// the output's column, recorded every sample of the writer's frame. The
// reader takes one packet from each edge it reads and runs its frame over
// them, sample by sample. A process runs when every edge it reads holds a
// packet and every edge it writes has room (blocking reads, bounded
// writes), so what it computes does not depend on how the processes are
// spread over threads. Every hop delays a signal by one frame. An edge that
// closes a loop starts with one silent packet (the network's delay).
//
// Within a frame a process runs as before: its sample steps a sample at a
// time in dt order, each x_next becoming x at once; its frame steps once
// over the frame as batch cores; a screen's landings packed for its draw.

import { TuringWasmProgram } from "./turing-wasm-shell.js";

const IO = 128;
const BIG = Number.MAX_VALUE;
const finite = v => (v !== v ? 0 : v === Infinity ? BIG : v === -Infinity ? -BIG : v);
const IMPORTS = { turing: { turing_validation_error() {} } };

// The compiled stages `keys` names (all the package's when omitted), each once.
export async function loadKinds(pkg, bytesOf, keys = Object.keys(pkg.compiled)) {
  const kinds = {};
  for (const key of keys) {
    const entry = pkg.compiled[key];
    // a stage run only as its batch core (a law with a declared linear solve) has no one-row module
    const kind = { entry, module: entry.file ? await WebAssembly.compile(await bytesOf(entry.file)) : null };
    if (entry.batch) {
      const abi = JSON.parse(new TextDecoder().decode(await bytesOf(entry.batch.abi)));
      kind.batch = new BatchCore(await TuringWasmProgram.fromBytes(await bytesOf(entry.batch.module), abi), abi);
    }
    kinds[key] = kind;
  }
  return kinds;
}

// A batch core's columns by name (scope_core.js BatchCore's contract).
class BatchCore {
  constructor(program, abi) {
    this.rows = abi.rows;
    this.fn = program.instance.exports[abi.entrypoint];
    this.args = abi.parameters.map(p => p.offset);
    this.cols = new Map(abi.parameters.map(p => [`${p.role}:${p.name}`, program.view(p)]));
    for (const [n, v] of Object.entries(abi.constant_outputs || {})) this.cols.set(`output:${n}`, new Float64Array(this.rows).fill(v));
    this.inputs = abi.parameters.filter(p => p.role === "input").map(p => p.name);
    this.aliases = abi.aliases || {};
    this.outputs = [...abi.parameters.filter(p => p.role === "output").map(p => p.name),
      ...Object.keys(abi.constant_outputs || {}), ...Object.keys(this.aliases)];
  }
  input(n) { return this.cols.get(`input:${n}`); }
  output(n) { return n in this.aliases ? this.cols.get(`input:${this.aliases[n]}`) : this.cols.get(`output:${n}`); }
  run() { this.fn(...this.args); }
}

// The latest selection per drive: `begin(name)` starts a selection and
// returns a function that stays true only while no later selection of the
// same drive has begun. A slow decode that finishes after a newer choice is
// then dropped, not published over it.
export function selections() {
  const latest = new Map();
  return {
    begin(name) {
      const n = (latest.get(name) || 0) + 1;
      latest.set(name, n);
      return () => latest.get(name) === n;
    },
  };
}

// The cables a Nodus canvas (CANVAS V4: bench_canvas.py) holds, as socket
// identities: each EDGE's writer and reader contacts, by the package's
// contact map (pkg.kpn.contacts). The canvas is the bench's wiring for any
// host; a page starts from it and re-patches by socket.
// What runs, as Nodus runs it: the canvas's modules, each a placement
// (pkg.kpn.modules, by module index), and each module's Tool rows in order,
// each a law (plugin id `turing.law.<stage key>`, pkg.stages[key]). Sets
// pkg.steps from the canvas; nothing else says which laws a process runs.
export const LAW_ROW = "turing.law.";

// Another canvas of the bench (the rack's power): the package as that canvas's processes see it -- its own canvas,
// contacts and modules, its own frame (one sample a tick), and none of the signal bench's screen, speakers, lookups,
// media or displays. "bench" is the package itself.
export function canvasPackage(pkg, name = "bench") {
  if (name === "bench") return pkg;
  const net = pkg.kpns && pkg.kpns[name];
  if (!net) throw new Error(`the bench has no canvas ${name}`);
  return { ...pkg, kpn: net, frame: net.frame, screens: [], audio: [], lookups: [], media: {}, displays: [],
    previous: [], steps: undefined };
}

// The columns a canvas's processes hand to another canvas (pkg.crossings): [{placement, column, from, to}].
export function crossingsFrom(pkg, name) {
  return (pkg.crossings || []).filter(c => c.from === name);
}
export function canvasSteps(pkg, text) {
  const steps = [];
  for (const line of text.split(/\r?\n/)) {
    const f = line.split(" ");
    if (f[0] !== "ROWS") continue;
    const placement = pkg.kpn.modules[Number(f[1])];
    if (placement === undefined) throw new Error(`canvas module ${f[1]}: no placement`);
    // a row: kind tool attachments origin [plugin id when origin is plugin]
    for (let i = 3, n = 0; n < Number(f[2]); n++) {
      const kind = Number(f[i]), origin = Number(f[i + 3]);
      const id = origin === 1 ? f[i + 4] : null;
      i += origin === 1 ? 5 : 4;
      if (kind !== 1) continue;
      if (!id || !id.startsWith(LAW_ROW)) throw new Error(`${placement}: row ${n} is not a law row (${id})`);
      const key = id.slice(LAW_ROW.length), stage = pkg.stages[key];
      if (!stage) throw new Error(`${placement}: no law ${key}`);
      steps.push({ placement, key, ...stage });
    }
  }
  pkg.steps = steps;
  return steps;
}

// The canvas with exactly these cables as its edges, port to port: a cable
// on the page is a canvas EDGE from one machine's port to another's, and
// patching on the page adds or removes that edge. A cable between two law
// columns is a float64 FIFO (wire type 2); one between ports no law reads
// yet (the reference clock) an untyped edge (0). A ground lead has no port.
// A cable is written from its output port to its input port; two inputs
// or two outputs are refused.
const WIRE_F64 = 2, WIRE_UNTYPED = 0;
export function canvasWithCables(pkg, text, cables) {
  const contact = pkg.kpn.contacts, edges = [];
  for (const c of cables) {
    let a = c.from, b = c.to;
    if (!(a in contact) || !(b in contact)) continue;          // a ground post: no port
    if (pkg.sockets[a].flow === "in") [a, b] = [b, a];
    if (pkg.sockets[a].flow !== "out" || pkg.sockets[b].flow !== "in")
      throw new Error(`cable ${c.from} - ${c.to} joins two ${pkg.sockets[a].flow} sockets`);
    const type = pkg.sockets[a].column && pkg.sockets[b].column ? WIRE_F64 : WIRE_UNTYPED;
    edges.push(`EDGE ${contact[a][0]} ${contact[a][1]} ${contact[b][0]} ${contact[b][1]} ${type} 0`);
  }
  const lines = text.split(/\r?\n/).filter(l => !l.startsWith("EDGE "));
  const at = lines.findIndex(l => l.startsWith("NODE "));
  lines.splice(at < 0 ? lines.length : at, 0, ...edges);
  return lines.join("\n");
}

// The cables a page starts with: the canvas's edges are the wiring (what Nodus loads), so each becomes a page cable,
// keeping the page's own record of the same cable (its identity, what it carries) when it has one; a ground lead has
// no contact in the canvas and is kept from the page as it is. A page cable the canvas does not have is dropped.
export function startingCables(pkg, text, pageCables) {
  const contact = pkg.kpn.contacts, key = (a, b) => [a, b].sort().join(" ");
  const mine = new Map(pageCables.map(c => [key(c.from, c.to), c]));
  const out = canvasCables(pkg, text).map((c, i) => {
    const kept = mine.get(key(c.from, c.to));
    return kept ? { ...kept } : { identity: `canvas_${i + 1}`, from: c.from, to: c.to, carries: pkg.sockets[c.from].column };
  });
  for (const c of pageCables) if (!(c.from in contact) || !(c.to in contact)) out.push({ ...c });
  return out;
}

export function canvasCables(pkg, text) {
  const socket = new Map(Object.entries(pkg.kpn.contacts).map(([id, [m, c]]) => [`${m}:${c}`, id]));
  const cables = [];
  for (const line of text.split(/\r?\n/)) {
    const f = line.split(" ");
    if (f[0] !== "EDGE") continue;
    const from = socket.get(`${f[1]}:${f[2]}`), to = socket.get(`${f[3]}:${f[4]}`);
    if (!from || !to) throw new Error(`canvas edge ${line}: no such contact`);
    cables.push({ from, to });
  }
  return cables;
}

// The network a set of cables makes: [{id, from: {placement, column},
// to: {placement, column}, primed}]. A cable between two law columns, from
// an output socket to an input socket, is an edge; the rest (ground, the
// reference no law models) carry nothing. An edge into an input that reads
// its cable a frame late (its socket's `delay_frames`, a tape monitor's
// return) is primed with that many silent packets: the only edges that may
// close a loop of machines. A loop with no such edge is refused, as the
// bench's composer refuses it.
export function network(pkg, cables) {
  const sockets = pkg.sockets, edges = [];
  // a canvas's edges are the cables between two of its own contacts: a cord's power edges are the power canvas's,
  // not the bench's, though the page draws one cable for both
  const contacts = pkg.kpn && pkg.kpn.contacts;
  for (const c of cables) {
    if (contacts && !(c.from in contacts && c.to in contacts)) continue;
    const a = sockets[c.from], b = sockets[c.to];
    if (a && b && a.column && b.column && a.flow === "out" && b.flow === "in") {
      edges.push({ id: `${a.placement}.${a.column}>${b.placement}.${b.column}`,
        from: { placement: a.placement, column: a.column }, to: { placement: b.placement, column: b.column },
        primed: b.delay_frames || 0 });
    }
  }
  // depth-first over the processes along the undelayed edges: one back to the current path closes a loop
  const out = new Map(Object.keys(pkg.instances).map(p => [p, []]));
  for (const e of edges) if (!e.primed) out.get(e.from.placement).push(e);
  const state = new Map();
  const visit = p => {
    state.set(p, 1);
    for (const e of out.get(p)) {
      const q = e.to.placement;
      if (state.get(q) === 1) throw new Error(`the cables make a loop with no delayed input: ${e.id}`);
      if (!state.has(q)) visit(q);
    }
    state.set(p, 2);
  };
  for (const p of out.keys()) if (!state.has(p)) visit(p);
  return edges;
}

// One instrument's laws. `inputs` {column: edgeId} are the columns it reads
// from edges; `outputs` {edgeId: column} the columns it writes to them.
export class Process {
  constructor(pkg, kinds, placement, rate) {
    this.pkg = pkg; this.placement = placement;
    this.S = pkg.frame; this.rate = rate; this.dt = 1 / rate;
    this.steps = pkg.steps.filter(s => s.placement === placement);
    this.index = new Map(); this.store = new Float64Array(64); this.size = 0;
    for (const [c, v] of Object.entries(pkg.columns[placement] || {})) this.store[this.col(c)] = v;
    for (const [c, v] of Object.entries(pkg.shared_values || {})) this.store[this.col(c)] = v;
    this.store[this.col("dt")] = this.dt;
    this.screen = pkg.screens.find(s => s.placement === placement) || null;
    if (this.screen) for (const [what, c] of Object.entries(this.screen.clock)) {
      this.store[this.col(c)] = what === "frame_interval" ? this.S * this.dt : this.dt;
    }
    this.sample = this.steps.filter(s => s.run === "sample").map(s => {
      const kind = kinds[s.key], instance = new WebAssembly.Instance(kind.module, IMPORTS);
      return { ...s, fn: instance.exports[kind.entry.entry], mem: new Float64Array(instance.exports.memory.buffer), kind };
    });
    this.frameSteps = this.steps.filter(s => s.run === "frame").map(s => ({ ...s, core: kinds[s.key].batch }));
    this.closures = {};
    for (const s of Object.values(pkg.sockets)) if (s.placement === placement && s.closure && s.flow === "in") this.closures[s.column] = s.closure;
    this.audio = pkg.audio.filter(a => a.column.startsWith(`${placement}__`)).map(a => ({ ...a, column: a.column.slice(placement.length + 2) }));
    this.displays = pkg.displays.filter(d => d.column.startsWith(`${placement}__`)).map(d => ({ ...d, column: d.column.slice(placement.length + 2) }));
    this.media = {};
    this.wire({}, {});
  }

  col(name) {
    let i = this.index.get(name);
    if (i === undefined) {
      i = this.size++;
      if (i >= this.store.length) { const grown = new Float64Array(this.store.length * 2); grown.set(this.store); this.store = grown; }
      this.index.set(name, i);
    }
    return i;
  }

  // where a column this process reads lives: an edge's slot when a cable
  // brings it, the column it is normalled to when unpatched, else its own
  resolve(c) {
    if (c in this.inputs) return `edge:${this.inputs[c]}`;
    if (c in this.closures) return this.resolve(this.closures[c]);
    return c;
  }

  wire(inputs, outputs) {
    this.inputs = inputs; this.outputs = outputs;
    this.reads = Object.values(inputs).filter((e, i, a) => a.indexOf(e) === i);
    this.inSlots = this.reads.map(e => this.col(`edge:${e}`));
    const written = new Set(this.inSlots);
    for (const st of this.sample) for (const [n] of st.kind.entry.outputs) {
      written.add(this.col(n));
      if (n.endsWith("_next")) written.add(this.col(n.slice(0, -5)));
    }
    this.lookups = this.pkg.lookups.filter(l => l.placement === this.placement).map(l => {
      const slot = this.col(l.column); written.add(slot);
      return { ...l, slot, at: l.at.map(c => this.col(this.resolve(c))), grid: (l.grid || []).map(c => this.col(this.resolve(c))),
        medium: `${l.placement}/${l.media}` };
    });
    this.previous = this.pkg.previous.filter(p => p.placement === this.placement).map(p => {
      const slot = this.col(p.column); written.add(slot);
      return { slot, of: this.col(this.resolve(p.of)) };
    });
    for (const st of this.sample) {
      const inputs = st.kind.entry.inputs.map(([n, o]) => [(IO + o) / 8, this.col(this.resolve(n))]);
      st.dyn = inputs.filter(([, s]) => written.has(s)).flat();
      st.fixed = inputs.filter(([, s]) => !written.has(s));
      st.outs = st.kind.entry.outputs.flatMap(([n, o]) => [(IO + o) / 8, this.col(n),
        n.endsWith("_next") ? this.col(n.slice(0, -5)) : -1]);
    }
    this.written = written;
    // what a frame keeps per sample: what it sends on edges, what its frame
    // steps read that changes within it, what it plays
    const keep = new Set(Object.values(outputs).map(c => this.col(c)));
    for (const s of this.frameSteps) for (const n of s.core.inputs) {
      const slot = this.col(this.resolve(n)); if (written.has(slot)) keep.add(slot);
    }
    for (const a of this.audio) keep.add(this.col(a.column));
    this.keep = [...keep];
    this.kept = new Map(this.keep.map(s => [s, new Float64Array(this.S)]));
    this.refresh();
  }

  refresh() {
    for (const st of this.sample) for (const [m, s] of st.fixed) st.mem[m] = this.store[s];
  }

  set(column, value) {
    if (typeof value !== "number") return;
    this.store[this.col(column)] = value;
    this.refresh();
  }

  load(name, medium) {
    this.media[name] = medium;
    const spec = this.pkg.media[name];
    if (spec && spec.placement === this.placement) for (const [c, what] of Object.entries(spec.sets)) {
      if (what === "duration" && medium.kind === "audio") this.store[this.col(c)] = medium.channels[0].length / medium.rate;
    }
    this.refresh();
  }

  lookup(l) {
    const m = this.media[l.medium], st = this.store;
    if (!m) return 0;
    if (m.kind === "audio") {
      const ch = m.channels[Math.min(l.channel || 0, m.channels.length - 1)];
      const i = Math.floor(st[l.at[0]] * m.rate);
      return i >= 0 && i < ch.length ? ch[i] : 0;
    }
    const gw = st[l.grid[0]], gh = st[l.grid[1]], px = Math.floor(st[l.at[0]]), ln = Math.floor(st[l.at[1]]);
    if (px < 0 || ln < 0 || px >= gw || ln >= gh) return 0;
    const x = Math.min(m.width - 1, Math.floor(((px + 0.5) / gw) * m.width));
    const y = Math.min(m.height - 1, Math.floor(((ln + 0.5) / gh) * m.height));
    const ch = m.channels[Math.min(l.channel || 0, m.channels.length - 1)];
    return ch[y * m.width + x];
  }

  // One frame. `packets` {edgeId: Float64Array} holds one packet of every
  // edge it reads. Returns {packets: {edgeId: Float64Array} for every edge
  // it writes, hit (a screen's landings, column w at [w*S, (w+1)*S)) or
  // null, audio: [{channel, samples: Float32Array}], displays}.
  frame(packets) {
    const { S, store, sample, lookups, previous, keep, kept } = this;
    const ins = this.reads.map(e => packets[e]), inSlots = this.inSlots;
    const cols = keep.map(s => kept.get(s));
    for (let k = 0; k < S; k++) {
      for (let j = 0; j < ins.length; j++) store[inSlots[j]] = ins[j][k];
      for (const l of lookups) store[l.slot] = this.lookup(l);
      for (const st of sample) {
        const mem = st.mem, dyn = st.dyn, outs = st.outs;
        for (let i = 0; i < dyn.length; i += 2) mem[dyn[i]] = store[dyn[i + 1]];
        st.fn(IO);
        for (let i = 0; i < outs.length; i += 3) {
          const v = mem[outs[i]]; store[outs[i + 1]] = v;
          if (outs[i + 2] >= 0) store[outs[i + 2]] = v;
        }
      }
      for (let j = 0; j < keep.length; j++) cols[j][k] = store[keep[j]];
      for (const p of previous) store[p.slot] = store[p.of];
    }
    let hit = null;
    const out = new Map();
    if (this.frameSteps.length) {
      for (const s of this.frameSteps) {
        const core = s.core;
        if (core.rows !== S) throw new Error(`${s.key}: batch core of ${core.rows} rows, frame of ${S}`);
        for (const n of core.inputs) {
          const slot = this.col(this.resolve(n)), view = core.input(n);
          if (out.has(n)) view.set(out.get(n));
          else if (kept.has(slot)) view.set(kept.get(slot));
          else view.fill(store[slot]);
        }
        core.run();
        for (const n of core.outputs) out.set(n, Float64Array.from(core.output(n)));
      }
      // a frame stage's columns hold its latest row, as a table's fields hold them (Nodus reads the same)
      for (const [n, c] of out) store[this.col(n)] = c[S - 1];
      if (this.screen) {
        const L = this.screen.landing;
        hit = new Float64Array(L.length * S);
        L.forEach((n, w) => { const c = out.get(n); for (let k = 0; k < S; k++) hit[w * S + k] = c ? finite(c[k]) : 0; });
      }
    }
    // what each edge carries: a frame stage's column when one writes it (the rack's power strip: its outlets'
    // volts), as Nodus's output rows read the table after its law rows; else the column kept per sample
    const sent = {};
    for (const [e, c] of Object.entries(this.outputs)) sent[e] = Float64Array.from(out.get(c) || kept.get(this.col(c)));
    const audio = this.audio.map(a => ({ channel: a.channel, samples: Float32Array.from(kept.get(this.col(a.column))) }));
    const displays = {};
    for (const d of this.displays) displays[d.setting] = store[this.col(d.column)];
    return { packets: sent, hit, audio, displays };
  }
}
