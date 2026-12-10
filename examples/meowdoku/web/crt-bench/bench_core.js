// A bench of instruments run from their compiled laws (bench.json: an
// engine-toy.bench-package.v1 with its compiled stages). Pure: no DOM, runs
// in a worker or in Node.
//
// Every instrument keeps its own columns, named `<placement>__<column>`, in
// one store; `dt` is shared. Each kind's stage is compiled once and
// instantiated once per placement, so its constant inputs stay in its own
// memory. A cable from an output socket to an input socket makes the input
// read the output's column (the bench_laws rule, here applied to whatever
// cables the page holds); an unpatched switched input reads the input it is
// normalled to.
//
// One frame is `pkg.frame` samples. Sample steps run one sample at a time
// in the package's dt order, each state output x_next becoming column x at
// once, as the dt system publishes it. Frame steps then run once over the
// frame as batch cores. A screen's landings are packed for its draw
// (scope_core.js Scope.deposit). The speakers' columns are the audio.

import { TuringWasmProgram } from "./turing-wasm-shell.js";

const IO = 128;
const BIG = Number.MAX_VALUE;
const finite = v => (v !== v ? 0 : v === Infinity ? BIG : v === -Infinity ? -BIG : v);
const IMPORTS = { turing: { turing_validation_error() {} } };

// The compiled stages the package names, each once: {key: {entry, module, batch}}.
export async function loadKinds(pkg, bytesOf) {
  const kinds = {};
  for (const [key, entry] of Object.entries(pkg.compiled)) {
    const kind = { entry, module: await WebAssembly.compile(await bytesOf(entry.file)) };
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

export class Bench {
  constructor(pkg, kinds, rate) {
    this.pkg = pkg; this.kinds = kinds;
    this.S = pkg.frame; this.rate = rate; this.dt = 1 / rate;
    this.shared = new Set(pkg.shared);
    this.index = new Map(); this.store = new Float64Array(256); this.size = 0;
    for (const [p, cols] of Object.entries(pkg.columns)) for (const [c, v] of Object.entries(cols)) this.store[this.col(`${p}__${c}`)] = v;
    for (const [c, v] of Object.entries(pkg.shared_values || {})) this.store[this.col(c)] = v;
    this.store[this.col("dt")] = this.dt;
    for (const sc of pkg.screens) for (const [c, what] of Object.entries(sc.clock)) {
      this.store[this.col(`${sc.placement}__${c}`)] = what === "frame" ? this.S * this.dt : this.dt;
    }
    // one instance of a kind's stage per placement
    this.sample = pkg.steps.filter(s => s.run === "sample").map(s => {
      const kind = kinds[s.key], instance = new WebAssembly.Instance(kind.module, IMPORTS);
      return { ...s, fn: instance.exports[kind.entry.entry], mem: new Float64Array(instance.exports.memory.buffer), kind };
    });
    this.frameSteps = pkg.steps.filter(s => s.run === "frame");
    this.media = {};          // `placement/setting` -> loaded medium
    this.rebind([]);
  }

  // the store's slot for a column, made on first use
  col(name) {
    let i = this.index.get(name);
    if (i === undefined) {
      i = this.size++;
      if (i >= this.store.length) { const grown = new Float64Array(this.store.length * 2); grown.set(this.store); this.store = grown; }
      this.index.set(name, i);
    }
    return i;
  }

  resolve(p, c) {
    if (this.shared.has(c)) return c;
    const own = `${p}__${c}`;
    return this.binding.get(own) ?? own;
  }

  // cables: [{from, to}] socket part ids, as the page holds them
  rebind(cables) {
    const sockets = this.pkg.sockets, binding = new Map();
    this.unmodelled = [];
    for (const c of cables) {
      const a = sockets[c.from], b = sockets[c.to];
      if (a && b && a.column && b.column && a.flow === "out" && b.flow === "in") binding.set(`${b.placement}__${b.column}`, `${a.placement}__${a.column}`);
      else this.unmodelled.push(c);
    }
    for (const s of Object.values(sockets)) {
      const own = `${s.placement}__${s.column}`;
      if (s.closure && s.flow === "in" && !binding.has(own)) {
        const to = `${s.placement}__${s.closure}`;
        binding.set(own, binding.get(to) ?? to);
      }
    }
    this.binding = binding;
    this.compile();
  }

  // Each sample step's inputs and outputs as store slots. An input is
  // dynamic when a step, a lookup or a previous-value column writes its slot
  // within the frame; the others are written into the instance once, here
  // and on every set().
  compile() {
    const written = new Set();
    for (const st of this.sample) for (const [n] of st.kind.entry.outputs) {
      written.add(this.col(`${st.placement}__${n}`));
      if (n.endsWith("_next")) written.add(this.col(`${st.placement}__${n.slice(0, -5)}`));
    }
    this.lookups = this.pkg.lookups.map(l => {
      const slot = this.col(`${l.placement}__${l.column}`); written.add(slot);
      return { ...l, slot, at: l.at.map(c => this.col(this.resolve(l.placement, c))),
        grid: (l.grid || []).map(c => this.col(this.resolve(l.placement, c))), medium: `${l.placement}/${l.media}` };
    });
    this.previous = this.pkg.previous.map(p => {
      const slot = this.col(`${p.placement}__${p.column}`); written.add(slot);
      return { slot, of: this.col(this.resolve(p.placement, p.of)) };
    });
    for (const st of this.sample) {
      const io = (n, o) => [(IO + o) / 8, this.col(this.resolve(st.placement, n))];
      const inputs = st.kind.entry.inputs.map(([n, o]) => io(n, o));
      st.dyn = inputs.filter(([, s]) => written.has(s)).flat();
      st.fixed = inputs.filter(([, s]) => !written.has(s));
      st.outs = st.kind.entry.outputs.flatMap(([n, o]) => [(IO + o) / 8, this.col(`${st.placement}__${n}`),
        n.endsWith("_next") ? this.col(`${st.placement}__${n.slice(0, -5)}`) : -1]);
    }
    this.written = written;
    this.refresh();
    // what a frame keeps per sample: the frame steps' inputs that change
    // within it, and the audio
    const keep = new Set();
    for (const s of this.frameSteps) {
      const core = this.kinds[s.key].batch;
      for (const n of core.inputs) { const slot = this.col(this.resolve(s.placement, n)); if (written.has(slot)) keep.add(slot); }
    }
    for (const a of this.pkg.audio) keep.add(this.col(a.column));
    this.keep = [...keep];
    this.frameCols = new Map(this.keep.map(s => [s, new Float64Array(this.S)]));
  }

  refresh() {
    for (const st of this.sample) for (const [m, s] of st.fixed) st.mem[m] = this.store[s];
  }

  // a page setting, `placement/column`
  set(name, value) {
    const [p, c] = name.split("/");
    if (typeof value !== "number") return;
    this.store[this.col(`${p}__${c}`)] = value;
    this.refresh();
  }

  // a loaded medium: {kind: "audio", rate, channels} or {kind: "image", width, height, lum}
  load(name, medium) {
    this.media[name] = medium;
    const spec = this.pkg.media[name];
    if (spec) for (const [c, what] of Object.entries(spec.sets)) {
      if (what === "duration" && medium.kind === "audio") this.store[this.col(`${spec.placement}__${c}`)] = medium.channels[0].length / medium.rate;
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
    return m.lum[y * m.width + x];
  }

  // One frame. Returns {screens: {placement: landing columns packed as one
  // Float64Array, column w at [w*S, (w+1)*S)}, audio: [left, right]
  // Float32Arrays, displays: {setting: value}}.
  frame() {
    const { S, store, sample, lookups, previous, keep, frameCols } = this;
    const cols = keep.map(s => frameCols.get(s));
    for (let k = 0; k < S; k++) {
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

    // the frame steps over every sample at once; what changes within the
    // frame comes from its columns, the rest from the store
    const out = new Map();
    for (const s of this.frameSteps) {
      const core = this.kinds[s.key].batch;
      if (core.rows !== S) throw new Error(`${s.key}: batch core of ${core.rows} rows, frame of ${S}`);
      for (const n of core.inputs) {
        const slot = this.col(this.resolve(s.placement, n)), view = core.input(n), own = `${s.placement}__${n}`;
        if (out.has(own)) view.set(out.get(own));
        else if (frameCols.has(slot)) view.set(frameCols.get(slot));
        else view.fill(store[slot]);
      }
      core.run();
      for (const n of core.outputs) out.set(`${s.placement}__${n}`, Float64Array.from(core.output(n)));
    }
    const screens = {};
    for (const sc of this.pkg.screens) {
      const W = sc.landing.length, hit = new Float64Array(W * S);
      sc.landing.forEach((n, w) => {
        const c = out.get(`${sc.placement}__${n}`);
        for (let k = 0; k < S; k++) hit[w * S + k] = c ? finite(c[k]) : 0;
      });
      screens[sc.placement] = hit;
    }
    const audio = [new Float32Array(S), new Float32Array(S)];
    for (const a of this.pkg.audio) {
      const c = frameCols.get(this.col(a.column)), ch = audio[a.channel === "right" ? 1 : 0];
      for (let k = 0; k < S; k++) ch[k] += c[k];
    }
    const displays = {};
    for (const d of this.pkg.displays) displays[d.setting] = store[this.col(d.column)];
    return { screens, audio, displays };
  }
}
