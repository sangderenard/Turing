// A CRT product's frame over its law stages compiled to WebAssembly
// (stages.json: the chain of the modules installed in it, in dt order, as
// engine_toy/crt_scope_dt.py runs it under the dt system). Pure: no DOM,
// runs in a worker or in Node.
//
// Every stage is the manifest's: the recurrences (rows "sample",
// "recurrence") run sample by sample, each state output x_next becoming
// column x at once, as the dt system publishes it; the other sample stages
// run once over the frame as batch cores; the screen's texel stages deposit
// and glow. The inputs from outside are the probe jacks: CH1 is `signal`,
// CH2 `x_signal` (the X-Y switch routes it to the X plates).

import { TuringWasmProgram } from "./turing-wasm-shell.js";

const IO = 128;
// Free run with no trigger input: the probe signal is dithered by this much
// (V), alternating each sample, so the trigger fires whenever the signal is
// near its level (crt_scope_dt.scope does the same).
const FREE_RUN_DITHER = 1e-3;
const WANT = ["screen_x", "screen_y", "sigma_x", "sigma_y", "stretch_x", "stretch_y",
  "cos_incidence", "deposited_energy"];
const MAX_WINDOW = 8;
// The texel law sweeps the spot from the previous landing to this one (one
// sample interval of beam motion). A step longer than this many texels is
// deposited as the point spot instead: its rows grow with its length, and so
// far apart the swept energy per texel is faint (it is noise, not a trace).
const MAX_SWEEP = 64;
const BIG = Number.MAX_VALUE;

// np.nan_to_num: NaN -> 0, +-inf -> the largest finite double
const finite = v => (v !== v ? 0 : v === Infinity ? BIG : v === -Infinity ? -BIG : v);

export async function loadStages(manifest, bytesOf) {
  const stages = {};
  for (const s of manifest.stages) {
    const module = await WebAssembly.compile(await bytesOf(s.file));
    const instance = await WebAssembly.instantiate(module, {
      turing: { turing_validation_error() {} },
    });
    const mem = new Float64Array(instance.exports.memory.buffer);
    stages[s.stage] = {
      name: s.stage, fn: instance.exports[s.entry], mem,
      inputs: s.inputs.map(([n, o]) => [n, (IO + o) / 8]),
      outputs: s.outputs.map(([n, o]) => [n, (IO + o) / 8]),
    };
    // The same law as a batch core (turing.wasm-core-abi.v1): one call runs
    // `rows` rows, every argument a column in the core's memory.
    if (s.batch) {
      const abi = JSON.parse(new TextDecoder().decode(await bytesOf(s.batch.abi)));
      stages[s.stage].batch = new BatchCore(await TuringWasmProgram.fromBytes(await bytesOf(s.batch.module), abi), abi);
    }
  }
  return stages;
}

// A batch core's columns by name. The program grows its memory once, when
// it is made, so the views stay valid. Rows past the ones written keep what
// the last call left; their outputs are not read.
class BatchCore {
  constructor(program, abi) {
    this.rows = abi.rows;
    this.fn = program.instance.exports[abi.entrypoint];
    this.args = abi.parameters.map(p => p.offset);
    this.cols = new Map(abi.parameters.map(p => [`${p.role}:${p.name}`, program.view(p)]));
    for (const [n, v] of Object.entries(abi.constant_outputs || {})) this.cols.set(`output:${n}`, new Float64Array(this.rows).fill(v));
    this.inputs = abi.parameters.filter(p => p.role === "input").map(p => p.name);
    // an output the law passes through from an input is that input's column
    this.aliases = abi.aliases || {};
    this.outputs = [...abi.parameters.filter(p => p.role === "output").map(p => p.name),
      ...Object.keys(abi.constant_outputs || {}), ...Object.keys(this.aliases)];
  }
  input(n) { return this.#col("input", n); }
  output(n) { return n in this.aliases ? this.#col("input", this.aliases[n]) : this.#col("output", n); }
  #col(role, n) {
    const col = this.cols.get(`${role}:${n}`);
    if (!col) throw new Error(`batch core: no ${role} column ${n}`);
    return col;
  }
  run() { this.fn(...this.args); }
}

// One row through one stage: inputs read from `row`, outputs written back.
function run(stage, row) {
  const mem = stage.mem;
  for (const [n, i] of stage.inputs) mem[i] = row[n];
  stage.fn(IO);
  for (const [n, i] of stage.outputs) row[n] = mem[i];
}

export class Scope {
  constructor(stages, manifest, panel, rate) {
    this.stages = stages;
    this.order = manifest.stages.map(s => s.stage);
    const info = Object.fromEntries(manifest.stages.map(s => [s.stage, s]));
    this.seq = this.order.filter(s => info[s].rows === "sample" && info[s].recurrence);
    this.beam = this.order.filter(s => info[s].rows === "sample" && !info[s].recurrence);
    this.S = panel.samples; this.G = panel.grid; this.T = panel.span / panel.grid;
    const dt = 1 / rate;   // one law step per audio sample
    this.params = { ...panel.params, dt, sample_interval: dt, frame_interval: this.S * dt };
    this.controls = panel.controls;
    this.knobs = {};
    for (const [k] of this.controls) if (k in this.params) this.knobs[k] = this.params[k];
    this.knobs.exposure ??= 1.0;
    this.freeRun = true; this.persist = false;
    // The recurrences' state: each x_next output names column x, starting
    // from the operating point (0 where it gives none).
    this.stateNames = [...new Set(this.seq.flatMap(s => stages[s].outputs.map(([n]) => n)
      .filter(n => n.endsWith("_next")).map(n => n.slice(0, -5))))];
    this.state = Object.fromEntries(this.stateNames.map(n => [n, this.params[n] ?? 0]));
    // One plain pass of every stage over the parameters, so every column
    // the arena holds is sensible before the first frame.
    this.seed = { ...this.params };
    for (const s of this.order) run(stages[s], this.seed);
    this.seqOut = [...new Set(this.seq.flatMap(s => stages[s].outputs.map(([n]) => n)))];
    this.clear();
  }

  clear() {
    const n = this.G * this.G;
    this.fast = new Float64Array(n); this.slow = new Float64Array(n); this.dose = new Float64Array(n);
    // The screen as the draw worker keeps it. `lum` is what is shown (0 where
    // dark). `live` texels are stepped every pass; the others sleep, and
    // `last` is the clock at their last step: with no energy the phosphor law
    // composes exactly (fast: exp(-t/tau); slow: s/(1 + k s t)), so a
    // sleeping texel is caught up in one step when the beam returns.
    this.lum = new Float64Array(n); this.live = new Uint8Array(n); this.liveList = [];
    this.last = new Float64Array(n); this.clock = 0;
    this.energy = new Float64Array(n); this.when = new Float64Array(n); this.mark = new Uint8Array(n);
    // The display scale starts over with the screen: persistent luminance and
    // the raw monitor's deposit are different quantities, and a peak carried
    // across a persistence toggle (decaying 3% a pass) left the raw trace
    // black for minutes.
    this.shown = []; this.dirty = []; this.shownPeak = 0; this.peak = 1e-30;
    this.previousLanding = null;   // [x, y] of the last lit sample deposited
  }

  // The arena's constant columns: the tube's parameters, then the knobs.
  base() {
    const row = { ...this.seed };
    for (const [k, v] of Object.entries(this.knobs)) if (k in row) row[k] = v;
    return row;
  }

  autofocus() {
    const row = this.base();
    const path = this.params.screen_z - this.params.lens_z;
    let best = this.knobs.focus_voltage, err = Infinity;
    for (let i = 0; i < 120; i++) {
      const v = 300 + (2500 * i) / 119;
      row.focus_voltage = v;
      run(this.stages.crt_optics, row);
      const e = Math.abs(row.focus_x - path) + Math.abs(row.focus_y - path);
      if (e < err) { best = v; err = e; }
    }
    this.knobs.focus_voltage = best;
  }

  // left, right: Float32Array of S+1 probe samples (V), CH1 and CH2. One
  // frame of the law, sample by sample: the landing columns (WANT) packed as
  // one Float64Array, column w at [w*S, (w+1)*S). The sim worker's half.
  simulate(left, right) {
    const { S, stages } = this;
    const row = this.base();
    const cols = {};
    for (const n of [...this.seqOut, ...this.stateNames, "signal", "signal_previous", "x_signal"]) cols[n] = new Float64Array(S);
    const dither = k => (this.freeRun ? (k % 2 === 0 ? -1 : 1) * FREE_RUN_DITHER * this.knobs.trigger_slope : 0);
    const probe = k => left[k] + dither(k);
    let prev = probe(0);
    for (let k = 0; k < S; k++) {
      const now = probe(k + 1);
      row.signal = now; row.signal_previous = prev; row.x_signal = right[k + 1];
      for (const n of this.stateNames) row[n] = this.state[n];
      for (const s of this.seq) {
        run(stages[s], row);
        // the dt system writes x_next to column x at once
        for (const [n] of stages[s].outputs) if (n.endsWith("_next")) row[n.slice(0, -5)] = row[n];
      }
      for (const n in cols) cols[n][k] = row[n];
      for (const n of this.stateNames) this.state[n] = row[n];
      prev = now;
    }

    // The rest of the beam's path is independent per sample: every stage
    // runs once over the frame as a batch core, its output columns feeding
    // the later stages' inputs; what no stage produces is the constant row.
    const base = this.base();
    for (const s of this.beam) {
      const core = stages[s].batch;
      if (core.rows !== S) throw new Error(`${s}: batch core of ${core.rows} rows, frame of ${S}`);
      for (const n of core.inputs) { const view = core.input(n); n in cols ? view.set(cols[n]) : view.fill(base[n]); }
      core.run();
      for (const n of core.outputs) cols[n] = core.output(n);
    }
    const hit = new Float64Array(WANT.length * S);
    for (let w = 0; w < WANT.length; w++) { const c = cols[WANT[w]]; for (let k = 0; k < S; k++) hit[w * S + k] = finite(c[k]); }
    return hit;
  }

  // The draw worker's half: deposit every batch of landings (texel law over a
  // window around each landing), then step the phosphor once over the time
  // they span, only where the beam landed or the screen still glows.
  // Batches are consecutive frames, oldest first; `joined` says the first
  // follows the last deposit without a gap (false after dropped frames, so
  // no sweep is drawn across the gap). Leaves this.dirty (the texels whose
  // shown value may have changed) and returns this.lum.
  deposit(batches, joined = true) {
    const { S, G, T, stages } = this;
    const dt = this.params.dt, W = WANT.length, nb = batches.length;
    const { energy, when, mark, lum } = this;
    const col = Object.fromEntries(WANT.map((n, w) => [n, w * S]));
    // The window reaches 4 sigma of the widest spot. The oblique stretch
    // lengthens the spot along one axis by 1/cos_incidence (crt_screen.py:
    // the stretch matrix's eigenvalue), so that is the bound used. No floor
    // of one texel: a spot of 0.4 texel floored to sigma = 1 texel made a
    // 9x9 window where 5x5 reaches 4 sigma, and half the rows deposited
    // under 1e-12 of the peak (measured on v6, 2026-12-09).
    let sig = 0;
    for (const hit of batches) for (let k = 0; k < S; k++) {
      const c = hit[col.cos_incidence + k];
      sig = Math.max(sig, Math.max(hit[col.sigma_x + k], hit[col.sigma_y + k]) / (c > 0 ? c : 1));
    }
    const r = Math.max(1, Math.min(MAX_WINDOW, Math.ceil((4 * sig) / T)));
    // Every (landing, window texel) pair is one row of the texel law, written
    // straight into the batch kernel's columns; one call per full batch.
    const tex = stages.crt_texel.batch, cap = tex.rows, touched = [];
    const tb = this.base();
    const ROW = [...WANT, "texel_x", "texel_y", "screen_previous_x", "screen_previous_y"];
    for (const k of tex.inputs) if (!ROW.includes(k)) tex.input(k).fill(tb[k]);
    const inCol = WANT.map(n => tex.input(n)), tx = tex.input("texel_x"), ty = tex.input("texel_y");
    const px0 = tex.input("screen_previous_x"), py0 = tex.input("screen_previous_y");
    const got = tex.output("texel_energy"), rowIdx = new Int32Array(cap), rowT = new Float64Array(cap);
    let n = 0;
    const flush = () => {
      if (!n) return;
      tex.run();
      for (let j = 0; j < n; j++) {
        const idx = rowIdx[j], e = finite(got[j]);
        if (!mark[idx]) { mark[idx] = 1; touched.push(idx); }
        energy[idx] += e; when[idx] += e * rowT[j];
      }
      n = 0;
    };
    // The window is the capsule around the segment from the previous landing
    // to this one: the texels within r of it (a point when there is none).
    let previous = joined ? this.previousLanding : null, longSteps = 0;
    batches.forEach((hit, b) => {
      for (let k = 0; k < S; k++) {
        const x1 = hit[col.screen_x + k], y1 = hit[col.screen_y + k];
        if (!(hit[col.deposited_energy + k] > 0)) { previous = null; continue; }
        let [x0, y0] = previous || [x1, y1];
        previous = [x1, y1];
        const fx1 = x1 / T + G / 2, fy1 = y1 / T + G / 2;
        let fx0 = x0 / T + G / 2, fy0 = y0 / T + G / 2;
        if (Math.hypot(fx1 - fx0, fy1 - fy0) > MAX_SWEEP) { longSteps++; x0 = x1; y0 = y1; fx0 = fx1; fy0 = fy1; }
        const vx = fx1 - fx0, vy = fy1 - fy0, vv = vx * vx + vy * vy, reach = (r + 0.5) * (r + 0.5);
        const t = (b * S + k) * dt;
        const ylo = Math.max(0, Math.floor(Math.min(fy0, fy1)) - r), yhi = Math.min(G - 1, Math.floor(Math.max(fy0, fy1)) + r);
        const xlo = Math.max(0, Math.floor(Math.min(fx0, fx1)) - r), xhi = Math.min(G - 1, Math.floor(Math.max(fx0, fx1)) + r);
        for (let py = ylo; py <= yhi; py++) {
          for (let px = xlo; px <= xhi; px++) {
            const cx = px + 0.5 - fx0, cy = py + 0.5 - fy0;   // texel centre from the segment's start
            const u = vv > 0 ? Math.min(1, Math.max(0, (cx * vx + cy * vy) / vv)) : 0;
            const ex = cx - u * vx, ey = cy - u * vy;
            if (ex * ex + ey * ey > reach) continue;
            for (let w = 0; w < W; w++) inCol[w][n] = hit[w * S + k];
            px0[n] = x0; py0[n] = y0;
            tx[n] = (px + 0.5 - G / 2) * T; ty[n] = (py + 0.5 - G / 2) * T;
            rowIdx[n] = py * G + px; rowT[n] = t;
            if (++n === cap) flush();
          }
        }
      }
    });
    this.previousLanding = previous;
    this.longSteps = longSteps;
    flush();
    this.window = r;
    const dirty = [];
    if (!this.persist) {   // raw monitor: the mean deposit of these frames
      for (const i of this.shown) if (!mark[i]) { lum[i] = 0; dirty.push(i); }
      for (const i of touched) { lum[i] = energy[i] / nb; dirty.push(i); }
      this.shown = touched;
    } else {
      // The phosphor law over the dirty texels as one batch call, after one
      // call that catches sleeping texels up over their dark time.
      const FI = nb * S * dt, ph = stages.crt_phosphor.batch, base = this.base();
      const PER_ROW = ["fast_population", "slow_population", "dose", "texel_energy", "hit_time", "frame_interval"];
      for (const k of ph.inputs) if (!PER_ROW.includes(k)) ph.input(k).fill(base[k]);
      const P = ["fast_population", "slow_population", "dose", "texel_energy", "hit_time", "frame_interval"]
        .map(n => ph.input(n));
      const [pf, ps, pd, pe, pt, pi] = P;
      const of = ph.output("fast_population_next"), os = ph.output("slow_population_next");
      const od = ph.output("dose_next"), ol = ph.output("luminance");
      for (const i of this.liveList) { dirty.push(i); mark[i] |= 2; }
      for (const i of touched) if (!(mark[i] & 2)) dirty.push(i);
      const sweep = (list, row) => {   // one call over `list`; row(i, j) fills row j
        for (let a = 0; a < list.length; a += ph.rows) {
          const part = list.slice(a, a + ph.rows);
          part.forEach((i, j) => { pf[j] = this.fast[i]; ps[j] = this.slow[i]; pd[j] = this.dose[i]; row(i, j); });
          ph.run();
          part.forEach((i, j) => { this.fast[i] = of[j]; this.slow[i] = os[j]; this.dose[i] = od[j]; lum[i] = ol[j]; });
        }
      };
      const owed = dirty.filter(i => this.clock > this.last[i] && (this.fast[i] > 0 || this.slow[i] > 0));
      sweep(owed, (i, j) => { pe[j] = 0; pt[j] = 0; pi[j] = this.clock - this.last[i]; });
      sweep(dirty, (i, j) => {
        const e = mark[i] & 1 ? energy[i] : 0;
        pe[j] = e; pt[j] = e > 0 ? when[i] / Math.max(e, 1e-300) : 0; pi[j] = FI;
        this.last[i] = this.clock + FI;
      });
      this.clock += FI;
    }
    for (const i of touched) { energy[i] = 0; when[i] = 0; }
    for (const i of dirty) mark[i] = 0;
    this.dirty = dirty;
    return lum;
  }

  // Both halves in one thread (the desktop launcher's frame; Node checks).
  frame(left, right) { return this.deposit([this.simulate(left, right)]); }

  // The launcher's display: 99.9th-percentile peak with slow decay, gamma 0.55,
  // green phosphor with a little white in the hot core. Only the shown
  // (non-zero) texels can set the percentile, so only they are ranked. The
  // whole image is repainted when the scale has moved more than 5%; otherwise
  // only the rectangle around this pass's dirty texels. A persistent texel
  // whose colour rounds to black at this scale goes to sleep (lum 0).
  // Returns {x, y, w, h, rgba}: a rectangle of the image, top row first.
  paint() {
    const G = this.G, lum = this.lum, dirty = this.dirty;
    const values = dirty.map(i => lum[i]).filter(v => v > 0).sort((a, b) => b - a);
    const rank = G * G - 1 - Math.floor(0.999 * (G * G - 1));
    const p = values.length > rank ? values[rank] : 0;
    this.peak = Math.max(this.peak * 0.97, p, 1e-30);
    let x0 = 0, y0 = 0, x1 = G - 1, y1 = G - 1;
    if (Math.abs(this.peak / (this.shownPeak || 1e-300) - 1) > 0.05) this.shownPeak = this.peak;
    else if (!dirty.length) return null;
    else {
      x0 = G; y0 = G; x1 = -1; y1 = -1;
      for (const i of dirty) { const x = i % G, y = G - 1 - ((i / G) | 0);
        if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
    }
    const scale = this.knobs.exposure / this.shownPeak;
    if (this.persist) {   // the dimmest value that still shows at this scale
      const floor = (0.5 / 255) ** (1 / 0.55) / scale, live = [];
      for (const i of dirty) if (lum[i] >= floor) { this.live[i] = 1; live.push(i); } else { this.live[i] = 0; lum[i] = 0; }
      this.liveList = live;
    }
    const w = x1 - x0 + 1, h = y1 - y0 + 1, rgba = new Uint8ClampedArray(w * h * 4);
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
      const v = Math.min(1, Math.max(0, lum[(G - 1 - y) * G + x] * scale)) ** 0.55;
      const o = ((y - y0) * w + (x - x0)) * 4, rb = v ** 3 * 150;
      rgba[o] = rb; rgba[o + 1] = v * 255; rgba[o + 2] = rb; rgba[o + 3] = 255;
    }
    return { x: x0, y: y0, w, h, rgba };
  }
}
