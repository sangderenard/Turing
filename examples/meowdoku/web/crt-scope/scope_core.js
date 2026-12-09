// The CRT scope's frame, as engine_toy's desktop launcher runs it
// (E:/SpeakToMe/temp/crt-scope/launcher/crt_scope_launcher.py, Scope.frame),
// over the law stages compiled to WebAssembly (stages.json). Pure: no DOM,
// runs in a worker or in Node.

const IO = 128;
const SEQ = ["crt_timebase", "crt_amplifiers", "crt_supply"];
const WANT = ["screen_x", "screen_y", "sigma_x", "sigma_y", "stretch_x", "stretch_y",
  "cos_incidence", "deposited_energy"];
const MAX_WINDOW = 8;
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
  }
  return stages;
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
    this.beam = this.order.filter(s => !SEQ.includes(s) && s !== "crt_texel" && s !== "crt_phosphor");
    this.S = panel.samples; this.G = panel.grid; this.T = panel.span / panel.grid;
    const dt = 1 / rate;   // one law step per audio sample
    this.params = { ...panel.params, dt, sample_interval: dt, frame_interval: this.S * dt };
    this.controls = panel.controls;
    this.knobs = {};
    for (const [k] of this.controls) if (k in this.params) this.knobs[k] = this.params[k];
    Object.assign(this.knobs, { audio_gain: 0.6, h_sweep: 0.7, exposure: 1.0 });
    this.freeRun = true; this.xy = false; this.persist = false;
    this.state = { mode: 0, phase: 0, x_plate: 0, x_plate_rate: 0, y_plate: 0, y_plate_rate: 0,
      anode_voltage: this.params.anode_voltage };
    // One plain pass of every stage over the parameters, so every column
    // the arena holds is sensible before the first frame (the launcher's load).
    this.seed = { ...this.params };
    for (const s of this.order) run(stages[s], this.seed);
    this.seqOut = SEQ.flatMap(s => stages[s].outputs.map(([n]) => n));
    this.peak = 1e-30;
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
    this.shown = []; this.dirty = []; this.shownPeak = 0;
  }

  // The arena's constant columns: the tube's parameters, then the knobs.
  base() {
    const row = { ...this.seed };
    for (const [k, v] of Object.entries(this.knobs)) if (k in row) row[k] = v;
    // The yoke law has no zero-field branch (it divides by |B|): 1 nA residual.
    if (Math.abs(this.knobs.h_current) < 1e-9 && Math.abs(this.knobs.v_current) < 1e-9) row.h_current = 1e-9;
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

  // left, right: Float32Array of S+1 audio samples. One frame of the law,
  // timebase to landing, sample by sample: the landing columns (WANT) packed
  // as one Float64Array, column w at [w*S, (w+1)*S). The sim worker's half.
  simulate(left, right) {
    const { S, stages } = this;
    const row = this.base();
    const per = {}; for (const n of this.seqOut) per[n] = new Float64Array(S);
    const stateCols = {}; for (const n in this.state) stateCols[n] = new Float64Array(S);
    const slope = this.knobs.trigger_slope;
    const trig = k => (this.freeRun ? (k % 2 === 0 ? -1 : 1) * slope : left[k]);
    let prev = trig(0);
    for (let k = 0; k < S; k++) {
      const now = trig(k + 1);
      row.signal = now; row.signal_previous = prev;
      for (const n in this.state) { row[n] = this.state[n]; stateCols[n][k] = this.state[n]; }
      for (const s of SEQ) run(stages[s], row);
      for (const n of this.seqOut) per[n][k] = row[n];
      this.state = { mode: row.mode_next, phase: row.phase_next, x_plate: row.x_plate_next,
        x_plate_rate: row.x_plate_rate_next, y_plate: row.y_plate_next,
        y_plate_rate: row.y_plate_rate_next, anode_voltage: row.anode_voltage_next };
      prev = now;
    }

    const beam = this.base();
    const g = this.knobs.audio_gain;
    const hit = new Float64Array(WANT.length * S);
    for (let k = 0; k < S; k++) {
      for (const n of this.seqOut) beam[n] = per[n][k];
      for (const n in stateCols) beam[n] = stateCols[n][k];
      let h = this.knobs.h_current + (this.xy ? g * right[k + 1] : this.knobs.h_sweep * per.sweep_drive[k]);
      const v = this.knobs.v_current + g * left[k + 1];
      if (Math.abs(h) < 1e-9 && Math.abs(v) < 1e-9) h = 1e-9;
      beam.h_current = h; beam.v_current = v;
      for (const s of this.beam) run(stages[s], beam);
      for (let w = 0; w < WANT.length; w++) hit[w * S + k] = finite(beam[WANT[w]]);
    }
    return hit;
  }

  // The draw worker's half: deposit every batch of landings (texel law over a
  // window around each landing), then step the phosphor once over the time
  // they span, only where the beam landed or the screen still glows.
  // Batches are consecutive frames, oldest first. Leaves this.dirty (the
  // texels whose shown value may have changed) and returns this.lum.
  deposit(batches) {
    const { S, G, T, stages } = this;
    const dt = this.params.dt, W = WANT.length, nb = batches.length;
    const { energy, when, mark, lum } = this;
    const col = Object.fromEntries(WANT.map((n, w) => [n, w * S]));
    let sig = T;
    for (const hit of batches) for (let k = 0; k < S; k++) sig = Math.max(sig, hit[col.sigma_x + k], hit[col.sigma_y + k]);
    const r = Math.min(MAX_WINDOW, Math.ceil((4 * sig) / T));
    const tex = stages.crt_texel, trow = this.base(), touched = [];
    batches.forEach((hit, b) => {
      for (let k = 0; k < S; k++) {
        if (!(hit[col.deposited_energy + k] > 0)) continue;
        for (let w = 0; w < W; w++) trow[WANT[w]] = hit[w * S + k];
        const ix = Math.floor(trow.screen_x / T + G / 2), iy = Math.floor(trow.screen_y / T + G / 2);
        const t = (b * S + k) * dt;
        for (let oy = -r; oy <= r; oy++) {
          const py = iy + oy; if (py < 0 || py >= G) continue;
          for (let ox = -r; ox <= r; ox++) {
            const px = ix + ox; if (px < 0 || px >= G) continue;
            trow.texel_x = (px + 0.5 - G / 2) * T; trow.texel_y = (py + 0.5 - G / 2) * T;
            run(tex, trow);
            const got = finite(trow.texel_energy), idx = py * G + px;
            if (!mark[idx]) { mark[idx] = 1; touched.push(idx); }
            energy[idx] += got; when[idx] += got * t;
          }
        }
      }
    });
    this.window = r;
    const dirty = [];
    if (!this.persist) {   // raw monitor: the mean deposit of these frames
      for (const i of this.shown) if (!mark[i]) { lum[i] = 0; dirty.push(i); }
      for (const i of touched) { lum[i] = energy[i] / nb; dirty.push(i); }
      this.shown = touched;
    } else {
      const FI = nb * S * dt, ph = stages.crt_phosphor, prow = this.base();
      const step = (i, e, at, interval) => {
        prow.fast_population = this.fast[i]; prow.slow_population = this.slow[i]; prow.dose = this.dose[i];
        prow.texel_energy = e; prow.hit_time = at; prow.frame_interval = interval;
        run(ph, prow);
        this.fast[i] = prow.fast_population_next; this.slow[i] = prow.slow_population_next;
        this.dose[i] = prow.dose_next;
        return prow.luminance;
      };
      for (const i of this.liveList) { dirty.push(i); mark[i] |= 2; }
      for (const i of touched) if (!(mark[i] & 2)) dirty.push(i);
      for (const i of dirty) {
        const owed = this.clock - this.last[i];   // a sleeping texel's dark time
        if (owed > 0 && (this.fast[i] > 0 || this.slow[i] > 0)) step(i, 0, 0, owed);
        const e = mark[i] & 1 ? energy[i] : 0;
        lum[i] = step(i, e, e > 0 ? when[i] / Math.max(e, 1e-300) : 0, FI);
        this.last[i] = this.clock + FI;
      }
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
