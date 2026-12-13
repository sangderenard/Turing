// The processes one thread hosts, and the edges they read and write.
//
// An edge is a bounded FIFO of frame packets with one writer. When both its
// ends are on this thread it is a queue here; otherwise it is a
// MessagePort: the writer posts each packet (transferred, not copied) and
// the reader posts back one credit for each packet it takes. A writer holds
// `CAPACITY` credits, less one for each silent packet an edge is primed with, and
// spends one per packet: with none left it waits, so no edge holds more than
// CAPACITY packets and the network runs at the pace of its slowest reader.
//
// What sets the pace: a process that writes no edge (a terminal: the
// speakers, a scope feeding nothing) runs at real time, by the credits of
// the audio worklet it plays into, or by the clock until it has one. Every
// other process runs as soon as what it reads has arrived and what it writes
// has room. With `paced: false` (a check in Node) terminals run at once.
//
// Power: a machine switched off has no process: its laws stop and its state
// is gone. What it writes carries silence and what it reads is drained, so
// the rest of the network keeps running; a screen it feeds gets landings
// with no beam, so its phosphor fades. Switched on, it is built afresh with
// the settings and media it was last given (the knobs keep their places;
// what the circuit held does not).

import { Process } from "./bench_core.js";

export const CAPACITY = 3;
export const AUDIO_CAPACITY = 4;
const BUDGET_MS = 12;

export class Host {
  constructor(pkg, kinds, placements, rate, { paced = true, post = () => {}, limit = Infinity, observe = null,
    crossings = [] } = {}) {
    this.pkg = pkg; this.rate = rate; this.paced = paced; this.post = post; this.limit = limit; this.observe = observe;
    // the columns this host's processes hand to another canvas: [{placement, column}]
    this.crossings = crossings.filter(c => placements.includes(c.placement)); this.crossedAt = 0;
    this.period = (pkg.frame / rate) * 1000;
    this.kinds = kinds;
    this.processes = new Map(placements.map(p => [p, new Process(pkg, kinds, p, rate)]));
    this.given = new Map(placements.map(p => [p, { settings: new Map(), media: new Map() }]));
    this.wiring = new Map();         // placement -> {inputs, outputs}
    this.edges = new Map();
    this.audio = new Map();          // placement -> {channel: {port, credits}}
    this.screen = null;              // port to the draw worker
    this.due = new Map();            // terminal -> next frame time (ms)
    this.frames = new Map(placements.map(p => [p, 0])); this.total = new Map(placements.map(p => [p, 0]));
    this.busyMs = 0; this.scheduled = false; this.displayAt = 0;
    // run again as soon as the thread is free: a message to itself, not
    // setTimeout(0), which browsers hold back 4 ms once it repeats
    this.tick = new MessageChannel();
    this.tick.port1.onmessage = () => this.pump();
  }

  close() { this.tick.port1.close(); this.tick.port2.close(); }

  // `edges` every edge with an end here; `ports` {edgeId: MessagePort} for
  // those whose other end is elsewhere. Packets in flight are dropped.
  // An edge primed with more than CAPACITY silent packets is refused, before
  // anything is rewired: it would start holding more than CAPACITY packets,
  // with its writer owing credits it never had.
  wire(edges, ports = {}) {
    for (const spec of edges)
      if ((spec.primed || 0) > CAPACITY)
        throw new Error(`edge ${spec.id} is primed with ${spec.primed} packets; an edge holds at most ${CAPACITY}`);
    for (const e of this.edges.values()) if (e.port) e.port.onmessage = null;
    this.edges = new Map();
    for (const spec of edges) {
      const e = { ...spec, queue: [], credits: CAPACITY, port: ports[spec.id] || null,
        reader: this.processes.has(spec.to.placement), writer: this.processes.has(spec.from.placement) };
      for (let k = 0; k < (spec.primed || 0); ++k) {
        if (e.reader) e.queue.push(new Float64Array(this.pkg.frame));
        if (e.writer) e.credits -= 1;
      }
      if (e.port) e.port.onmessage = ({ data }) => {
        if (data.credit) e.credits += data.credit;
        else if (data.packet) e.queue.push(data.packet);
        this.schedule();
      };
      this.edges.set(e.id, e);
    }
    for (const [p, proc] of this.processes) {
      const inputs = {}, outputs = {};
      for (const e of this.edges.values()) {
        if (e.to.placement === p) inputs[e.to.column] = e.id;
        if (e.from.placement === p) outputs[e.id] = e.from.column;
      }
      this.wiring.set(p, { inputs, outputs });
      if (!proc.off) proc.wire(inputs, outputs);
      proc.ins = [...new Set(Object.values(inputs))].map(id => this.edges.get(id));
      proc.outs = Object.keys(outputs).map(id => this.edges.get(id));
    }
    this.schedule();
  }

  set(p, column, value) {
    this.given.get(p)?.settings.set(column, value);
    const proc = this.processes.get(p);
    if (proc && !proc.off) proc.set(column, value);
  }

  load(p, name, medium) {
    this.given.get(p)?.media.set(name, medium);
    const proc = this.processes.get(p);
    if (proc && !proc.off) proc.load(name, medium);
  }

  power(p, on) {
    const proc = this.processes.get(p);
    if (!proc || on === !proc.off) return;
    if (!on) {
      const displays = {};
      for (const k of Object.keys(this.lastDisplays || {})) if (k.startsWith(`${p}/`)) displays[k] = 0;
      this.processes.set(p, { off: true, ins: proc.ins, outs: proc.outs, audio: [],
        hitLength: proc.screen ? proc.screen.landing.length * proc.S : 0, displays });
    } else {
      const fresh = new Process(this.pkg, this.kinds, p, this.rate), given = this.given.get(p);
      for (const [c, v] of given.settings) fresh.set(c, v);
      for (const [n, m] of given.media) fresh.load(n, m);
      const w = this.wiring.get(p);
      if (w) fresh.wire(w.inputs, w.outputs);
      fresh.ins = proc.ins; fresh.outs = proc.outs;
      this.processes.set(p, fresh);
    }
    this.due.delete(p);
    this.schedule();
  }

  playInto(placement, channel, port) {
    const sinks = this.audio.get(placement) || {};
    sinks[channel] = { port, credits: AUDIO_CAPACITY };
    port.onmessage = ({ data }) => { if (data.credit) { sinks[channel].credits += data.credit; this.schedule(); } };
    this.audio.set(placement, sinks);
    this.schedule();
  }

  // the computer's speakers stopped taking frames (the audio context was
  // suspended or closed): the speakers go back to the clock
  stopPlaying() {
    for (const sinks of this.audio.values()) for (const s of Object.values(sinks)) s.port.onmessage = null;
    this.audio.clear();
    this.schedule();
  }

  // can this process run a frame now? (and, if the clock paces it, when)
  ready(p, proc, now) {
    if (this.total.get(p) >= this.limit) return false;
    for (const e of proc.ins) if (!e.queue.length) return false;
    for (const e of proc.outs) if (e.credits <= 0) return false;
    if (!this.paced || proc.outs.length) return true;
    const sinks = this.audio.get(p);
    if (sinks && proc.audio.length) return proc.audio.every(a => sinks[a.channel] && sinks[a.channel].credits > 0);
    let due = this.due.get(p) ?? now;
    if (now - due > 4 * this.period) due = now;          // fell behind (a hidden tab): start over
    if (now < due) return false;
    this.due.set(p, due + this.period);
    return true;
  }

  run(p, proc) {
    const packets = {};
    for (const e of proc.ins) {
      packets[e.id] = e.queue.shift();
      if (e.writer) e.credits += 1; else e.port.postMessage({ credit: 1 });
    }
    const out = proc.off ? this.silence(proc) : proc.frame(packets);
    for (const e of proc.outs) {
      const packet = out.packets[e.id];
      e.credits -= 1;
      if (e.reader) e.queue.push(packet); else e.port.postMessage({ packet }, [packet.buffer]);
    }
    if (out.hit && this.screen) this.screen.postMessage({ placement: p, hit: out.hit }, [out.hit.buffer]);
    const sinks = this.audio.get(p);
    for (const a of out.audio) {
      const sink = sinks && sinks[a.channel];
      if (sink) { sink.credits -= 1; sink.port.postMessage({ samples: a.samples }, [a.samples.buffer]); }
    }
    if (this.observe) this.observe(p, out);
    this.lastDisplays = { ...this.lastDisplays, ...out.displays };
    this.frames.set(p, this.frames.get(p) + 1); this.total.set(p, this.total.get(p) + 1);
    return out;
  }

  // each crossing column's latest value: {"placement/column": value} (a switched-off machine hands nothing)
  crossed() {
    const values = {};
    for (const c of this.crossings) {
      const proc = this.processes.get(c.placement);
      if (proc && !proc.off) values[`${c.placement}/${c.column}`] = proc.store[proc.col(proc.resolve(c.column))];
    }
    return values;
  }

  // what a switched-off machine writes: silence, a beam that is off, and
  // its moving parts at rest
  silence(proc) {
    const packets = {};
    for (const e of proc.outs) packets[e.id] = new Float64Array(this.pkg.frame);
    const out = { packets, hit: proc.hitLength ? new Float64Array(proc.hitLength) : null, audio: [], displays: proc.displays };
    proc.displays = {};
    return out;
  }

  // Run every ready process until none is, or the thread's budget is spent.
  pump() {
    this.scheduled = false;
    const t0 = performance.now();
    let ran = true;
    while (ran && performance.now() - t0 < BUDGET_MS) {
      ran = false;
      const now = performance.now();
      for (const [p, proc] of this.processes) if (this.ready(p, proc, now)) { this.run(p, proc); ran = true; }
    }
    this.busyMs += performance.now() - t0;
    if (t0 - this.displayAt > 50 && this.lastDisplays) { this.post({ type: "displays", values: this.lastDisplays }); this.displayAt = t0; }
    if (this.crossings.length && t0 - this.crossedAt > 20) { this.post({ type: "crossing", values: this.crossed() }); this.crossedAt = t0; }
    if (ran) this.schedule();
    else if (this.paced && this.due.size) {
      const next = Math.min(...this.due.values()) - performance.now();
      if (next > 0) { this.scheduled = true; setTimeout(() => this.pump(), next); }
      else this.schedule();
    }
  }

  schedule() {
    if (this.scheduled) return;
    this.scheduled = true;
    this.tick.port2.postMessage(0);
  }
}
