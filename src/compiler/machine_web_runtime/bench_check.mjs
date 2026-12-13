// Runs a built bench page's network in Node (no browser): every compiled
// stage loads, the instruments run as processes over their cables, and the
// result does not depend on how the processes are spread over threads.
// The network runs twice for `frames` frames: all its processes on one
// host, then every machine on a host of its own, joined by MessageChannels,
// as the page gives every machine a worker of its own. What reaches the screen and the speakers must
// be the same, sample for sample.
// Every other canvas (the rack's power) runs too, on hosts of its own at its own frame (one sample a tick): each
// machine's fields after its ticks are checked against a reference (lines "<canvas>:<placement> <column> <value>",
// the same file Nodus's machine_bench_test --expect reads) when one is given.
// usage: node bench_check.mjs <page folder> [frames] [expect file]
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const dir = process.argv[2], frames = Number(process.argv[3] || 24);
const { loadKinds, network, canvasCables, canvasPackage, canvasSteps, canvasWithCables, selections, startingCables } = await import(pathToFileURL(join(dir, "bench_core.js")).href);
const { Host } = await import(pathToFileURL(join(dir, "bench_host.js")).href);
const bytes = f => readFile(join(dir, f)).then(b => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
const pkg = JSON.parse(await readFile(join(dir, "bench.json"), "utf8"));
const canvasText = await readFile(join(dir, pkg.kpn.canvas), "utf8");
if (pkg.steps) throw new Error("bench.json says which laws run; only the canvas may");
canvasSteps(pkg, canvasText);
const { loadStages, Scope } = await import(pathToFileURL(join(dir, pkg.screens[0].draw)).href);
const model = JSON.parse((await readFile(join(dir, "index.html"), "utf8")).match(/<script[^>]*id="abstract-ui-model"[^>]*>([\s\S]*?)<\/script>/)[1]);
const fail = m => { console.error("FAIL", m); process.exit(1); };
const rate = 48000, S = pkg.frame, sc = pkg.screens[0];
const kinds = await loadKinds(pkg, bytes);
const edges = network(pkg, model.cables);
// the canvas a C++ (Nodus) host reads makes the same network as the page's cables
const fromCanvas = network(pkg, canvasCables(pkg, canvasText));
// the page's cables are the canvas's edges: writing the canvas's own cables back gives the same canvas
const edgesOf = t => t.split(/\r?\n/).filter(l => l.startsWith("EDGE ")).sort().join("\n");
if (edgesOf(canvasWithCables(pkg, canvasText, canvasCables(pkg, canvasText))) !== edgesOf(canvasText))
  throw new Error("the canvas's cables do not write back as its edges");
const unplugged = canvasWithCables(pkg, canvasText, canvasCables(pkg, canvasText).slice(1));
if (edgesOf(unplugged).split("\n").length !== edgesOf(canvasText).split("\n").length - 1)
  throw new Error("unplugging a cable does not remove its edge");
console.log(`canvas: ${canvasCables(pkg, canvasText).length} cables are its edges, port to port`);
// The canvas is the wiring a page starts with, whatever the page's own defaults say: a page that disagrees (one cable
// missing, one extra, a ground lead) starts with the canvas's edges and its ground lead, and its first wiring is the
// canvas's; a repatch then writes the page's cables back.
{
  const ground = model.cables.find(c => !(c.from in pkg.kpn.contacts) || !(c.to in pkg.kpn.contacts));
  const fromCanvas = canvasCables(pkg, canvasText);
  const extra = { identity: "extra", from: fromCanvas[0].from, to: fromCanvas[1].to, carries: "x" };
  const disagreeing = [...model.cables.filter(c => !(c.from === fromCanvas[0].from && c.to === fromCanvas[0].to)), extra];
  const start = startingCables(pkg, canvasText, disagreeing);
  const keyed = cs => cs.filter(c => c.from in pkg.kpn.contacts && c.to in pkg.kpn.contacts).map(c => `${c.from}>${c.to}`).sort().join(" ");
  if (keyed(start) !== keyed(fromCanvas)) fail("a page starts with its own cables, not the canvas's");
  if (ground && !start.some(c => c.identity === ground.identity)) fail("a page's ground lead is lost at start");
  if (edgesOf(canvasWithCables(pkg, canvasText, start)) !== edgesOf(canvasText)) fail("the first wiring is not the canvas's");
  const repatched = start.filter(c => c !== start[0]);
  if (edgesOf(canvasWithCables(pkg, canvasText, repatched)).split("\n").length !== edgesOf(canvasText).split("\n").length - 1)
    fail("a repatch does not write the page's cables");
  console.log(`start: the canvas's ${fromCanvas.length} cables over a page that disagrees${ground ? ", its ground lead kept" : ""}; a repatch writes back`);
}
const ids = es => es.map(e => `${e.id}${e.primed ? "*" : ""}`).sort().join(" ");
if (ids(fromCanvas) !== ids(edges)) fail(`the canvas's network differs from the page's:\n${ids(fromCanvas)}\n${ids(edges)}`);
console.log(`canvas: ${fromCanvas.length} FIFOs between ${Object.keys(pkg.instances).length} modules, as the page wires them`);
// only an edge into a delayed input is primed; take the delays away and a loop through one is refused
for (const e of edges) {
  const into = Object.values(pkg.sockets).find(s => s.placement === e.to.placement && s.column === e.to.column);
  if ((e.primed || 0) !== ((into && into.delay_frames) || 0)) fail(`${e.id} is primed ${e.primed}, its input delays ${into && into.delay_frames}`);
}
if (edges.some(e => e.primed)) {
  const undelayed = { ...pkg, sockets: Object.fromEntries(Object.entries(pkg.sockets).map(([k, s]) => [k, { ...s, delay_frames: 0 }])) };
  // only the loop refusal counts as refused: any other error is a failure, not a pass
  let refused = false;
  try { network(undelayed, canvasCables(pkg, canvasText)); }
  catch (err) {
    if (!/loop with no delayed input/.test(String(err && err.message))) fail(`the undelayed network threw: ${err && err.message}`);
    refused = true;
  }
  if (!refused) console.log("delayed inputs: none of them closes a loop");
  else console.log("delayed inputs: their loop is refused without them");
}
// an edge holds at most CAPACITY packets. A host takes an edge primed with exactly that: its local writer starts with
// no credits and its local reader with CAPACITY packets queued. It refuses one primed with more before it rewires
// anything: the edges it had, their credits, queues and port handlers stay as they were.
{
  const { CAPACITY } = await import(pathToFileURL(join(dir, "bench_host.js")).href);
  // an edge between two machines: the reader-elsewhere host below leaves out the reader's placement, writer kept
  const first = edges.find(e => e.from.placement !== e.to.placement);
  if (!first) fail("primed edges: the network has no edge between two machines to probe");
  const primed = n => edges.map(e => e === first ? { ...e, primed: n } : e);
  const refused = (host, why) => {
    const had = host.edges, kept = [...had.values()].map(e => [e, e.credits, e.queue.length, e.port && e.port.onmessage]);
    let over = null;
    try { host.wire(primed(CAPACITY + 1)); } catch (err) { over = String(err && err.message); }
    if (!over || !/holds at most/.test(over)) fail(`${why}: an edge primed with ${CAPACITY + 1} packets is taken (${over})`);
    if (host.edges !== had || kept.some(([e, c, q, h]) => had.get(e.id) !== e || e.credits !== c || e.queue.length !== q ||
      (e.port && e.port.onmessage !== h))) fail(`${why}: a refused rewire changed the edges the host had`);
  };
  const local = new Host(pkg, kinds, Object.keys(pkg.instances), rate, { paced: false, limit: 0 });
  local.wire(primed(CAPACITY));
  const full = local.edges.get(first.id);
  if (!full.writer || !full.reader || full.credits !== 0 || full.queue.length !== CAPACITY)
    fail(`an edge primed with ${CAPACITY} packets: writer ${full.writer} with ${full.credits} credits, reader ${full.reader} with ${full.queue.length} queued`);
  refused(local, "both ends here");
  local.close();
  // the reader elsewhere, across a port: the writer's port handler survives a refused rewire
  const channel = new MessageChannel();
  const writing = new Host(pkg, kinds, Object.keys(pkg.instances).filter(p => p !== first.to.placement), rate, { paced: false, limit: 0 });
  writing.wire(primed(CAPACITY), { [first.id]: channel.port1 });
  const out = writing.edges.get(first.id);
  if (!out.writer || out.reader || out.credits !== 0 || !out.port.onmessage)
    fail(`an edge primed with ${CAPACITY} packets to a reader elsewhere: ${out.credits} credits, handler ${!!out.port.onmessage}`);
  refused(writing, "reader elsewhere");
  writing.close(); channel.port1.close(); channel.port2.close();
  console.log(`primed edges: ${CAPACITY} taken (writer 0 credits, reader ${CAPACITY} queued); ${CAPACITY + 1} refused, the edges kept`);
}
const tone = { kind: "audio", rate: 48000, channels: [0, 1].map(c =>
  Float32Array.from({ length: 48000 }, (_, i) => 0.5 * Math.sin(2 * Math.PI * (440 + 110 * c) * i / 48000))) };
const card = { kind: "image", width: 4, height: 4, channels: [0, 1, 2, 3].map(() => new Float32Array(16).fill(1)) };
console.log(`${Object.keys(pkg.compiled).length} stages; ${Object.keys(pkg.instances).length} processes; ${edges.length} edges`,
  `(${edges.filter(e => e.primed).length} primed)`);

// `off`: placements switched off from the start; `cycle`: every machine
// switched off and on again before it runs (a fresh process, its settings
// and media given back)
async function run(groups, { off = [], cycle = false } = {}) {
  const seen = { hits: [], audio: {}, ms: 0 };
  const hosts = groups.map(placements => new Host(pkg, kinds, placements, rate, {
    paced: false, limit: frames,
    observe(p, out) {
      if (out.hit) seen.hits.push(Float64Array.from(out.hit));
      for (const a of out.audio) (seen.audio[a.channel] ||= []).push(Float32Array.from(a.samples));
    },
  }));
  const hostOf = new Map(hosts.flatMap(h => [...h.processes.keys()].map(p => [p, h])));
  for (const h of hosts) for (const [n, v] of Object.entries(model.settings)) {
    const [p, c] = n.split("/");
    if (!h.processes.has(p) || typeof v !== "number") continue;
    if (c === "power") h.power(p, v >= 0.5); else h.set(p, c, v);
  }
  hostOf.get("sampler").load("sampler", "sampler/frame_store", card);
  // a sound on the sampler's floppy, playing: the speakers' source
  hostOf.get("sampler").load("sampler", "sampler/sample", tone);
  hostOf.get("sampler").set("sampler", "play", 1);
  if (cycle) for (const [p, h] of hostOf) { h.power(p, false); h.power(p, true); }
  for (const p of off) hostOf.get(p).power(p, false);
  const plan = new Map(hosts.map(h => [h, { edges: [], ports: {} }]));
  for (const e of edges) {
    const a = hostOf.get(e.from.placement), b = hostOf.get(e.to.placement);
    plan.get(a).edges.push(e);
    if (a === b) continue;
    plan.get(b).edges.push(e);
    const ch = new MessageChannel();
    plan.get(a).ports[e.id] = ch.port1; plan.get(b).ports[e.id] = ch.port2;
  }
  const t0 = performance.now();
  for (const [h, w] of plan) h.wire(w.edges, w.ports);
  // until every process has run its frames
  await new Promise(done => {
    const look = () => hosts.every(h => [...h.total.values()].every(n => n >= frames)) ? done() : setTimeout(look, 5);
    look();
  });
  seen.ms = performance.now() - t0;
  for (const h of hosts) for (const e of h.edges.values()) e.port?.close();
  for (const h of hosts) h.close();
  return seen;
}

const all = Object.keys(pkg.instances);
const one = await run([all]);
const each = await run(all.map(p => [p]));
console.log(`one host: ${frames} frames in ${one.ms.toFixed(0)} ms, ${((frames * S / rate) * 1000 / one.ms * 100).toFixed(0)}% of real time on one thread`);

// the same on one thread and on a thread per machine
const same = (a, b) => a.length === b.length && a.every((x, i) => x.length === b[i].length && x.every((v, k) => Object.is(v, b[i][k])));
if (!same(one.hits, each.hits)) fail("the screen differs between one host and a host per machine");
for (const ch of Object.keys(one.audio)) if (!same(one.audio[ch], each.audio[ch])) fail(`speaker ${ch} differs between one host and a host per machine`);
console.log(`one host and a host per machine (${all.length}): identical landings and audio`);

// power: switched off and on again, every machine runs as before (built
// afresh with what it was given); the scope switched off, the network runs
// on with its beam off; the machine feeding the speakers switched off, they
// go silent
const cycled = await run([all], { cycle: true });
if (!same(one.hits, cycled.hits)) fail("a power cycle changes the screen");
for (const ch of Object.keys(one.audio)) if (!same(one.audio[ch], cycled.audio[ch])) fail(`a power cycle changes speaker ${ch}`);
const dark = await run([all], { off: [sc.placement] });
if (dark.hits.length !== one.hits.length) fail("the scope switched off stopped the network");
if (dark.hits.some(h => h.some(v => v !== 0))) fail("the scope switched off still lands a beam");
const speakers = new Set(pkg.audio.map(a => a.column.split("__")[0]));   // "<placement>__<column>"
const feeder = edges.find(e => speakers.has(e.to.placement))?.from.placement;
const mute = await run([all], { off: [feeder] });
if (Object.values(mute.audio).some(fs => fs.some(f => f.some(v => v !== 0)))) fail(`${feeder} switched off still drives the speakers`);
console.log(`power: a cycled bench runs as before; the scope off, its beam goes; ${feeder} off, the speakers it feeds go quiet`);

// what it does: the beam lands and moves; the speakers sound
const scope = new Scope(await loadStages(sc.manifest, bytes), sc.manifest, sc.panel, rate);
scope.persist = true;
for (const [n, v] of Object.entries(model.settings)) { const [p, c] = n.split("/"); if (p === sc.placement && typeof v === "number") scope.knobs[c] = v; }
const e = sc.landing.indexOf("deposited_energy"), x = sc.landing.indexOf("screen_x");
let lit = 0, lo = Infinity, hi = -Infinity;
for (const hit of one.hits) {
  for (let k = 0; k < S; k++) if (hit[e * S + k] > 0) { lit++; lo = Math.min(lo, hit[x * S + k]); hi = Math.max(hi, hit[x * S + k]); }
  scope.deposit([hit]);
}
const peak = Object.fromEntries(Object.entries(one.audio).map(([c, fs]) => [c, Math.max(...fs.map(f => Math.max(...f.map(Math.abs))))]));
console.log(`lit landings ${lit} of ${one.hits.length * S}, x span ${((hi - lo) * 1000).toFixed(1)} mm, painted ${scope.dirty.length} texels;`,
  "audio peak", JSON.stringify(Object.fromEntries(Object.entries(peak).map(([c, v]) => [c, +v.toFixed(4)]))));
if (!(lit > 0)) fail("no landing deposited energy");
if (!(hi - lo > 0.005)) fail("the beam does not move across the screen");
if (!(Object.values(peak).length === 2 && Object.values(peak).every(v => v > 0))) fail("the speakers are silent");
// a drive's selections: a decode that finishes after a later choice of the
// same drive is dropped (choose A, then B; B decodes first, then A)
{
  const chosen = selections(), loaded = [];
  const later = () => { let done; const p = new Promise(r => (done = r)); return [p, done]; };
  const load = async (name, file, decoded) => { const current = chosen.begin(name); const f = await decoded; if (current()) loaded.push(`${name}:${f}`); };
  const [a, doneA] = later(), [b, doneB] = later(), [c, doneC] = later();
  const runs = [load("raster", "A", a), load("raster", "B", b), load("sampler", "S", c)];
  doneB("B"); doneC("S"); await Promise.resolve(); doneA("A");
  await Promise.all(runs);
  if (loaded.join() !== "raster:B,sampler:S") fail(`selections published ${loaded.join()}, not raster:B,sampler:S`);
  console.log("drive selections: a late earlier decode is dropped");
}
// every other canvas: its processes, one host and a host per machine, the same fields
const expectFile = process.argv[4];
for (const name of Object.keys(pkg.kpns || {})) {
  const cpkg = canvasPackage(pkg, name);
  canvasSteps(cpkg, await readFile(join(dir, cpkg.kpn.canvas), "utf8"));
  const ckinds = await loadKinds(cpkg, bytes, [...new Set(cpkg.steps.map(s => s.key))]);
  const cedges = network(cpkg, canvasCables(cpkg, await readFile(join(dir, cpkg.kpn.canvas), "utf8")));
  // the canvas settles over its ticks (each inlet reads the strip a tick late, and its load follows its volts): it
  // runs until the fields it is checked on are its settled ones
  const ticks = 64;
  const runCanvas = async groups => {
    const hosts = groups.map(ps => new Host(cpkg, ckinds, ps, rate, { paced: false, limit: ticks }));
    const of = new Map(hosts.flatMap(h => [...h.processes.keys()].map(p => [p, h])));
    const plan = new Map(hosts.map(h => [h, { edges: [], ports: {} }]));
    for (const e of cedges) {
      const a = of.get(e.from.placement), b = of.get(e.to.placement);
      plan.get(a).edges.push(e);
      if (a === b) continue;
      plan.get(b).edges.push(e);
      const ch = new MessageChannel();
      plan.get(a).ports[e.id] = ch.port1; plan.get(b).ports[e.id] = ch.port2;
    }
    const t0 = performance.now();
    for (const [h, w] of plan) h.wire(w.edges, w.ports);
    await new Promise(done => {
      const look = () => hosts.every(h => [...h.total.values()].every(n => n >= ticks)) ? done() : setTimeout(look, 5);
      look();
    });
    const ms = performance.now() - t0;
    // a column as the process reads it: an input lives in its edge's slot
    const field = (p, c) => { const proc = of.get(p).processes.get(p); return proc.store[proc.col(proc.resolve(c))]; };
    for (const h of hosts) for (const e of h.edges.values()) e.port?.close();
    for (const h of hosts) h.close();
    return { field, ms };
  };
  const ps = cpkg.kpn.modules;
  const oneC = await runCanvas([ps]), eachC = await runCanvas(ps.map(p => [p]));
  console.log(`${name}: ${ps.length} processes, ${cedges.length} edges; ${ticks} ticks on one host in ${oneC.ms.toFixed(0)} ms`);
  if (expectFile) {
    let checked = 0, worst = 0;
    for (const line of (await readFile(expectFile, "utf8")).split(/\r?\n/)) {
      const [who, column, want] = line.trim().split(/\s+/);
      if (!want || !who.startsWith(`${name}:`)) continue;
      const p = who.slice(name.length + 1), got = oneC.field(p, column), got2 = eachC.field(p, column);
      if (got !== got2) fail(`${name} ${p}/${column}: one host ${got}, a host per machine ${got2}`);
      const r = Math.abs(got - Number(want)) / Math.max(1, Math.abs(Number(want)));
      worst = Math.max(worst, r);
      console.log(`  ${p}/${column}: ${got} (reference ${want})`);
      if (!(r <= 1e-9)) fail(`${name} ${p}/${column}: ${got}, the reference ${want}`);
      checked++;
    }
    if (!checked) fail(`${expectFile}: no line for canvas ${name}`);
    console.log(`${name}: ${checked} fields checked, worst relative difference ${worst.toExponential(3)}`);
  }
}
console.log("bench check: ok");
