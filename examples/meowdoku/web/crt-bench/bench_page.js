// The bench's runtime on its machine page: the page (abstract_ui_machine_page)
// owns settings and cables; this module runs the instruments' laws from them.
// Every applied action is forwarded to the thread its instrument runs on; the scope's screen is
// painted into its screen region; the speakers play once the page is
// touched (a browser starts audio only on a gesture); the cones move.
import { network } from "./bench_core.js";

const RATE = 48000;

// Each instrument is a process of a Kahn network (bench_core.js), each cable
// an edge carrying frame packets. The processes are spread over a pool of
// worker threads; an edge between two threads is a MessageChannel of its
// own. Re-patching rebuilds the edges. One more worker draws the screen.

export async function attach(page) {
  const pkg = await fetch("bench.json").then(r => r.json());
  const worker = role => {
    const w = new Worker(new URL("bench_worker.js", import.meta.url), { type: "module" });
    w.onerror = e => page.status(`${role}: ${e.message}`);
    return w;
  };
  const numbers = () => Object.fromEntries(Object.entries(page.bench.settings).filter(([, v]) => typeof v === "number"));

  // the pool: the heaviest instruments first, each to the least loaded thread
  const placements = Object.keys(pkg.instances);
  const cost = p => pkg.steps.filter(s => s.placement === p && s.run !== "texel")
    .reduce((n, s) => n + (s.run === "frame" ? 4 : 1), 0);
  const asked = Number(new URLSearchParams(location.search).get("threads"));
  const threads = Math.max(1, Math.min(placements.length, asked || Math.max(2, (navigator.hardwareConcurrency || 4) - 2)));
  const shares = Array.from({ length: threads }, () => ({ placements: [], load: 0 }));
  for (const p of [...placements].sort((a, b) => cost(b) - cost(a))) {
    const share = shares.reduce((a, b) => (b.load < a.load ? b : a));
    share.placements.push(p); share.load += cost(p);
  }
  const hosts = shares.filter(s => s.placements.length).map((s, i) => ({ ...s, worker: worker(`thread ${i + 1}`) }));
  const hostOf = new Map(hosts.flatMap(h => h.placements.map(p => [p, h])));
  for (const h of hosts) h.worker.postMessage({ type: "init", role: "host", placements: h.placements, rate: RATE, settings: numbers() });

  // the cables: an edge within a thread is its queue; between two, a channel
  const wire = () => {
    const edges = network(pkg, page.bench.cables);
    const plan = new Map(hosts.map(h => [h, { edges: [], ports: {}, transfer: [] }]));
    for (const e of edges) {
      const a = hostOf.get(e.from.placement), b = hostOf.get(e.to.placement);
      plan.get(a).edges.push(e);
      if (a === b) continue;
      plan.get(b).edges.push(e);
      const ch = new MessageChannel();
      plan.get(a).ports[e.id] = ch.port1; plan.get(a).transfer.push(ch.port1);
      plan.get(b).ports[e.id] = ch.port2; plan.get(b).transfer.push(ch.port2);
    }
    for (const [h, w] of plan) h.worker.postMessage({ type: "wire", edges: w.edges, ports: w.ports }, w.transfer);
  };
  wire();

  // the screen: landings straight from the scope's thread to the draw worker
  const sc = pkg.screens[0], draw = worker("draw");
  if (sc) {
    const link = new MessageChannel();
    draw.postMessage({ type: "init", role: "draw", port: link.port2, rate: RATE, settings: numbers() }, [link.port2]);
    hostOf.get(sc.placement).worker.postMessage({ type: "screen", port: link.port1 }, [link.port1]);
  }
  const canvas = sc && [...document.querySelectorAll('[data-role="screen"] canvas')]
    .find(c => c.parentElement.dataset.identity.startsWith(`${sc.placement}/`));
  const g = canvas?.getContext("2d");
  let drawn = "";
  const speed = new Map();
  const report = () => {
    const laws = [...speed.values()];
    const worst = laws.length ? Math.min(...laws.map(s => s.realtime)) : 0;
    const busy = laws.length ? Math.max(...laws.map(s => s.busy)) : 0;
    page.status(`${hosts.length} threads · laws ${(100 * worst).toFixed(0)}% of real time · busiest thread ${(100 * busy).toFixed(0)}% · ${drawn}`);
  };
  draw.onmessage = ({ data: m }) => {
    if (m.type === "ready" && canvas) { canvas.width = canvas.height = m.grid; g.fillStyle = "#000"; g.fillRect(0, 0, m.grid, m.grid); }
    else if (m.type === "frame" && m.rect) {
      g.putImageData(new ImageData(m.rect.rgba, m.rect.w, m.rect.h), m.rect.x, m.rect.y);
      drawn = `draw ${m.ms.toFixed(0)} ms · dropped ${m.dropped}`;
    } else if (m.type === "error") page.status(`draw: ${m.message.split("\n")[0]}`);
  };
  for (const h of hosts) h.worker.onmessage = ({ data: m }) => {
    if (m.type === "displays") { Object.assign(page.bench.settings, m.values); page.present(); }
    else if (m.type === "stats") {
      const slowest = Math.min(...Object.values(m.frames)) * m.frame / RATE / m.seconds;
      speed.set(h, { realtime: slowest, busy: m.busy }); report();
    } else if (m.type === "error") page.status(`thread: ${m.message.split("\n")[0]}`);
  };

  // the speakers: started on the first touch. Only while the audio context
  // is running does it pace the speakers (each channel's frames straight
  // from its speaker's thread to the worklet, a credit back per frame
  // played); suspended or closed, they go back to the clock, so a sound
  // card that stops pulling never stalls the bench.
  let context = null, out = null, playing = false;
  const connect = () => {
    const running = context.state === "running";
    if (running === playing) return;
    playing = running;
    if (!running) { for (const h of hosts) h.worker.postMessage({ type: "audio-off" }); return; }
    for (const a of pkg.audio) {
      const placement = a.column.split("__")[0], ch = new MessageChannel();
      out.port.postMessage({ channel: a.channel, port: ch.port2, gain: 1 }, [ch.port2]);
      hostOf.get(placement).worker.postMessage({ type: "audio", placement, channel: a.channel, port: ch.port1 }, [ch.port1]);
    }
  };
  const start = async () => {
    try {
      if (!context) {
        context = new AudioContext({ sampleRate: RATE });
        await context.audioWorklet.addModule(new URL("bench_audio.js", import.meta.url));
        out = new AudioWorkletNode(context, "bench-out", { outputChannelCount: [2] });
        out.connect(context.destination);
        context.onstatechange = connect;
      }
      if (context.state === "suspended") await context.resume();
      connect();
    } catch (err) { page.status(`audio: ${err.message}`); }
  };
  document.addEventListener("pointerdown", start);
  document.addEventListener("keydown", start);

  // a loaded floppy: decoded here, its samples or pixels sent to the laws
  const decode = async (file, kind) => {
    if (kind === "audio") {
      const sound = await new OfflineAudioContext(1, 1, RATE).decodeAudioData(await file.arrayBuffer());
      return { kind, rate: sound.sampleRate, channels: Array.from({ length: sound.numberOfChannels }, (_, i) => sound.getChannelData(i)) };
    }
    const bitmap = await createImageBitmap(file), scale = Math.min(1, 256 / Math.max(bitmap.width, bitmap.height));
    const w = Math.max(1, Math.round(bitmap.width * scale)), h = Math.max(1, Math.round(bitmap.height * scale));
    const c = new OffscreenCanvas(w, h), x = c.getContext("2d");
    x.drawImage(bitmap, 0, 0, w, h);
    const rgba = x.getImageData(0, 0, w, h).data, lum = new Float32Array(w * h);
    for (let i = 0; i < w * h; i++) lum[i] = (0.2126 * rgba[4 * i] + 0.7152 * rgba[4 * i + 1] + 0.0722 * rgba[4 * i + 2]) / 255;
    return { kind, width: w, height: h, lum };
  };
  const loadMedium = async (name, file) => {
    const spec = pkg.media[name];
    if (!spec || !file) return;
    try { hostOf.get(spec.placement).worker.postMessage({ type: "media", placement: spec.placement, name, medium: await decode(file, spec.kind) }); }
    catch (err) { page.status(`${file.name}: ${err.message}`); }
  };
  for (const [name, url] of Object.entries(pkg.initial_media || {})) {
    fetch(url).then(r => r.blob()).then(b => loadMedium(name, b));
  }

  page.listeners.push(action => {
    if (action.type === "adjust" || action.type === "select") {
      const value = page.bench.settings[action.destination], placement = action.destination.split("/")[0];
      hostOf.get(placement)?.worker.postMessage({ type: "set", name: action.destination, value });
      if (sc && placement === sc.placement) draw.postMessage({ type: "set", name: action.destination, value });
    } else if (action.type === "patch") {
      wire();
    } else if (action.type === "load") {
      loadMedium(action.destination, page.media.get(action.destination));
    }
  });
}
