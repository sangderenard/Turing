// The bench's runtime on its machine page: the page (abstract_ui_machine_page)
// owns settings and cables; this module runs the instruments' laws from them.
// Every applied action is forwarded to the thread its instrument runs on; the scope's screen is
// painted into its screen region; the speakers play once the page is
// touched (a browser starts audio only on a gesture); the cones move.
import { canvasCables, canvasPackage, canvasSteps, canvasWithCables, network, selections, startingCables } from "./bench_core.js";

const RATE = 48000;

// Each instrument is a process of a Kahn network (bench_core.js), each cable
// an edge carrying frame packets. Every instrument runs on a worker thread
// of its own; every edge is a MessageChannel FIFO between two threads.
// Re-patching rebuilds the edges. One more worker draws the screen.

export async function attach(page) {
  const pkg = await fetch("bench.json").then(r => r.json());
  // The bench is its Nodus canvas: each instrument a module, each cable on
  // the page an edge port to port. Patching on the page rewrites the
  // canvas's edges; the network runs from the canvas (page.canvas() is it,
  // as Nodus loads it).
  let canvasText = await fetch(pkg.kpn.canvas).then(r => r.text());
  canvasSteps(pkg, canvasText);
  page.canvas = () => canvasText;
  // the canvas is the wiring the bench starts with: the page's cables are seeded from it (ground leads kept), and
  // only a repatch writes the page's cables back into the canvas
  page.bench.cables = startingCables(pkg, canvasText, page.bench.cables);
  page.present();
  const worker = role => {
    const w = new Worker(new URL("bench_worker.js", import.meta.url), { type: "module" });
    w.onerror = e => { e.preventDefault?.(); page.problem(role, e.message ? `${e.message} (${e.filename}:${e.lineno})` : "worker failed to start"); page.status(`${role}: ${e.message || "failed to start"}`); };
    w.onmessageerror = () => page.problem(role, "a message could not be read");
    return w;
  };
  const numbers = () => Object.fromEntries(Object.entries(page.bench.settings).filter(([, v]) => typeof v === "number"));

  // every machine its own thread
  const hosts = Object.keys(pkg.instances).map(p => ({ placements: [p], worker: worker(p) }));
  const hostOf = new Map(hosts.flatMap(h => h.placements.map(p => [p, h])));
  for (const h of hosts) h.worker.postMessage({ type: "init", role: "host", placements: h.placements, rate: RATE, settings: numbers() });

  // the cables: an edge within a thread is its queue; between two, a channel
  const wire = (repatched = false) => {
    if (repatched) canvasText = canvasWithCables(pkg, canvasText, page.bench.cables);
    const edges = network(pkg, canvasCables(pkg, canvasText));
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

  // Every other canvas (the rack's power): its machines each on a thread of their own, running that canvas's laws at
  // its own frame (one sample a tick), its cables its own edges. What one canvas hands another (pkg.crossings) is
  // carried by the page: the latest value a host reports, set into the machine on the other canvas.
  const others = Object.keys(pkg.kpns || {}).map(name => {
    const cpkg = canvasPackage(pkg, name);
    const placements = cpkg.kpn.modules;
    const chosts = placements.map(p => ({ placements: [p], worker: worker(`${name}: ${p}`), canvas: name }));
    const of = new Map(chosts.map(h => [h.placements[0], h]));
    for (const h of chosts) h.worker.postMessage({ type: "init", role: "host", canvas: name, placements: h.placements, rate: RATE, settings: numbers() });
    return { name, cpkg, hosts: chosts, of };
  });
  const canvasHosts = name => name === "bench" ? hostOf : others.find(o => o.name === name)?.of;
  for (const o of others) {
    const text = await fetch(o.cpkg.kpn.canvas).then(r => r.text());
    const edges = network(o.cpkg, canvasCables(o.cpkg, text));
    const plan = new Map(o.hosts.map(h => [h, { edges: [], ports: {}, transfer: [] }]));
    for (const e of edges) {
      const a = o.of.get(e.from.placement), b = o.of.get(e.to.placement);
      plan.get(a).edges.push(e);
      if (a === b) continue;
      plan.get(b).edges.push(e);
      const ch = new MessageChannel();
      plan.get(a).ports[e.id] = ch.port1; plan.get(a).transfer.push(ch.port1);
      plan.get(b).ports[e.id] = ch.port2; plan.get(b).transfer.push(ch.port2);
    }
    for (const [h, w] of plan) h.worker.postMessage({ type: "wire", edges: w.edges, ports: w.ports }, w.transfer);
  }
  const carry = (from, values) => {
    for (const c of pkg.crossings || []) {
      if (c.from !== from) continue;
      const name = `${c.placement}/${c.column}`;
      if (!(name in values)) continue;
      canvasHosts(c.to)?.get(c.placement)?.worker.postMessage({ type: "set", name, value: values[name] });
    }
  };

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
  let context = null;
  // a problem stays on the status line for 8 s
  let notice = "", noticeUntil = 0;
  const say = (text, error = text) => { page.problem(text.split(":")[0], error); notice = text; noticeUntil = performance.now() + 8000; report(); };
  const report = () => {
    const laws = [...speed.values()];
    const worst = laws.length ? Math.min(...laws.map(s => s.realtime)) : 0;
    const busy = laws.length ? Math.max(...laws.map(s => s.busy)) : 0;
    const sound = !context ? "sound: touch the page" : `sound ${context.state} at ${context.sampleRate} Hz`;
    const problem = performance.now() < noticeUntil ? notice : "";
    // the status line carries only what a user needs (starting the sound, a problem); the figures are diagnostics
    page.status([context ? "" : "sound: touch the page", problem].filter(Boolean).join(" · "));
    page.diagnose(`${hosts.length + others.reduce((n, o) => n + o.hosts.length, 0)} threads · laws ${(100 * worst).toFixed(0)}% of real time · busiest thread ${(100 * busy).toFixed(0)}% · ${drawn} · ${sound}`);
  };
  draw.onmessage = ({ data: m }) => {
    if (m.type === "ready" && canvas) { canvas.width = canvas.height = m.grid; g.fillStyle = "#000"; g.fillRect(0, 0, m.grid, m.grid); }
    else if (m.type === "frame" && m.rect) {
      g.putImageData(new ImageData(m.rect.rgba, m.rect.w, m.rect.h), m.rect.x, m.rect.y);
      drawn = `draw ${m.ms.toFixed(0)} ms · dropped ${m.dropped}`;
    } else if (m.type === "error") say(`draw: ${m.message.split("\n")[0]}`, m.message);
  };
  for (const o of others) for (const h of o.hosts) h.worker.onmessage = ({ data: m }) => {
    if (m.type === "crossing") carry(o.name, m.values);
    else if (m.type === "error") say(`${o.name} ${h.placements[0]}: ${m.message.split("\n")[0]}`, m.message);
  };
  for (const h of hosts) h.worker.onmessage = ({ data: m }) => {
    if (m.type === "crossing") carry("bench", m.values);
    else if (m.type === "displays") { Object.assign(page.bench.settings, m.values); page.present(); }
    else if (m.type === "stats") {
      const slowest = Math.min(...Object.values(m.frames)) * m.frame / RATE / m.seconds;
      speed.set(h, { realtime: slowest, busy: m.busy }); report();
    } else if (m.type === "error") say(`${h.placements[0]}: ${m.message.split("\n")[0]}`, m.message);
  };

  // the speakers: started on the first touch. Only while the audio context
  // is running does it pace the speakers (each channel's frames straight
  // from its speaker's thread to the worklet, a credit back per frame
  // played); suspended or closed, they go back to the clock, so a sound
  // card that stops pulling never stalls the bench.
  let out = null, playing = false;
  const connect = () => {
    const running = !!out && context.state === "running";
    if (running === playing) return;
    playing = running;
    if (!running) { for (const h of hosts) h.worker.postMessage({ type: "audio-off" }); return; }
    for (const a of pkg.audio) {
      const placement = a.column.split("__")[0], ch = new MessageChannel();
      out.port.postMessage({ channel: a.channel, port: ch.port2, gain: 1 }, [ch.port2]);
      hostOf.get(placement).worker.postMessage({ type: "audio", placement, channel: a.channel, port: ch.port1 }, [ch.port1]);
    }
  };
  // A phone starts audio only from inside a touch: the context is made and
  // resumed synchronously in the gesture's handler, before anything awaits.
  // A device that will not run at the bench's rate gets its own; the
  // worklet then resamples.
  let ready = null;
  const start = () => {
    try {
      if (!context) {
        try { context = new AudioContext({ sampleRate: RATE }); } catch { context = new AudioContext(); }
        context.onstatechange = () => { connect(); report(); };
        ready = context.audioWorklet.addModule(new URL("bench_audio.js", import.meta.url)).then(() => {
          out = new AudioWorkletNode(context, "bench-out", { outputChannelCount: [2] });
          out.port.postMessage({ rate: RATE / context.sampleRate });
          out.connect(context.destination);
          connect(); report();
        });
      }
      if (context.state !== "running") context.resume().catch(() => {});
      ready.then(() => { connect(); report(); }, err => say(`audio: ${err.message}`));
    } catch (err) { say(`audio: ${err.message}`); }
  };
  for (const type of ["pointerdown", "pointerup", "touchend", "click", "keydown"]) document.addEventListener(type, start);

  // a loaded floppy: decoded here, its samples or pixels sent to the laws.
  // A sound floppy takes an audio file or a video's soundtrack; a picture
  // floppy takes an image, or a video, which plays into the frame store
  // about ten frames a second for as long as it stays loaded.
  // a picture's channels R, G, B and alpha, each 0 .. 1 (an image without
  // alpha is opaque), as the frame store's lookups read them by channel
  const picture = (source, sw, sh) => {
    const scale = Math.min(1, 256 / Math.max(sw, sh));
    const w = Math.max(1, Math.round(sw * scale)), h = Math.max(1, Math.round(sh * scale));
    const c = new OffscreenCanvas(w, h), x = c.getContext("2d", { willReadFrequently: true });
    x.drawImage(source, 0, 0, w, h);
    const rgba = x.getImageData(0, 0, w, h).data;
    const channels = [0, 1, 2, 3].map(() => new Float32Array(w * h));
    for (let i = 0; i < w * h; i++) for (let k = 0; k < 4; k++) channels[k][i] = rgba[4 * i + k] / 255;
    return { kind: "image", width: w, height: h, channels };
  };
  const videos = new Map();          // medium name -> the video playing into it
  const send = (spec, name, medium) =>
    hostOf.get(spec.placement).worker.postMessage({ type: "media", placement: spec.placement, name, medium }, medium.kind === "image" ? medium.channels.map(c => c.buffer) : []);
  // `source` is a file, or a promise of one (the initial media's fetch): the
  // selection begins at once, so a choice made while it loads wins
  const chosen = selections();
  const loadMedium = async (name, source) => {
    const spec = pkg.media[name];
    if (!spec || !source) return;
    const current = chosen.begin(name);
    const label = () => source?.name || pkg.media[name].setting || name;   // a file's name, else the drive's
    const old = videos.get(name);
    if (old) { old.pause(); URL.revokeObjectURL(old.src); videos.delete(name); }
    try {
      const file = await source;
      if (!current() || !file) return;
      if (spec.kind === "audio") {
        const sound = await new OfflineAudioContext(1, 1, RATE).decodeAudioData(await file.arrayBuffer());
        if (!current()) return;
        send(spec, name, { kind: "audio", rate: sound.sampleRate,
          channels: Array.from({ length: sound.numberOfChannels }, (_, i) => sound.getChannelData(i)) });
      } else if ((file.type || "").startsWith("video/")) {
        const video = Object.assign(document.createElement("video"), { muted: true, loop: true, playsInline: true, src: URL.createObjectURL(file) });
        videos.set(name, video);
        await video.play();
        if (!current()) { video.pause(); URL.revokeObjectURL(video.src); return; }
        const grab = () => {
          if (!current() || videos.get(name) !== video) return;
          if (video.videoWidth) send(spec, name, picture(video, video.videoWidth, video.videoHeight));
          setTimeout(grab, 100);
        };
        grab();
      } else {
        const bitmap = await createImageBitmap(file);
        if (!current()) return;
        send(spec, name, picture(bitmap, bitmap.width, bitmap.height));
      }
    } catch (err) {
      if (current()) say(`${label()}: ${err?.message || err}`);   // a superseded load reports nothing
    }
  };
  for (const [name, url] of Object.entries(pkg.initial_media || {})) {
    loadMedium(name, fetch(url).then(r => r.blob()));
  }

  page.listeners.push(action => {
    if (action.type === "adjust" || action.type === "select") {
      const value = page.bench.settings[action.destination], placement = action.destination.split("/")[0];
      hostOf.get(placement)?.worker.postMessage({ type: "set", name: action.destination, value });
      // a machine's power switch reaches it on every canvas (switched off, its inlet draws nothing)
      for (const o of others) o.of.get(placement)?.worker.postMessage({ type: "set", name: action.destination, value });
      if (sc && placement === sc.placement) draw.postMessage({ type: "set", name: action.destination, value });
    } else if (action.type === "patch") {
      wire(true);
    } else if (action.type === "load") {
      // a drive that also names a `picture` medium takes a sound, a picture, or a video (its frames into the
      // picture, its soundtrack into the sound); any other drive loads its one medium
      const file = page.media.get(action.destination), type = file?.type || "";
      const drive = [...page.nodes.values()].find(n => n.interaction?.destination === action.destination);
      const picture = drive?.picture && `${action.destination.split("/")[0]}/${drive.picture}`;
      if (!picture) loadMedium(action.destination, file);
      else {
        if (!type.startsWith("image/")) loadMedium(action.destination, file);
        if (type.startsWith("image/") || type.startsWith("video/")) loadMedium(picture, file);
      }
    }
  });
}
