// The bench's runtime on its machine page: the page (abstract_ui_machine_page)
// owns settings and cables; this module runs the instruments' laws from them.
// Every applied action is forwarded to the sim worker; the scope's screen is
// painted into its screen region; the speakers play once the page is
// touched (a browser starts audio only on a gesture); the cones move.
const RATE = 48000;

export async function attach(page) {
  const pkg = await fetch("bench.json").then(r => r.json());
  const worker = role => {
    const w = new Worker(new URL("bench_worker.js", import.meta.url), { type: "module" });
    w.onerror = e => page.status(`${role}: ${e.message}`);
    return w;
  };
  const sim = worker("sim"), draw = worker("draw"), link = new MessageChannel();
  const numbers = () => Object.fromEntries(Object.entries(page.bench.settings).filter(([, v]) => typeof v === "number"));
  sim.postMessage({ type: "init", role: "sim", port: link.port1, rate: RATE, settings: numbers(), cables: page.bench.cables }, [link.port1]);
  draw.postMessage({ type: "init", role: "draw", port: link.port2, rate: RATE, settings: numbers() }, [link.port2]);

  // the screen: a canvas over the scope's screen region
  const sc = pkg.screens[0];
  const canvas = sc && [...document.querySelectorAll('[data-role="screen"] canvas')]
    .find(c => c.parentElement.dataset.identity.startsWith(`${sc.placement}/`));
  const g = canvas?.getContext("2d");
  let speed = "", drawn = "";
  draw.onmessage = ({ data: m }) => {
    if (m.type === "ready" && canvas) { canvas.width = canvas.height = m.grid; g.fillStyle = "#000"; g.fillRect(0, 0, m.grid, m.grid); }
    else if (m.type === "frame" && m.rect) {
      g.putImageData(new ImageData(m.rect.rgba, m.rect.w, m.rect.h), m.rect.x, m.rect.y);
      drawn = `draw ${m.ms.toFixed(0)} ms · dropped ${m.dropped}`;
    } else if (m.type === "error") page.status(`draw: ${m.message.split("\n")[0]}`);
  };
  sim.onmessage = ({ data: m }) => {
    if (m.type === "displays") { Object.assign(page.bench.settings, m.values); page.present(); }
    else if (m.type === "sim") { speed = `laws ${(100 * m.realtime).toFixed(0)}% of real time`; page.status(`${speed} · ${drawn}`); }
    else if (m.type === "error") page.status(`sim: ${m.message.split("\n")[0]}`);
  };

  // the speakers: started on the first touch
  let context = null;
  const start = async () => {
    if (context) return;
    context = new AudioContext({ sampleRate: RATE });
    await context.audioWorklet.addModule(new URL("bench_audio.js", import.meta.url));
    const out = new AudioWorkletNode(context, "bench-out", { outputChannelCount: [2] });
    out.connect(context.destination);
    const ch = new MessageChannel();
    out.port.postMessage({ port: ch.port2, gain: 1 }, [ch.port2]);
    sim.postMessage({ type: "audio", port: ch.port1 }, [ch.port1]);
  };
  document.addEventListener("pointerdown", start, { once: true });
  document.addEventListener("keydown", start, { once: true });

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
    try { sim.postMessage({ type: "media", name, medium: await decode(file, spec.kind) }); }
    catch (err) { page.status(`${file.name}: ${err.message}`); }
  };
  for (const [name, url] of Object.entries(pkg.initial_media || {})) {
    fetch(url).then(r => r.blob()).then(b => loadMedium(name, b));
  }

  page.listeners.push(action => {
    if (action.type === "adjust" || action.type === "select") {
      const value = page.bench.settings[action.destination];
      sim.postMessage({ type: "set", name: action.destination, value });
      draw.postMessage({ type: "set", name: action.destination, value });
    } else if (action.type === "patch") {
      sim.postMessage({ type: "cables", cables: page.bench.cables });
    } else if (action.type === "load") {
      loadMedium(action.destination, page.media.get(action.destination));
    }
  });
}
