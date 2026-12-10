// The bench's speakers out of the computer's. Each channel (left, right)
// arrives on its own port from whichever thread hosts its speaker: one
// frame of samples per message. A frame played returns one credit to that
// port, so the speaker's process runs one frame per frame heard: the audio
// clock paces the whole network. Starved, a channel plays silence.
class BenchOut extends AudioWorkletProcessor {
  constructor() {
    super();
    this.channels = {};              // name -> {queue, at, port}
    this.gain = 1;
    this.step = 1;                   // bench samples per output sample (the bench's rate over the device's)
    this.port.onmessage = ({ data }) => {
      if (data.port) {
        if (this.channels[data.channel]) this.channels[data.channel].port.close();
        const ch = { queue: [], at: 0, port: data.port };
        data.port.onmessage = ({ data: f }) => { if (f.samples) ch.queue.push(f.samples); };
        this.channels[data.channel] = ch;
      }
      if (data.gain != null) this.gain = data.gain;
      if (data.rate != null) this.step = data.rate;
    };
  }
  fill(ch, out) {
    for (let i = 0; i < out.length; i++) {
      const f = ch && ch.queue[0];
      if (!f) { out[i] = 0; continue; }
      out[i] = f[Math.floor(ch.at)] * this.gain;
      ch.at += this.step;
      if (ch.at >= f.length) { ch.queue.shift(); ch.at -= f.length; ch.port.postMessage({ credit: 1 }); }
    }
  }
  process(_inputs, outputs) {
    const [l, r] = outputs[0];
    this.fill(this.channels.left, l);
    if (r) this.fill(this.channels.right, r);
    return true;
  }
}
registerProcessor("bench-out", BenchOut);
