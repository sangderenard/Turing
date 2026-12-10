// The bench's speakers out of the computer's: frames of stereo samples from
// the sim worker (over the port it is given), played in order. A short
// queue absorbs the sim's timer jitter; starved, it plays silence, and past
// MAX_QUEUED frames it drops the oldest.
const MAX_QUEUED = 8;
class BenchOut extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = []; this.at = 0; this.gain = 1;
    this.port.onmessage = ({ data }) => {
      if (data.port) data.port.onmessage = ({ data: f }) => {
        this.queue.push(f);
        if (this.queue.length > MAX_QUEUED) { this.queue.shift(); this.at = 0; }
      };
      if (data.gain != null) this.gain = data.gain;
    };
  }
  process(_inputs, outputs) {
    const [l, r] = outputs[0];
    for (let i = 0; i < l.length; i++) {
      const f = this.queue[0];
      if (!f) { l[i] = 0; if (r) r[i] = 0; continue; }
      l[i] = f.l[this.at] * this.gain; if (r) r[i] = f.r[this.at] * this.gain;
      if (++this.at >= f.l.length) { this.queue.shift(); this.at = 0; }
    }
    return true;
  }
}
registerProcessor("bench-out", BenchOut);
