// Two input channels (CH1 left, CH2 right) collected into 1024-sample blocks.
class ScopeTap extends AudioWorkletProcessor {
  constructor() {
    super();
    this.block = 1024;
    this.l = new Float32Array(this.block);
    this.r = new Float32Array(this.block);
    this.n = 0;
  }
  process(inputs) {
    const input = inputs[0];
    const left = input[0], right = input[1] || input[0];
    const frames = left ? left.length : 128;
    for (let i = 0; i < frames; i++) {
      this.l[this.n] = left ? left[i] : 0;
      this.r[this.n] = right ? right[i] : 0;
      if (++this.n === this.block) {
        this.port.postMessage({ l: this.l, r: this.r }, [this.l.buffer, this.r.buffer]);
        this.l = new Float32Array(this.block);
        this.r = new Float32Array(this.block);
        this.n = 0;
      }
    }
    return true;
  }
}
registerProcessor("scope-tap", ScopeTap);
