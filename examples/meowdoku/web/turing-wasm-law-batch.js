// Host for a turing.wasm-law-batch.v1 kernel (src/compiler/wasm_law_batch.py):
// one compiled law looped over rows inside WebAssembly. The host never calls
// Wasm per row. It allocates each column once in the module's memory, hands
// out typed-array views onto them by name, and makes one call per batch.
//
//   const law = await TuringWasmLawBatch.load("stages/crt_texel.batch.json");
//   law.input("texel_x")[i] = ...;        // write rows straight into memory
//   law.shared.texel_area = 1e-6;         // one value for the whole batch
//   law.run(count);                       // throws if a signal core faulted
//   law.output("texel_energy")[i];        // read results in place
//
// Works in a page, a worker and Node (pass `bytesOf` when there is no fetch).
const ARRAYS = { float64: Float64Array, float32: Float32Array, int32: Int32Array, int64: BigInt64Array };

export class TuringWasmLawBatch {
  static async load(manifestUrl, { bytesOf = null, capacity = null } = {}) {
    const read = bytesOf || (u => fetch(u).then(r => {
      if (!r.ok) throw new Error(`${u}: HTTP ${r.status}`);
      return r.arrayBuffer();
    }));
    const text = new TextDecoder().decode(await read(manifestUrl));
    const manifest = JSON.parse(text);
    if (manifest.schema !== "turing.wasm-law-batch.v1") throw new Error(`${manifestUrl}: not a law batch manifest`);
    const wasmUrl = manifestUrl.replace(/\.json$/, ".wasm");
    return new TuringWasmLawBatch(manifest, await read(wasmUrl), capacity);
  }

  constructor(manifest, binary, capacity) {
    this.manifest = manifest;
    this.capacity = Math.min(capacity ?? manifest.capacity, manifest.capacity);
    this.faults = [];
    const imports = {};
    for (const [module, field] of manifest.imports) {
      imports[module] ||= {};
      imports[module][field] = module === "turing" ? code => this.faults.push(code) : Math[field];
    }
    this.instance = new WebAssembly.Instance(new WebAssembly.Module(binary), imports);
    this.fn = this.instance.exports[manifest.entry];
    const memory = this.instance.exports.memory, byId = new Map(manifest.columns.map(c => [c.id, c]));
    let end = Math.ceil(manifest.reserved_bytes / 16) * 16;
    const place = new Map();
    for (const [kind, id] of manifest.parameters.slice(1)) {
      if (kind !== "buffer") continue;
      const col = byId.get(id), Array = ARRAYS[col.dtype];
      place.set(id, end); end += Math.ceil(this.capacity * Array.BYTES_PER_ELEMENT / 16) * 16;
    }
    if (memory.buffer.byteLength < end) memory.grow(Math.ceil((end - memory.buffer.byteLength) / 65536));
    this.views = new Map();
    for (const [id, offset] of place) {
      const col = byId.get(id);
      this.views.set(col.name, new ARRAYS[col.dtype](memory.buffer, offset, this.capacity));
    }
    this.shared = Object.fromEntries(manifest.columns.filter(c => c.role === "shared").map(c => [c.name, 0]));
    this.args = manifest.parameters.slice(1).map(([kind, id]) => kind === "buffer" ? place.get(id) : byId.get(id).name);
  }

  input(name) { return this.#view(name, "input"); }
  output(name) { return this.#view(name, "output"); }
  #view(name, role) {
    const col = this.manifest.columns.find(c => c.name === name && c.role === role);
    if (!col) throw new Error(`${this.manifest.law}: no ${role} column ${name}`);
    return this.views.get(name);
  }

  run(count) {
    if (!Number.isInteger(count) || count < 0 || count > this.capacity) throw new Error(`${this.manifest.law}: ${count} rows (capacity ${this.capacity})`);
    this.faults.length = 0;
    this.fn(count, ...this.args.map(a => typeof a === "number" ? a : this.shared[a]));
  }
}
