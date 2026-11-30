# ASCII Diff Package

This package began as a minimal copy of the image‑to‑ASCII pipeline from the `timesync` clock demo.
It now also carries the reusable clock and theme utilities so the clock can run directly under
`ascii_diff` without depending on the full `timesync` project.

Available demos:

* **Image diff** – flips an image and renders the changes:

  ```bash
  python ascii_diff/demo.py
  ```

* **Analog clock** – renders an animated clock using theme presets:

  ```bash
  python ascii_diff/clock_demo.py
  ```

## Compiled streaming scorer

`compiled_score.specialize_checkpoint(classifier)` evaluates a trained, fixed-metric
`AsciiKernelClassifier` on the pixel basis and checks the affine scores on 24 held-out
patches. It returns weights in pixel-by-glyph order, the glyph biases and the largest
probe error. A change to the model's forward operation requires rechecking this specialization.

`compiled_score.compile_kernel(pixels, glyph_count)` lowers the Python expression
`patches @ weights + bias` through Turing's source compiler and WebAssembly backend.
Its export takes four linear-memory pointers to row-major float64 buffers. For
`P` pixels per glyph and `G` glyphs, their shapes are patches `[64,P]`,
weights `[P,G]`, repeated bias `[64,G]` and output scores `[64,G]`.
Each patch represents one normalized color channel. With `classify=True`, the
same compiler lowers the scores and the classifier's trailing-axis `argmax`
to one WASM entry. Its fourth buffer receives 64 signed 64-bit glyph indices.
The WebGL2 project compiler translates the patch-packing and atlas shaders.
The host caches unchanged batches and transfers the declared buffers.

Meowdoku serves the baked kernels and atlases in a self-contained ES module.
Create one pass per stream, then call it immediately after drawing a WebGL2 frame
or when a video frame arrives. The destination is a separate 2D canvas context.

```js
import {createAsciiPass} from '/ascii-motion-pass.js';
const ascii = await createAsciiPass('Original');
// In the producer's frame callback, after rendering:
ascii.draw(sourceCanvasOrVideo, outputContext, 96);
```

For a producer that already has top-down, glyph-aligned RGBA8 pixels, use
`ascii.apply({width, height, data})`. Its `ImageData` borrows the pass's output
buffer until the next frame. The canvas handoff reads pixels back to the browser CPU.

Marble Studio offers the same pass under **Phong photos & video**. Select an ASCII
profile to preview the completed primary, secondary and depth-of-field composite.
**Take Phong PNG** and the video recorder then capture that glyph image at its
grid resolution. **Off** selects the original Phong canvas.

**Reversible ink** uses the original 15 glyphs with either ink polarity for
each RGB channel. The classifier takes two measurements of a tile. One tracks
mean coverage and the other follows the largest direction of within-glyph
variation across four quadrant averages. The shape direction is fitted on the
atlas. Both matrix products and glyph selection run in Turing-generated
WebAssembly. The raw kernel archive includes the encoder, decoder, bias, 30
masks, and their buffer signatures.

**Extended refiner** keeps that two-feature classifier as its first pass.
During training, the full atlas labels synthetic glyph mixtures and edges
by their mean intensity over eight regions. Each coarse output keeps its own
16 candidates, including the coarse glyph. Sets can overlap. Within a set,
the four-feature head keeps mean intensity and learns three shape directions
from the candidate masks weighted by their frequency in training.

The browser groups changed patches by coarse output and runs the same
Turing-compiled four-feature kernel with the corresponding weights. The
current bank uses 220 distinct masks from 126 characters. Each entry's
character and ink polarity are recorded in the downloadable archive.
The monitor opens the 64-column robot paused with `?demo=robot` for
Reversible ink and `?demo=robot-refined` for Extended refiner.

**Adaptive mode** adds a plastic pass to the motion monitor. The fast result
is available on the display thread. A worker groups sites for the refiner
and trains the plastic graphs in batches of 64 RGB channel patches.
Open `?demo=robot-plastic` to watch the paused frame settle, then press Play.

A site is one color channel at one glyph-grid location. Its state consists
of eight activity values and eight connection weights in row-major buffers.
The eight inputs describe mean and spatial contrast on the same two-by-four
regions used to assess glyph likeness. On each update, the graph integrates
squared residual activity, selects three connections, and adapts their
gains. Together with the refined glyph these connections predict a new
descriptor. The proposal competes with the current glyph on the actual
patch. Strict improvement in eight-region squared error wins. Source and
grid changes start a new population. During motion, weights and activity
follow their screen locations while candidate glyphs follow current input.

Turing compiles projection, activity, connection selection, weight update,
prediction, glyph scoring and acceptance. At worker startup the plastic
decoder derives its glyph descriptors from the shipped masks. Per-site
weights begin at zero. The fast and refined models retain their fitted
checkpoints. The raw kernel ZIP records shapes and buffers under `plastic/`.

The worker processes one submitted frame at a time and the display retains
the newest outstanding input. A revision check drops superseded results.
Each stable patch receives up to four updates. The worker rotates between
glyph bins and sites so motion can interrupt a sweep. The display promotes
available results when there is time before the next fast frame.
