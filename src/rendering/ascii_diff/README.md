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

**Adaptive mode** runs three site-conditioned Turing networks in the browser.
Open `?demo=robot-plastic` for the paused learning robot. The Fast / Refined /
Plastic counter counts direct training visits to each tier. Press Play to see
the time-budgeted path on moving input.

Fast uses the two-feature Reversible ink checkpoint. Refined uses the routed
four-feature extended-glyph checkpoint. Each WebAssembly forward entry takes
its own eight float64 weights per RGB channel site along with the input patch.
The learned correction uses the eight spatial/contrast coordinates of the
glyph cell. At initialization a compiled matmul folds the synthesis map into
each feature encoder. Plastic has a separate eight-weight head and selects
within the routed glyph bank against the current Refined glyph. Its decoder
is constructed in the worker from the released font masks. The comparison
kernel measures squared reconstruction error on the actual source patch.

All three site banks start at zero. On a direct visit the compiled optimizer
uses the tier's own glyph residual with learning rate 0.5. Plastic selects
three contrast connections by residual activity. Refined receives 0.1 times
the Plastic correction, and Fast receives 0.1 times the combined Refined
correction. Feedback passes through in the same update. Every new worker
frame and each further learning sweep decays the three adaptive banks by
0.995. Source or grid changes start a new set of sites.

The display computes Fast immediately with its latest synchronized Fast weights.
The worker computes Refined and uses granted frame slack for training, checking
the deadline between batches of at most 64 sites. The compiled allocator
selects the tier with the highest squared glyph error divided by one plus
its prior direct visits at the site. Four unsuccessful visits park that
tier at that site. An improved glyph reopens it, and changed input reopens
all three. Exact matches need no training. Revision checks keep late frames
off the display. A held frame can use additional grants until the sites settle.

The kernel ZIP records the forward, preparation and training ABIs under
`extended-refiner/plastic/`. Its Fast and Refined seed parameters and routed
glyph shortlists are bundled checkpoints. Browser JavaScript gathers and
scatters rows, grants time, moves buffers and presents frames. The network
arithmetic, error measurement, tier selection, decay and feedback execute
in Turing-emitted WebAssembly.

**Local images and frame trails.** Open image or video accepts stills, animated GIFs and APNGs as well as local videos. A still opens in Adaptive mode. The source stays fixed and the worker continues learning until the sites settle. The default 250 ms step delay holds the Fast result, the first Refined result and each successive learning batch on screen. Pause holds the current step. Choosing No delay lets the worker use its regular spare-time budget.

GIF and APNG follow their encoded frame order, durations and loop counts. The page uses the browser image decoder and has a frame-compositing path for browsers without WebCodecs image decoding. Transparent input is composited over black for classification. The Lanczos-3 scaler uses Turing-compiled float64 tap weights and two WebGL2 convolution passes. Native-size input bypasses resampling. Devices without float framebuffer support use browser image scaling.

Frame ghosting acts on the displayed ASCII rasters. Blend frames mixes the current image with the previous composite. Lighten trails keeps the brighter of the current frame and the faded previous composite. A pair of GPU textures holds the history. Changing the source, grid, profile or blend mode starts a fresh history. Training reads the original source.

Rebuild the three export assets with `python examples/meowdoku/ascii_motion_build/build_site.py` from the Turing root. The recipe, checkpoint inputs, source template and compiled-kernel archive manifest are versioned together.
