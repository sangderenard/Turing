// Exposure calibration through BarcodeDetector (2026-12-02): the detector reports the QR symbol's
// corners, while calibrationImageMap registers the complete quiet-zone square. detectCalibrationQr
// must carry the corners out by the quiet zone (4 of 33 modules per side), under any perspective.
import assert from 'node:assert/strict';
import {detectCalibrationQr} from '../examples/meowdoku/web/marble_calibration_map.js';
import {studioExposureTargetArtwork} from '../examples/meowdoku/web/marble_studio_grid.js';

const QR = studioExposureTargetArtwork().reference.qr;
const H = [[900, 120, 200], [-60, 700, 150], [0.15, -0.2, 1]];   // quiet-zone uv (y down) -> pixels
const img = (u, v) => {
  const w = H[2][0] * u + H[2][1] * v + H[2][2];
  return {x: (H[0][0] * u + H[0][1] * v + H[0][2]) / w, y: (H[1][0] * u + H[1][1] * v + H[1][2]) / w};
};
const q = 4 / QR.modules, s = 1 - q;
globalThis.BarcodeDetector = class {
  async detect() { return [{rawValue: QR.payload, cornerPoints: [img(q, q), img(s, q), img(s, s), img(q, s)]}]; }
};
const got = await detectCalibrationQr({});
const want = [img(0, 0), img(1, 0), img(1, 1), img(0, 1)];
assert.equal(got.length, want.length, 'four quiet-zone corners for calibrationImageMap');
got.forEach((p, i) => assert.ok(Math.hypot(p.x - want[i].x, p.y - want[i].y) < 1e-6, `corner ${i}`));
console.log('exposure QR: detected symbol corners carried to the quiet-zone square');
