2026-12-26 MARBLE STUDIO COMPOUND CAMERA ROUTING (Windows, base 8eda5aa29)

The native T5 photo admission accepted `compound-manifest-four-group`, but its worker used its native pixel-cone camera and never installed the manifest's compound camera. A focused MRP1 admission regression reproduced this before the change. The native estimator now accepts the analytical camera, and selecting the four-group lens in the Studio controls selects the existing GPU photo path. The API, packet builder and worker reject a conflicting explicit native T5 request. The thick-lens request still carries its zoom, glass and focus into the existing compound sensor branch.

Eighteen focused admission tests and `node tests/meowdoku_lens_controls_check.mjs` passed. The full photo test file was stopped after about four minutes without a completed receipt. The checks cover source controls and admission. Site publishing and a new physical GPU exposure were outside the verification.
