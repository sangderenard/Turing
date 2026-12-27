# Static Living Data DM REST

Implemented locally, not deployed. This slice exposes the registered Living
Data map as analytic data and requests images from its existing Pluck Phong
renderer. It does not start a game engine or simulation. The current commands
are `inspect`, `look`, `examine`, `render-phong` and `export-scene`.

## Authentication and ownership

All routes require the existing account cookie and dev_ui capability. Share
view links are refused. Each registered world belongs to one account. Other
accounts receive 404, even if they know its ID. No new DM role, broad admin
permission, MCP implementation or cross-account access is introduced.

The browser host explicitly registers the static map and its source identity.
Registration returns a private, random host_token used only for host work
polling/completion. Do not include it in user-facing status or files. A normal
GET never returns this token. All host calls still require the owner's account
session; the token alone grants no access. This remains an opt-in adapter, not
an automatic publication of every open browser world.

## Routes and commands

Base: `/api/living-data/dm/worlds`. JSON requests only.

- POST base: `{map, source_sha256, renderer_identity, request_id}`. Returns 201,
  world_id and host_token. The map uses the existing abstract-ui-div-map-v0
  shape. Both world and layout projections are retained separately. No uploaded
  script, shader, worker or WASM is executed by the REST service.
- GET `/{world_id}`: public attachment identity, capabilities and provenance.
- POST `/{world_id}/commands`: submit an observation, render or scene export.
- GET `/{world_id}/commands/{request_id}`: retrieve its result.
- POST `/{world_id}/host`: owner plus host_token polls or completes a render.
- POST `/{world_id}/close` with `{}`: detach and discard retained data/frames.

Inspect example:

```json
{"request_id":"look-1","operation":"inspect","at":"exact-world-object-identity","radius":1}
```

Inspect defaults to the physical `world` layer. Select `layer:"layout"` for
semantic layout. The result contains the exact registered object record,
including its authored transform/form/material/semantic properties, plus the
existing graph query and a short text description. Radius/node/edge pagination
parameters are the same as the graph query endpoint. No missing geometry or
world state is reconstructed from narration.

`look` and `examine` accept the same fields as `inspect`. On a machine, the
Machine Sim extension adds authored controls to `result.options` and names them
in `result.text`. Each option includes the control ID, label, authored action,
press or drag gesture, and whether it is on the rear. These observations use the
registered map and need no picture or render host. To include House controls,
register the map from the House gateway's `GET /api/objects/map`. It carries the
package's `face_control` bindings on the machine they belong to. Listed controls
describe the package. Operating them and checking live power require a separate
command path.

To install an observation extension in Meowdoku, register its name and provider in
`living_data_static.OBSERVATION_EXTENSIONS`. A provider receives the observed
node and returns option records with an `id` and `label`. The service attaches
the registered extension name to each option. Maps supply data for installed
providers.

Render example:

```json
{"request_id":"view-1","operation":"render-phong","position":[32,4,-12],"facing":[0,-0.15,1],"width":512,"height":384}
```

Render returns 202 queued. A registered browser host polls with
`{host_token,action:"poll"}`, receives request_id and camera, invokes the actual
static Phong host, and completes with:

```json
{"host_token":"private attachment token","action":"complete","request_id":"view-1","result":{"png_base64":"actual PNG bytes encoded in base64","width":512,"height":384,"position":[32,4,-12],"facing":[0,-0.15,1],"source_sha256":"registered source hash","renderer_identity":"registered Pluck Phong identity","actual_camera":{"position":[32,4,-12],"facing":[0,-0.14834045293024462,0.9889363528682975],"width":512,"height":384}}}
```

The receipt retains requested position/facing plus actual_camera from the
renderer, whose facing is normalized. Source/renderer identities and camera
position/dimensions must match exactly; normalized direction is checked within
1e-12 floating-point transport precision. This is not a physics tolerance. The service
checks PNG size, dimensions, single-frame status and full pixel decoding, then records png_sha256.
Host failures may instead complete with `result:{error:"reason"}`. A missing
host times out as failed; no placeholder frame is produced.

A DM client polls the command receipt until complete/failed and decodes the
returned png_base64. This is an actual raster image, not an SVG or generated
illustration. Camera requests do not move an actor or change simulation time.

## Existing static renderer adapter

`tools/add_living_data_static_host.py` (see the actual staged receipt) creates a
separate reversible static candidate from a verified original compiled page.
The adapter keeps original map/shader bytes and uses the existing registry,
geometry builders and updateShaderViewer/Pluck Phong path. It suppresses physics,
vehicle, navigation, audio and entity-cycle startup rather than replacing them.
The static browser API is `livingDataStaticHost.ready`, `.snapshot()` and
`.render({position,facing,width,height})`.

The original source hash is a host declaration, not independent server
attestation. The service additionally computes map_sha256 over the registered
JSON and png_sha256 over accepted bytes. The isolated browser/REST test verifies
which original source and real rendering path supplied the data. Do not call a
random uploaded map or PNG an independently verified live game state.

## Limits

One world per account, four total, 15-minute idle lifetime, 32 retained command
receipts per world. One render in flight, 60-second render deadline. Request IDs
are 1Ã¢â‚¬â€œ64 ASCII letters/digits/underscore/hyphen. Same ID and exact command replays
the receipt; changed content gets 409. At capacity, close/reattach explicitly.
Restart/close/expiry discards state and ends the retry window.

Registration and host completion bodies are at most 4 MiB; commands 4 KiB.
Images are at most 2 MiB decoded and 64Ã¢â‚¬â€œ1024 pixels per dimension. Analytic
responses are capped at 2 MiB. Graph node/edge/horizon limits remain in force.
Coordinates are finite, within +/-1,000,000; facing must be nonzero. Limits are
transport admission, not new physical laws. Source scene lighting is preserved.

No persistent saving, world mutation, reveal-to-another-player permission,
physics advance, game-engine host or MCP endpoint is claimed by this slice.


## Verified local run

Run `python -u tests/living_data_static_rest_browser_check.py` against the
materialized static stage. It starts the real Handler on an ephemeral loopback
port with temporary account/state roots, logs in, registers the actual browser
snapshot, inspects an object, requests two viewpoints, renders through native
Phong, submits the actual PNGs and retrieves them over REST. It also mutates
the test registry and verifies that the immutable static host refuses further
inspection/rendering rather than silently re-pinning. No production or denied
public endpoint is contacted.

The Storybook stage uses the actual authored StorybookEnvironment, through
`build_introspective_world` and `project_world_to_div_map(static_only=True)`.
It exposes 33 native objects from five class identities. Actual REST inspection
retains authored room metaphors; two native Phong renders target LanternCottage
and ClockworkTower geometry. Browser instrumentation observed zero Worker
instances and the server created no game Tables. Static projection stops before
game/vehicle/audio builders and its standalone JavaScript suppresses game
startup. Existing shader and geometry implementations are retained. Native solar
lighting is dark; these are class-layout geometry renders, not illustrated art.

The source SHA identifies the original native JavaScript packet before the
static adapter; the complete standalone HTML has a separate output SHA. See
`build/dot-storybook-static-phong-20261110/receipt.json`. The previous mechanical
stage remains a separate fixture, not a renamed Storybook scene.

Static host map, renderer geometry and shader choice are pinned on first use.
Checks run before and after drawing; later changes permanently invalidate the
host. A fresh verified attachment is required after editing the source.

Final focused regression: 62 tests and 10 subtests passed across static DM,
static adapter/producer, Storybook, graph cursors/query, existing worldmap and issue ticket suites.
Python/JavaScript syntax checks and independent service security review passed.
Real browser REST receipt and returned PNGs are in
build/dot-storybook-static-phong-20261110. Full repository tests and deployment were
not performed.

## Opt-in Studio autofocus on a DM Phong photo (2026-11-13)

`POST /api/living-data/dm/worlds/{world_id}/commands` accepts:

```json
{"request_id":"photo-focus-1","operation":"render-phong",
 "position":[25.62085954642648,1.08,0.5],"facing":[0,0,1],
 "width":320,"height":240,
 "optics":{"autofocus":true,"f_stop":2,"sensor_height_m":0.024,"focus_distance_m":3}}
```

Positions above are a test viewpoint, not a universal map location. Use the registered
map's actual coordinates. The existing owner-scoped host poll/complete protocol is
unchanged. The host returns resolved `actual_camera.optics`; the server refuses a
missing receipt, changed aperture/sensor, invalid range, or absent autofocus evidence.
Omitting `optics` preserves the old unmodified Phong render path.

The adapter uses the exact uploaded native triangle stream and palette material
rows, StudioRangefinder's existing compiled triangle intersection law, Studio's
nine Gaussian-weighted rays, its maximum sampled one-pixel depth coverage candidates,
and its contrast score on completed native Phong images. It applies the existing
Studio DOF shader after the original native map renderer. It does not rebuild a
renderer or replace the map with proxy boxes. The optical pass starts after native
shadow prepasses. Fixed native vertical FOV is 2*atan(.70), with 0.04..128m clipping.
The present search evaluates coverage candidates, not the Studio UI's two subsequent
refinement rounds. It fails explicitly on no hits/no contrast, changed scene, GPU
errors, or a 30-second rendering budget rather than returning a fake focused photo.

Required hosted modules are `living_data_focus.js` and its existing Studio imports.
The original compiled rangefinder assets must be served under `client-ray-plain/`.
Static products must be regenerated to acquire the two reversible draw hooks.
No live deployment or product publication is performed by this change.

Limits: screen-space thin-lens DOF uses opaque depth. It is not thick-lens optics,
refracted internal focus, Studio scene composition, or a ray-trace photograph.
The separate `/api/show/pictures` settings/ray-job path is not wired to map geometry
by this patch. A browser host still serves this static DM route; this is not a
browserless renderer or an unverified new MCP verb.

Verification: 13 focused Python tests passed. A temporary loopback instance of the
actual account-authenticated service completed two real DM photos in Chrome from
LanternCottage and ClockworkTower, with original Pluck Phong selected, six measured
rays each, sampled coverage 1, and resolved focus 0.590163934m from requested 3m.
Contrasts were 282.9266 and 298.8209; PNG hashes differed. The test also verified
native authored story metadata, no physics workers, and latched source-mutation
refusal. These dark, block-shaped native-map views are diagnostic images, not a
Studio beauty scene. The existing headless Chrome launch failed in Crashpad before
rendering; the supported connected-browser run above supplied actual evidence.

Reproduction: stage with `tools.stage_storybook_static_map.stage_storybook`, then
`tests.living_data_static_rest_browser_check.run(stage, autofocus=True,
compute_assets=verified_existing_studio_compute_directory, external_browser=True)`.
Open only the printed loopback test URL within 180 seconds. Fixture state is temporary;
no production account, service, or render queue is touched. Preserve the sibling
spectral-analyzer checkout layout: missing native Pluck source is correctly refused,
not silently replaced by a fallback shader.


## Exact general-scene admission (2026-11-13)

After registering the actual host snapshot, the owner can call
`await livingDataStaticHost.admitScene({world_id, host_token})`. This posts the
existing `meshSnapshot()` to the same-origin authenticated host route with
`action: "scene"`. It never submits an exposure or executes uploaded code.
The existing account session and private host token are both required.

The service validates the registered world/source/renderer identity, complete
object registry, contiguous triangle ownership, semantic-part ranges, palette
and material table layouts. The complete original interleaved vertex stream,
normals, colors, all material tables, ownership and geometry metadata are
retained unchanged, bound to `scene_sha256`. Admission is immutable for the
attachment: changing the scene requires closing and registering again.
Maximum scene JSON is 3 MiB within the existing 4 MiB host request limit; larger
scenes fail explicitly, never truncate. Close/expiry discards it. This is still
a host declaration, not independent server attestation or persistent storage.

Retrieve it using the existing commands endpoint:

```json
{"request_id":"scene-1","operation":"export-scene"}
```

The completed result includes `snapshot`, `scene_sha256`, `ray_available:false`
and explicit `ray_unavailable_reasons`. Export before admission returns 409.
No fake marble, shell material replacement, guessed physical emitters, or
placeholder image is used. The native shader's palette-nearest material
selection remains represented by the raw colors and tables, not recoded as
claimed original material IDs. The existing Phong path remains available.

Ray photographs still require a real physical light-source contract (native
celestial shader lighting is not one), certified volume/boundary ownership,
and a general-world admission to PhotoJobs rather than its saved-subject-only
contract. Merely transporting this snapshot does not satisfy those requirements.

Local production-code verification admitted the existing realized Storybook
scene (33 objects, 7,164 vertices, 1,299,206 JSON bytes) through StaticWorlds and
retrieved exactly equal source data. Scene digest:
`da56eed18f9f391993b567556bf791a3c467f501e8629ee47cadab2b30ab57e7`.
Python/JavaScript syntax and diff checks passed. No live HTTP deployment,
ray exposure, service restart or publication was performed for this change.
