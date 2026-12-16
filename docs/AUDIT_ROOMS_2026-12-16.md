# Room audit — 2026-12-16

Seven read-only auditors covered the map system, house authoring, the wall press, the native shell, the class/object machinery, the web side, and the domain systems (power, services, trenches, inventory, lighting). Nothing was changed. Line numbers are at Turing `main` / nogodsnomasters `nogodsnomasters` as of today. The auditors' full reports are summarised here; any claim marked *not checked* was not verified.

## The owner's model (what we are measuring against)

- A room is **one node on the graph**. Nothing defines it in parallel. Every system reads that node.
- The node is a **Python class, compiled through Turing and bound to a nodus table**. The map canvas holding those tables *is* the map graph, and the canvas tree under it reaches down to each rack and machine in the room.
- The room's **cell is triangles**, made by the room builder, the wall press, which is part of the node.
- A room owns what lies on its side of the **stud centre plane**. Exterior walls express their outside half into the terrain cell they border.
- Every cell has at least a **load-bearing arch**: the slightest beam, encased in wall material.
- **Outside above ground** and **outside below ground** are rooms. Laundry, stairwell and entry gallery are three rooms, with a wall between the stairs and the laundry and door casings top and bottom.

## Short answers

1. **Does a real room object exist?** No. Nowhere in the six repos is there one record that holds a room's identity, cell, walls, openings, contents and behaviour. No Room class is compiled or bound to a table.
2. **What does the map consider a room?** A *place*: a name plus walkable floor rectangles (`house_walk.py` `FLOORS`), an edge per threshold or stair, and in the compiled `Traversal.canvas` one module per place. That module is the right *position* for the room node: a node on the house canvas with edges to its neighbours.
3. **Why isn't that enough?** The module is empty. It has a label and contact counts, and no table, fields, class, rows or nested canvas (`studio_map_machine.cpp:7748-7749` only gives it an empty input). Everything a room is lives somewhere else:
   - its state is in index-keyed columns on one whole-house `MapState` table and a separate clock table;
   - its geometry is in a private C++ `Place` struct and the walk JSON, as floor quads only, with no walls, ceiling or triangles cell;
   - its openings are integer edge ids that drop the edge name;
   - its contents are siblings under "House", not children of the room;
   - the wall press, power, lighting and culling are not attached to it;
   - terrain is not rooms, and `parent` and storey never reach the canvas.
4. **How scattered is it?** See the counts below. Roughly 75 distinct definitions or re-derivations of "room" across the stack, two rival namespaces, about 24 hard-coded room-name lists in the domain code alone, and 6 different ways a wall is made.

## How scattered: counts by slice

| Slice | Room definitions / re-derivations | Identity forms | Notable hacks |
|---|---|---|---|
| Map system | ~12 (FLOORS, BASEMENT_FLOORS, threshold tuples, room_contracts, living_map, 2 canvas writers, packager records, C++ Place/Crossing, room-timing columns, storey inference) | 4: string, labelled module, i64 index, column slot | 4 rename shims for photo→bright studio (3 Python, 1 C++ `place("bright_studio")` at `studio_map_machine.cpp:4278`) |
| House authoring | 19 room records written by hand in 10 builders across 4 files, with inconsistent keys; 6 parallel registries (`ROOM_SHELLS`/`FURNISHABLE`, `WINDOW_SLOTS`, omit names, ownership prefixes, hard-coded `home_room`, garden zones) | placement name vs machine identity vs label | stairwell and bedroom_stairwell lack `back_m`, so their box runs z=0…8.04 instead of −3.56…4.48 and overlaps neighbours |
| Wall press | ~8 re-derivations of a room's extent (room_bounds, face planes, furniture bounds, trench bounds, opening neighbour scan, C++ key prefix, snapshot JSON, HousePlan keys) | `"room/face"` string key | edit hardware has 7 names; heave law duplicated in C++ |
| Native shell | ~20 room notions; ~11 are strings never validated against the place list | 4: string, place index, identity/wall-key prefix, module index | photo/dark studio folded by hand (`studio_map_machine.cpp:6681-6684, 6927`; `studio_house_power.cpp:196`); 3 spawn-room sources; 2 canvas nodes for one room (place module and the `room_timing` canvas) |
| Domain systems | ~24 hard-coded room-name lists (electrical 9, services 9, trenches 3, inventory 1, blueprint rooms 1, aquarium 1); 4 derivation paths (placement name, `home_room`, identity prefix, walk floors) | placement names vs walk names, both sent to Turing in one map payload | inventory rewrites "stairwell"→"laundry" by substring; "laundry" branches are dead code because no room has that key |
| Class machinery | 4 incompatible house-room schemas (RoomGraph, living_map/MapState, engine_toy rooms dict, `house_builder_model`'s empty list) and 3 unrelated "Room" classes | — | — |
| Web | one photo-studio box formula recomputed at 37 sites, 5 encodings, 3 default sizes; the house room graph is flattened to one lot box | — | — |

### Two rival namespaces
Placement names (`photo_studio`, `stairwell`, `bedroom_stairwell`, `master_bath`) are used by authoring, the wall press, electrical, services, trenches, inventory, `room_timing` and `geometry_group_rooms`. Walk names (`bright_studio`, `laundry` + `entry_gallery`, `bedroom_stairs_bottom` / `_top`) are used by the map, `living_map`, the traversal canvas and occupants. Both reach the shell together. Tests pin both (`test_room_parts.py:89-91` vs `:273`), so consolidating will break them by design.

### Walls
- **Six mechanisms, none split at the stud centre:**
  1. a room's own slab built wholly outside its clear box (`add_room_wall`, `house_parts.py:165-175`);
  2. faces suppressed by flags so a neighbour fills them;
  3. ~13 unowned `party_wall` placements built from `stud_wall`;
  4. partitions embedded in one room and tagged `separates=`, so only one side owns them;
  5. ~5 standalone unowned walls;
  6. eight different wall thicknesses (.166 down to .043 m).
- **Studs:** full framing exists only in `stud_wall` (`room_parts.py:23-75`). Room shells are solid plaster boxes. No field records a stud centre plane.
- **Headers and arches:** there is no arch or load-bearing concept anywhere. Timber headers exist only in `stud_wall` and in the `_portal` of `house_openings.py`; every other opening is a plaster "head" box. Openings record only the cutting room, not the room on the other side.
- **Ownership** is worked out after assembly from AABB proximity and tags, not authored.

### Outdoors and below grade
Represented three ways, none of them a room: site lawn tiles (`house-site`), garden zones (`front_path`, courtyards, `private_garden`, shed, barn, woodshop, with their own gateway graph), and `site.subsurface` regions (only `lab-front` and `garage-east`). The shell's pond terrain and irrigation regions are separate again. The shed, barn, woodshop and bedroom gallery are enclosed or walkable but have no room record.

### The wall press
- A wall is a `"room/face"` string key; its members are found by geometry and tags on every call (`house_wall_geometry.py:63-161`).
- A room is a `graph["rooms"]` axis-aligned box.
- A face whose boundary wall belongs to another placement gets `forward = 0`: party walls are immovable instead of split.
- Limits come from gaps between boxes, not from graph edges.
- A press commits by saving a string into HousePlan and **re-running the whole export** (`house_wall_press.py` `build_edition`: `studio_property.py` and then the Turing target), then the game reloads. Stale keys are skipped silently (`house_wall_geometry.py:251`).
- It runs as a separate `nodus_headless_create` graph in the shell (`studio_map_machine.cpp:5910-5937`), one card for the whole property.

## What exists for "Python class → compiled → bound to a table"

| Link | Status |
|---|---|
| Python class → `ClassSchema` (`Turing/src/compiler/oop_schema.py`) | **Exists, tested** (`tests/test_oop_interchange.py`). Field types are raw annotation text; no mapping to storage classes. |
| `ClassSchema` → `nodus.table-class.v1` | **Missing.** Table-class text is produced only by `tools/build_machine_table.py` and hand-written f-strings in `machine_studio_property_target.py`. |
| Methods → rows that read and write the object's fields | **Missing.** `method_to_graph_ir` drops `self`, so instance field access vanishes. |
| Schema with methods → object bound in a table | **Missing.** `nodus/include/generic_object.h` can wrap a `TableObject` and is tested, but has 0 production users, no `body_reference` binder, no ABI, and the canvas saves fields only. `schema_crossing_test` is built but not registered. |
| Table with class → scheduler | **Exists, tested** (5 suites). |

The working route today is "fields-only table class + separately compiled row functions bound by column name". Nothing starts from a Python class.

The richest room record anywhere is `abstract_ui_house_builder.py` `RoomGraph`: openings with portal edges, wall bodies, air volume, outlets, and capabilities `resize-by-tile`, `set-wall-height`, `receive-openings`. It is dead code (test-only); its walls are duplicated per room rather than shared; it has no neighbour edges, cell triangles, arch, press, contents or binding. Worth borrowing its shape, not its geometry.

## Web and Marble Studio vs native

Marble Studio's real job is **baking textures and control maps**, and the aim is to bring that work into the game. That is legitimate. The problem is the other direction: the native build and the native code cannot exist without Marble Studio's web export, and web formats and parity checks constrain native decisions. The rule from here: **native owns every definition; the web, and the bake tool while it still lives there, consume native records.**

| # | Where | How the web drives native | Native-first fix |
|---|---|---|---|
| 1 | `machine_studio_property_target.py:684-708, 2347-2362` | Native lowering requires the web export folder and `assets.json`. | Native reads materials and shaders from their sources (spectral-analyzer) directly. |
| 2 | target `:2012-2015, 2077-2093`; `web_export.py:264-301` | Native material ids come from the web catalogue, frozen for web saved profiles. | A native material registry; the web maps from it. |
| 3 | target `:735-1033` | Shaders go GLSL 4.30 → WebGL ES → regex back to native → ~40 string patches; any web edit can break the native build. | Compile spectral-analyzer's shaders natively, with native includes for sun, monitors, LEDs, capture, light surfaces. |
| 4 | target `:782` | The native sun term is defined by a web JS function. | Native defines it; the web copies. |
| 5 | target `:52-73` | Native builds run web JavaScript under node to build the light catalogue. | Native light registration module. |
| 6 | target `:95-121` | Native lens shader extracted from `marble_studio_dof.js` by regex. | Native lens shader and camera contract outside the web example. |
| 7 | target `:2008-2009` | Player controls come from the web `studioPlayer`; walk/jump constants copied from web JS. | Native controller record. |
| 8–9 | target `:1997-2004, 1318` | The web's "whole lot is one room box" rule and flattened floors are mirrored natively. | Per-room cells from the room node; room id on every walk surface. |
| 10 | `studio_property.py:57-73`; `house_resident.py:118` | The house room graph uses the web Living Data div-map format; the room cursor law lives in the web example package. | Room graph schema owned by Turing/nodus; cursor law moves to `src/` or nodus. |
| 11 | target `:1720`; `house_wall_press.py:19-32` | The wall press re-runs the lowering, which needs the web assets: wall moving depends on the web export. | Goes away with 1–3, and properly when the press lives on the room node. |
| 12–13 | `studio_property.py:1530-1553`; `blueprint_reference.py`; `rack_animation_bake.py`; `studio_materials.py` | Rack photos, blueprint library and animation bakes are rendered by the web Studio renderer in headless Chrome; machine materials map to the browser PBR catalogue. | This is the bake path. Keep it working, but make its inputs native records, and move baking into the native renderer as planned. |
| 14 | `web_export.py:236-259` | A 64 MiB browser download budget can stop the export native depends on. | Native reads its own material record, outside the budget. |
| 15–17 | spectral-analyzer `studio_transport_parity.py`; `machine_shell.cpp:17-27`; `tests/meowdoku_studio_property_*_check.mjs` | Parity setups treat the web renderer as a reference; the shell is described as a port of web rules; tests run native output through web modules. | Native defines its own conventions; web checks consume and never gate. |

Highest leverage: remove the `assets_dir` input from the native lowering (items 1–3, 11).

## What the fix looks like

The single room node, in order:

1. **Room class.** One Python class in Turing `src/` holds a room's identity, parent, cell triangles, wall faces (each with its stud centre plane and the room on the other side), openings with their arch, contents, and its clock state. Its methods include the wall press (move a face, clamp against the neighbour across the edge, update both sides at the shared stud centre plane), the containment test, and opening/arch generation. It borrows `RoomGraph`'s opening and capability shape and the walk's floor-surface data; it subscribes to neither.
2. **The missing compile path**, in this order:
   - a `ClassSchema` → `nodus.table-class.v1` emitter with annotation-to-storage mapping;
   - a method → row lowering that keeps `self.<field>` as column bindings;
   - a `body_reference` binder against the tool registry, an ABI to attach a schema with methods to a module, and canvas persistence of it.
3. **The map canvas is the tree.** One table per room, bound to the Room class, in place of today's empty place modules; edges are the openings. Racks and machines nest under the room whose cell contains them. Terrain rooms (outside above ground, outside below ground) are rooms of the same class. The stairwell becomes laundry, stairwell and entry gallery, with the wall and the two casings.
4. **Delete the parallels.** `geometry_group_rooms`, `room_id` / `home_room` tags, `FLOORS` and `room_contracts`, `graph["rooms"]` boxes, `ROOM_SHELLS`/`FURNISHABLE`/`WINDOW_SLOTS`, the ~24 domain name lists, the photo/dark/bright studio shims, the `room_timing` second canvas, the MapState room columns, the C++ `Place`, `power_room` prefix inference, and the wall-press key prefix. Each consumer asks the room node instead.
5. **Native-first.** Cut the native lowering's dependency on the web export (items 1–3 above), so the room node and the wall press no longer pass through it.
