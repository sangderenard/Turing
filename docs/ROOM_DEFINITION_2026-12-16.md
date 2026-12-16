# What a room is

Status: definition, 2026-12-16. Companion to `AUDIT_ROOMS_2026-12-16.md`, which
lists the parallel room notions this replaces.

One sentence: **a room is a node of the world graph whose cell is a closed
volume of triangles, made of one or more placed pieces, bounded by the stud
centre planes of its walls, holding everything on its side of them, and
joined to other rooms only through openings.**

Everything below is that sentence read four ways. Nothing else in the code may
say what a room is; every system that needs one asks the node.

## 1. Conceptually

- **A room is a place you can be.** Its identity is the answer to "where am I".
  Two places with a wall between them are two rooms. One place with no wall
  inside it is one room, however many pieces built it (the bright studio after
  its rear extension; an L joined across a removed wall).
- **Rooms tile the world, without gaps or overlaps.** Every point belongs to
  exactly one room. Outside is two rooms: *outside above ground* and *outside
  below ground*, split at grade. A wall is not a room; it is split down its
  stud centre plane between the two rooms it separates. An exterior wall gives
  its outer half to the outside room it faces.
- **Rooms nest.** A room may contain rooms (a house holds its rooms; a closet
  may be a room inside a bedroom). Containment is the graph's parent edge and
  is the same edge the canvas tree uses: world → region → building → room →
  the machines in it → their boards.
- **Rooms connect only through openings.** A door, an arch, a stair, a hatch
  or a portal is an edge between two rooms. The walk map's crossings, the
  sound and light that leak between rooms, cables through a sleeve, and the
  living map's portals are all this one kind of edge.
- **Every room is structural.** Each boundary that carries load carries it
  visibly: every opening has a lintel or an arch, at least the slightest beam
  encased in the wall's own material.

## 2. Programmatically

One class, compiled by Turing and bound to a nodus table
(`oop_schema` → class schema → `generic_object` over the table's object;
`AUDIT_ROOMS_2026-12-16.md` §5 lists the missing link). Sketch:

```python
class Room:
    identity: str                 # the graph node; the only room name
    parent: str | None            # containing room (or building / region)
    kind: str                     # "interior" | "outside_above" | "outside_below" | ...
    pieces: list[Piece]           # placed volumes; the cell is their union
    walls: list[WallFace]         # stud centre planes, each shared with a neighbour
    openings: list[Opening]       # edges: door, arch, stair, portal (portal-record.v1)
    contents: list[str]           # machines placed in the cell, by containment
    fixtures: list[Fixture]       # standard receptacles, switches, dimmers, jacks
    local_clock: Clock            # the room's own time rate (local time)

    # the wall press is the room's own behaviour, not a separate tool
    def press(self, face, distance): ...      # moves a face; its neighbour gets the same plane
    def cell(self) -> Triangles: ...          # closed surface of the pieces' union
    def contains(self, point) -> bool: ...    # the only "which room is this in"
    def adjacent(self) -> list[str]: ...      # rooms across walls and openings
```

- **The cell is derived, never stored twice.** Pieces and wall planes are
  state; triangles are computed from them. The walk floor, the blueprint
  outline, the cutaway, the room's volume for acoustics and HVAC, and the
  canvas's spatial index all read `cell()`.
- **Membership is containment.** A machine belongs to the room whose cell
  contains its origin. No `room_id` tag, no `geometry_group_rooms` table, no
  name prefix.
- **The wall press is a method.** Moving a wall moves one plane that two rooms
  share. The press is the only thing that changes wall geometry, so every
  system that reads `cell()` follows it.
- **Openings are `portal-record.v1` edges.** `src/compiler/portal_record.py`
  already defines a neutral edge with two boundary-attached ends, a frame map
  and transmission. A door is a portal with zero frame offset; a living-map
  portal is one with a non-trivial frame map. One record serves both.

## 3. Visually

- **The room is drawn from its cell.** Floor, wall faces, ceiling and the
  openings cut through them come from the same triangles the walk map and the
  blueprint use. Finishes are per wall face per side (white plaster on the
  bright side of the studio arch, black felt on the dark side).
- **The blueprint shows rooms, not parts.** A plan view is the cells cut at
  eye height. A section is the same cells cut on another plane.
- **The living map is a view of the same graph.** `abstract_ui_div_map`
  already lays out world → region → building → room as nested CSS grid
  cells. Pointed at house rooms, the same view becomes an abstract map of the
  house; pointed at a procedurally generated room graph, it is a plan the
  house builder can realise in triangles.

## 4. Functionally

- **The room is where local time lives.** Each room's clock runs at its own
  rate; the timed devices in it are offered turn bypass by that clock and
  nodus ratio skipping.
- **The room schedules what it holds.** Its table's canvas holds its machines'
  tables, so per-room execution modes and rates apply to everything inside.
- **The room carries standard fixtures.** Receptacles, switches, dimmers, data
  jacks and light points are standard fixture machines the room places on its
  wall faces by policy (height, spacing, near openings), each wired to the
  room's circuit. The studio divider's two dimmers are the first of these; the
  bright studio's in-wall branch receptacle is another. One library of
  fixtures, placed by every room the same way.
- **The room answers the systems that need a place.** Walk (`contains`,
  floors, crossings), power (circuits per room), lighting (fixtures and light
  groups per room), sound and heat (volume, shared walls, openings), the
  occupants roster ("who is in which room"), and the wall press.

## Procedural rooms: the living map and the house together

Today they are halves of one idea:

| | Living map (`abstract_ui_*`) | House (`engine_toy`) |
|---|---|---|
| Room source | generated from a program: module → region, class → building, member → room | authored by hand, room by room |
| Layout | grid division of land (`_grid_positions`), CSS grid | metric pieces, walls at stud centres |
| Openings | portal records with frame maps | doors, arches, stairs |
| Geometry | boxes per room, colliders per wall segment | real wall assemblies, finishes, structure |

Joined through the one `Room` class:

1. **Generate.** The living map's generator emits `Room` nodes: parent,
   kind, a target size and adjacency, openings as portal records.
2. **Realise.** The house builder turns each node into pieces and walls:
   stud walls on shared planes, lintels and arches over openings, finishes by
   side, standard fixtures by policy.
3. **Use.** Both halves then read the same cells: walk, blueprint, power,
   lighting, the living map's view, and nodus scheduling.

So a program's structure can become a building you can walk, and the house
can be browsed as a living map, because both are the same room graph.

## One base class; the house is a subclass that contains subclasses

`Place` is the base class every level extends: it carries the cell, pieces,
walls, openings, fixtures, local clock, `interior`, and the `press` /
`contains` / `cell` behaviour above. `Room(Place)`, `House(Place)`,
`Plot(Place)` and `Region(Place)` extend it; a particular room extends `Room`.

```python
class House(Place):
    bright_studio: BrightStudio        # each field is a Place subclass
    dark_studio: DarkStudio
    stairwell: Stairwell
    outside_above: OutsideAbove
    outside_below: OutsideBelow
    ...
```

The house class is the container: its fields are its rooms, its interior is
the region they tile, and the house is itself a place another region holds.
This is exactly the shape the living map already reads.
`build_introspective_world` turns a class into a building and its members
into rooms, and a member typed as another class becomes a `nested_class`
courtyard portal. Pointed at `House`, it produces the house's own map, each
room a door into its class. The code that defines the house is its map.

## Bigger on the inside: a room whose interior is a world

In the living map a building is a small hull. The aim is that stepping into
one opens a world sized for what it holds: a home, an order, space enough for
expression and industry. A building at one scale is a plot of land at
another, holding its own buildings.

The living map already has the seed. A class member whose type is another
class is classified `nested_class` (`abstract_ui_introspection.py:270`), and
its metaphors are "courtyard portal" and "nested archive": a room that is a
door into another building. Two additions make it the scale change:

1. **A room may own an interior.** `Room.interior: Region | None`, a region
   with its own plots, buildings and rooms, at its own scale. The room's cell
   is its outside (the hull you see); the interior is where you arrive.
2. **Portals carry scale.** `PortalFrameMap` is rigid today (rotation and
   translation). Add a uniform scale `s`:
   `p_to = target_anchor + s · rotation @ (p_from - source_anchor)`,
   `v_to = s · rotation @ v_from`, and the traveller's eye height and step
   scale by `s`. With `s = 1` it is an ordinary door; with `s > 1` a hull opens
   onto land.

The same record works at every level: world → region → building → room →
interior region → buildings → rooms. The depth is bounded by the graph. A
type that contains itself is a portal back to an ancestor, a loop, not an
infinite descent. Each interior is still one room graph, so walk, power,
lighting, local time and nodus scheduling work inside it unchanged.

## Order of work

1. Write `Room` (and `Piece`, `WallFace`, `Opening`, `Fixture`) as Python
   classes; derive `cell()` and `contains()`; make the wall press a method.
2. Build the class → table link (`AUDIT_ROOMS_2026-12-16.md` §5) and bind one
   room: the bright studio, as two pieces.
3. Make the house's rooms `Room` nodes on the map canvas; add the two outside
   rooms; split laundry, stairwell and entry gallery.
4. Standard fixture library: receptacle, switch, dimmer, data jack; placement
   policy per wall face.
5. Point `abstract_ui_div_map` at the house's room graph; then feed the living
   map's generated rooms to the house builder.
6. Delete every parallel room notion the audit lists.
