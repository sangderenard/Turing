// Two sides plus thickness (owner, 2026-12-02). A mesh that is not a closed volume is a sheet:
// zero thickness is legal only for opaque materials, and the ray transport then shows the same
// material on both faces. A real sheet (a fixture housing, a shroud, a reflector) has two
// sides and a thickness, so it is made solid here, once, where the part is constructed:
//   - the authored surface stays where it was drawn and keeps its material (the front side);
//   - the back side sits one thickness behind it, away from the `inside` point the authored
//     surface faces, with its own material (default: the front's);
//   - rim faces close every open edge (default: the front's material).
// The result is a closed, consistently outward-wound solid, proved here with the same rule as
// optical_topology.require_closed_outward (every welded edge used twice, once each way, and a
// positive enclosed volume per component). Thickness that would fold the shell through itself
// is refused, never repaired. Precedent: LivePhysicalAperture's finite-thickness iris blades.

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = a => { const n = Math.hypot(...a); return n > 0 ? a.map(v => v / n) : null; };

// Generated vertices that are one point are identical up to float rounding; weld at a grid far
// below any feature (relative 1e-9 of the sheet's extent), checking neighbour cells.
function weld(faces) {
  const points = [], cells = new Map(), index = [];
  let extent = 0;
  for (const f of faces) for (let k = 0; k < 3; k++) for (const v of f[k]) extent = Math.max(extent, Math.abs(v));
  const tol = Math.max(extent, 1) * 1e-9, cell = p => p.map(v => Math.floor(v / tol));
  const find = p => {
    const c = cell(p);
    for (let x = -1; x <= 1; x++) for (let y = -1; y <= 1; y++) for (let z = -1; z <= 1; z++)
      for (const i of cells.get(`${c[0] + x},${c[1] + y},${c[2] + z}`) ?? [])
        if (Math.hypot(...sub(points[i], p)) <= tol) return i;
    points.push(p); const key = c.join(','); cells.set(key, [...(cells.get(key) ?? []), points.length - 1]);
    return points.length - 1;
  };
  for (const f of faces) index.push([find(f[0]), find(f[1]), find(f[2])]);
  return {points, index};
}

const edgeKey = (a, b) => a < b ? `${a},${b}` : `${b},${a}`;

// Closure proof (mirror of optical_topology.require_closed_outward).
export function proveClosedOutward(faces) {
  const {points, index} = weld(faces);
  const signs = new Map(), counts = new Map(), parent = points.map((_, i) => i);
  const root = x => { while (parent[x] !== x) x = parent[x] = parent[parent[x]]; return x; };
  for (const tri of index) {
    if (tri[0] === tri[1] || tri[1] === tri[2] || tri[2] === tri[0]) throw Error('Solid sheet has a degenerate triangle');
    for (let k = 0; k < 3; k++) {
      const a = tri[k], b = tri[(k + 1) % 3], key = edgeKey(a, b);
      counts.set(key, (counts.get(key) ?? 0) + 1); signs.set(key, (signs.get(key) ?? 0) + (a < b ? 1 : -1));
      parent[root(b)] = root(a);
    }
  }
  for (const [key, n] of counts) if (n !== 2 || signs.get(key) !== 0) throw Error('Solid sheet is not closed with consistent winding');
  const volume = new Map();
  for (const tri of index) {
    const [a, b, c] = tri.map(i => points[i]), r = root(tri[0]);
    volume.set(r, (volume.get(r) ?? 0) + dot(a, cross(b, c)));
  }
  for (const v of volume.values()) if (!(v > 0)) throw Error('Solid sheet winding must face outward');
  return true;
}

// faces: [a, b, c, material, normals, group]. thickness: Studio units (> 0). inside: the point the
// authored surface faces (a housing's or shroud's cavity), so the sheet grows away from it.
export function solidifySheet(faces, {thickness, inside, backMaterial, rimMaterial} = {}) {
  if (!(typeof thickness === 'number' && Number.isFinite(thickness) && thickness > 0)) throw RangeError('Sheet thickness must be a positive number');
  if (!Array.isArray(inside) || inside.length !== 3 || !inside.every(Number.isFinite)) throw Error('Sheet thickness needs the point its authored surface faces');
  const {points, index} = weld(faces);
  const tris = index.map(t => [...t]), order = faces.map(() => [0, 1, 2]);
  // Orient: neighbours across a shared edge traverse it in opposite directions.
  const edges = new Map();
  for (const [f, t] of tris.entries()) for (let k = 0; k < 3; k++) {
    if (t[0] === t[1] || t[1] === t[2] || t[2] === t[0]) throw Error('Sheet has a degenerate triangle');
    const key = edgeKey(t[k], t[(k + 1) % 3]);
    edges.set(key, [...(edges.get(key) ?? []), f]);
  }
  for (const list of edges.values()) if (list.length > 2) throw Error('Sheet is not a manifold surface: an edge has more than two faces');
  const runs = (t, a, b) => [0, 1, 2].some(k => t[k] === a && t[(k + 1) % 3] === b);
  const flip = f => { [tris[f][1], tris[f][2]] = [tris[f][2], tris[f][1]]; [order[f][1], order[f][2]] = [order[f][2], order[f][1]]; };
  const component = new Array(tris.length).fill(-1);
  let components = 0;
  for (let seed = 0; seed < tris.length; seed++) {
    if (component[seed] >= 0) continue;
    const queue = [seed]; component[seed] = components;
    while (queue.length) {
      const f = queue.pop(), t = tris[f];
      for (let k = 0; k < 3; k++) {
        const a = t[k], b = t[(k + 1) % 3];
        for (const g of edges.get(edgeKey(a, b))) {
          if (g === f) continue;
          if (component[g] < 0) { component[g] = components; if (runs(tris[g], a, b)) flip(g); queue.push(g); }
          else if (runs(tris[g], a, b)) throw Error('Sheet is not orientable');
        }
      }
    }
    components++;
  }
  const normal = t => cross(sub(points[t[1]], points[t[0]]), sub(points[t[2]], points[t[0]]));
  // The authored side faces `inside`: its winding normal points at it (into the cavity, which is
  // outward of the solid that grows behind it).
  const facing = new Array(components).fill(0);
  for (const [f, t] of tris.entries()) {
    const n = normal(t), centre = [0, 1, 2].map(i => (points[t[0]][i] + points[t[1]][i] + points[t[2]][i]) / 3);
    facing[component[f]] += dot(n, sub(inside, centre));
  }
  for (const [f] of tris.entries()) if (facing[component[f]] < 0) flip(f);
  for (const v of facing) if (v === 0) throw Error('Sheet thickness cannot tell which side faces its inside point');
  // Offset each vertex against the distinct face planes it touches (exact for one, two or three
  // orthogonal planes); refuse folds.
  const planes = points.map(() => []);
  for (const t of tris) { const n = unit(normal(t)); for (const i of t) if (!planes[i].some(m => dot(m, n) > 1 - 1e-9)) planes[i].push(n); }
  const back = points.map((p, i) => {
    const m = unit(planes[i].reduce((s, n) => s.map((v, k) => v + n[k]), [0, 0, 0]));
    const cos = m && Math.min(...planes[i].map(n => dot(m, n)));
    if (!m || !(cos >= .25)) throw Error('Sheet thickness folds through the surface at a sharp crease');
    return p.map((v, k) => v - m[k] * thickness / cos);
  });
  const flat = (a, b, c) => { const n = unit(cross(sub(b, a), sub(c, a))); return [n, n, n]; };
  const out = [];
  for (const [f, t] of tris.entries()) {
    const face = faces[f], [a, b, c] = t.map(i => points[i]);
    out.push([a, b, c, face[3], Array.isArray(face[4]) ? order[f].map(k => face[4][k]) : flat(a, b, c), face[5] ?? 0]);
  }
  for (const [f, t] of tris.entries()) {
    const [a, b, c] = [back[t[0]], back[t[2]], back[t[1]]];
    const n = flat(a, b, c);
    if (dot(n[0], unit(normal(t))) >= 0) throw Error('Sheet thickness folds through the surface');
    out.push([a, b, c, backMaterial ?? faces[f][3], n, faces[f][5] ?? 0]);
  }
  for (const [key, list] of edges) if (list.length === 1) {
    const f = list[0], t = tris[f], k = [0, 1, 2].find(k => edgeKey(t[k], t[(k + 1) % 3]) === key);
    const a = t[k], b = t[(k + 1) % 3], material = rimMaterial ?? faces[f][3], group = faces[f][5] ?? 0;
    const pa = points[a], pb = points[b], qa = back[a], qb = back[b];
    out.push([pb, pa, qa, material, flat(pb, pa, qa), group], [pb, qa, qb, material, flat(pb, qa, qb), group]);
  }
  proveClosedOutward(out);
  return out;
}
