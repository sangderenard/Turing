// Material names in Studio lists carry the material's own features, read from its PBR row, so a
// material that glows, lets light through or is a metal says so where it is chosen.
// Row layout (PBR16): 0-2 base colour, 3 roughness, 4 metallic, 5 transmission, 6 index,
// 7 opacity, 8-10 emission colour.
const features = new Map();

export function materialFeatures(row) {
  const f = [];
  const glow = Math.max(row[8], row[9], row[10]);
  if (glow > 0) f.push(`glows (${[row[8], row[9], row[10]].map(v => +(+v).toFixed(2)).join(", ")})`);
  if (row[5] > 0) f.push(row[7] < .5 ? "clear" : "translucent");
  if (row[4] >= .5) f.push("metal");
  return f;
}

// Called once with the Studio's material table, before any list is filled.
export function registerMaterialFeatures(ids, readRow) {
  features.clear();
  for (const [name, id] of Object.entries(ids)) if (Number.isInteger(id)) features.set(name, materialFeatures(readRow(id)));
}

export function materialLabel(name) {
  const plain = String(name).replaceAll("_", " ");
  const f = features.get(name);
  return f && f.length ? `${plain} · ${f.join(" · ")}` : plain;
}
