// The Living Map's exact compiled WASM step and collider contact selection.
// These two function bodies are copied from abstract_ui_div_map.py and checked
// against their source. Studio supplies its own displayed room and collider map.
export function createLivingMapPhysicsStepper({physicsRuntime,shaderViewer}) {
function selectWallContact(position, radius, excludedObject = null) {
  let selected = null;
  shaderViewer.colliders.forEach(collider => {
    if (collider.objectIdentity === excludedObject || collider.surface) return;
    const [minimumX, minimumY, minimumZ] = collider.minimum;
    const [maximumX, maximumY, maximumZ] = collider.maximum;
    if (position[1] + radius <= minimumY || position[1] - radius >= maximumY ||
        position[0] < minimumX - radius || position[0] > maximumX + radius ||
        position[2] < minimumZ - radius || position[2] > maximumZ + radius) return;
    const closestX = Math.max(minimumX, Math.min(maximumX, position[0]));
    const closestZ = Math.max(minimumZ, Math.min(maximumZ, position[2]));
    if ((position[0] - closestX) ** 2 + (position[2] - closestZ) ** 2 > radius ** 2) return;
    const faces = [
      {penetration: position[0] + radius - minimumX, normal: [1, 0], plane: minimumX},
      {penetration: maximumX + radius - position[0], normal: [-1, 0], plane: -maximumX},
      {penetration: position[2] + radius - minimumZ, normal: [0, 1], plane: minimumZ},
      {penetration: maximumZ + radius - position[2], normal: [0, -1], plane: -maximumZ},
    ].filter(face => face.penetration >= 0)
      .sort((left, right) => left.penetration - right.penetration);
    const face = faces[0];
    if (face && (!selected || face.penetration < selected.penetration)) {
      selected = {...face, collider};
    }
  });
  return selected;
}

function runCompiledPhysicsState(position, velocity, radius, dt,
                                 overrides = {}, excludedObject = null) {
  const instance = physicsRuntime.instance;
  const plugin = physicsRuntime.plugin;
  if (!instance || !plugin?.abi || dt <= 0) return null;
  const contact = selectWallContact(position, radius, excludedObject);
  const dynamic = {
    position_x: position[0], position_y: position[1], position_z: position[2],
    velocity_x: velocity[0], velocity_y: velocity[1], velocity_z: velocity[2],
    dt, obstacle_active: contact ? 1 : 0,
    obstacle_normal_x: contact?.normal[0] || 0,
    obstacle_normal_z: contact?.normal[1] || 0,
    obstacle_plane: contact?.plane || 0,
    radius, ...overrides,
  };
  const memory = new Float64Array(instance.exports.memory.buffer);
  plugin.abi.input_names.forEach((name, index) => {
    const value = dynamic[name] ?? physicsRuntime.parameters.get(name) ?? 0;
    memory[plugin.abi.input_offsets[index] / 8] = value;
  });
  instance.exports[plugin.entrypoint](0);
  const result = {};
  plugin.abi.output_names.forEach((name, index) => {
    result[name] = memory[plugin.abi.output_offsets[index] / 8];
  });
  if (!Object.values(result).every(Number.isFinite)) return null;
  return {...result, contactIdentity: contact?.collider.identity || null,
    contactRuntimePartId: contact?.collider.runtimePartId || 0};
}
  return runCompiledPhysicsState;
}

export async function instantiateLivingMapPhysics(plugin) {
  if(plugin?.capability!=='physics'||plugin.abi?.kind!=='ssa-scalar-arena-v0'||
      typeof plugin.binary_base64!=='string')throw Error('The Living Map compiled physics product is missing');
  const bytes=Uint8Array.from(atob(plugin.binary_base64),c=>c.charCodeAt(0));
  const result=await WebAssembly.instantiate(bytes);
  if(typeof result.instance?.exports?.[plugin.entrypoint]!=='function'||
      !(result.instance.exports.memory instanceof WebAssembly.Memory))
    throw Error('The Living Map physics product does not match its published ABI');
  return result.instance;
}
