"""Explicit Studio products through the incumbent SSA/WebGPU/WASM pipeline.

No startup hook, default rebuild, endpoint, or publication is added. Callers
must supply a validated scene and an isolated output directory. Topology is
compile-time; the exact authored coordinates remain runtime uniforms.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import math
import sys
import base64
from pathlib import Path

import numpy as np

from meowdoku import fountain3d as F, fountain3d_build as B, studio_contacts
from meowdoku import studio_environment
from meowdoku.studio_environment import StudioEnvironment


def indexed_contact_product(packet, destination, *, active, radius, prefix):
    """Compile exact scene broad/narrow contact as a separate Turing pass.

    The product includes source geometry columns, an explicit continuation
    bound, and the ABI needed to copy its result into the fountain law.
    """
    from meowdoku.studio_contact_index import ContactTriangleIndex, contact_leaf_step_tensor
    from src.common.tensors.accelerator_backends.ssa_backend import SSATensorOperations, SSATensorProgram
    from src.compiler import ssa_webgpu_backend as webgpu
    from src.compiler.work_contract import PRESETS, scoped_work_contract

    index=ContactTriangleIndex.from_packet(packet)
    pad=max(active,len(index.triangles),len(index.nodes))
    node_columns=index.tensor_columns(pad)
    triangle_columns=index.tensor_triangle_columns(pad)
    with scoped_work_contract(PRESETS[B.WGSL_CONTRACT]):
        program=SSATensorProgram("studio_indexed_contact")
        span=lambda:SSATensorOperations.input(program,(pad,))
        point=tuple(span() for _ in range(3));contact_radius=SSATensorOperations.input(program,())
        cursor,distance,source=span(),span(),span()
        normal=tuple(span() for _ in range(3))
        nodes={name:span() for name in node_columns}
        triangles={name:span() for name in triangle_columns}
        with program.activate():
            result=contact_leaf_step_tensor(point,contact_radius,cursor,distance,normal,source,
                                             nodes,triangles,len(index.nodes),64)
        outputs=(result[0],result[1],*result[2],result[3])
        product=webgpu.emit_tensor_program_passes(program.module,"studio_indexed_contact",
                                                  [v.data.value for v in outputs],count=pad)
    if not product.complete:
        raise RuntimeError("incomplete indexed Studio contact product: "+"; ".join(s.format() for s in product.shortfalls))
    leaves=[node for node in index.nodes if node.count]
    low=np.asarray([node.low for node in leaves],np.float64)
    high=np.asarray([node.high for node in leaves],np.float64)
    # Every pair of leaves visited by one point intersects after expanding
    # both AABBs by the contact radius. This pairwise count is a conservative
    # bound on leaves any particle can visit at one position.
    overlap=np.all((low[:,None,:]-2*radius-1e-6<=high[None,:,:]) &
                   (high[:,None,:]+2*radius+1e-6>=low[None,:,:]),axis=2)
    max_leaves=int(np.max(np.sum(overlap,axis=1)))
    rounds=max_leaves+math.ceil(len(index.nodes)/64)+1
    feeds={**{"node_"+name:value for name,value in node_columns.items()},
           **{"triangle_"+name:value for name,value in triangle_columns.items()}}
    inputs={**{"point_"+axis:value for axis,value in zip("xyz",point)},
            "cursor":cursor,"distance":distance,"source":source,
            **{"normal_"+axis:value for axis,value in zip("xyz",normal)},
            **{"node_"+name:nodes[name] for name in nodes},
            **{"triangle_"+name:triangles[name] for name in triangles}}
    names=("cursor","distance","normal_x","normal_y","normal_z","source")
    filename=prefix+".contact.wgsl"
    Path(destination,filename).write_text(product.source,encoding="utf-8",newline="\n")
    return {"wgsl":filename,"wgsl_sha256":hashlib.sha256(product.source.encode()).hexdigest(),
            "node_count":len(index.nodes),"triangle_count":len(index.triangles),
            "pad":pad,"rounds":rounds,"max_overlapping_leaves":max_leaves,
            "radius":float(np.float32(radius)),"steps_per_round":64,
            "static_f32":{name:base64.b64encode(value.astype('<f4',copy=False).tobytes()).decode('ascii')
                          for name,value in feeds.items()},
            "abi":{"bindings":product.bindings,"slots_per_binding":product.slots_per_binding,
                   "slots":product.slots,"groups":list(product.groups),"entries":list(product.entries),
                   "feed_slots":{name:product.feed_slots[value.data.value.id] for name,value in inputs.items()
                                 if value.data.value.id in product.feed_slots},
                   "uniform_index":{"radius":product.uniform_index[contact_radius.data.value.id]},
                   "output_slots":{name:product.output_slots[outputs[i].data.value.id] for i,name in enumerate(names)}}}


def topology(environment):
    return [{"id": part.id, "bodyId": part.body_id, "closed": part.closed,
             "vertices": len(part.vertices), "triangles": part.triangles,
             "materialIds": part.materials} for part in environment.parts]


def digest(environment, pad, active, dt=F.DT, spring_slots=0, pair_contacts=True, graph_digest=""):
    source = "\0".join((B._sources(), inspect.getsource(studio_contacts),
                         inspect.getsource(studio_environment), inspect.getsource(sys.modules[__name__]),
                         json.dumps(topology(environment), sort_keys=True), str(pad), str(active), repr(dt), str(spring_slots),
                         str(pair_contacts), graph_digest))
    if hasattr(environment, "geometry_contract"):
        from meowdoku import studio_mesh_environment, studio_mesh_manifold
        source += "\0" + "\0".join((inspect.getsource(studio_mesh_environment), inspect.getsource(studio_mesh_manifold),
                                    json.dumps(environment.geometry_contract, sort_keys=True)))
    if getattr(environment,"indexed_contact",False):
        from meowdoku import studio_contact_index
        source += "\0"+inspect.getsource(studio_contact_index)
        source += "\0"+json.dumps([part.vertices for part in environment.parts],sort_keys=True)
    return hashlib.sha256(source.encode()).hexdigest()[:20]


def environment_for(packet,*,indexed_contact=False):
    """Explicit source-only product choice; never selects the legacy toy."""
    if packet.get("contact_model") is None:
        return StudioEnvironment(packet)
    from meowdoku.studio_mesh_environment import StudioMeshEnvironment,StudioTriangleSoupEnvironment,CONTACT_MODEL,SOUP_CONTACT_MODEL

    if packet["contact_model"] == SOUP_CONTACT_MODEL:
        return StudioTriangleSoupEnvironment(packet,indexed_contact=indexed_contact)
    if packet["contact_model"] != CONTACT_MODEL:
        raise ValueError("unsupported Studio contact model")
    return StudioMeshEnvironment(packet)


def trace(environment, pad=2, active=1, contract=B.WGSL_CONTRACT, *, dt=F.DT, spring_slots=0, pair_contacts=True):
    from src.common.tensors.accelerator_backends.ssa_backend import SSATensorOperations, SSATensorProgram
    from src.compiler.work_contract import PRESETS, scoped_work_contract
    if type(pad) is not int or type(active) is not int or not 1 <= active <= pad:
        raise ValueError("Studio product requires 1 <= active <= pad")
    names = environment.arguments_with_springs(spring_slots)
    spring_columns = set(F.spring_graph_arguments(spring_slots)) - {"spring_intergrain"} if spring_slots else set()
    with scoped_work_contract(PRESETS[contract]):
        program = SSATensorProgram("fountain_step")
        dynamic=set(getattr(environment,"dynamic_input_names",()))
        bindings = {name: SSATensorOperations.input(program, (pad,) if name in F.STATE + F.CONSTANTS or name in spring_columns or name in dynamic else ())
                    for name in names}
        with program.activate():
            produced = environment.law(pad, active, dt=dt, spring_slots=spring_slots,
                                       pair_contacts=pair_contacts)(*(bindings[name] for name in names))
        outputs = [item.data.value for item in produced]
    return program, outputs, bindings


def passes(environment, pad=2, active=1, *, dt=F.DT, spring_slots=0, pair_contacts=True):
    from src.compiler import ssa_webgpu_backend as webgpu
    from src.compiler.work_contract import PRESETS, scoped_work_contract
    program, outputs, bindings = trace(environment, pad, active, dt=dt,
                                       spring_slots=spring_slots, pair_contacts=pair_contacts)
    ids = {name: int(binding.data.value.id) for name, binding in bindings.items()}
    with scoped_work_contract(PRESETS[B.WGSL_CONTRACT]):
        product = webgpu.emit_tensor_program_passes(
            program.module, "fountain_step", outputs, count=pad,
            name="studio_fountain", iota_args=[ids[name] for name in F.IOTA],
            binding_bytes=F.BINDING_SPLIT_BYTES)
    if not product.complete:
        raise RuntimeError("incomplete Studio native product: " + "; ".join(s.format() for s in product.shortfalls))
    return product, program, outputs, ids


def physical_step(radius, gravity=9.81, rest_overlap_fraction=.01):
    """Existing DEM with a radius-aware fixed step, in real metres/seconds.

    Target at most 1% static spring compression under gravity. Raise stiffness
    with a power-of-two smaller step so the incumbent omega*dt CFL allowance
    is unchanged. This is not a new integrator or a hard-body/CCD claim.
    """
    if not math.isfinite(radius) or not .0001 <= radius <= .2:
        raise ValueError("Studio physical radius must be between 0.1 and 200 mm")
    if not math.isfinite(gravity) or gravity <= 0 or not 0 < rest_overlap_fraction <= .01:
        raise ValueError("invalid Studio contact resolution")
    omega = max(F.OMEGA, math.sqrt(gravity / (rest_overlap_fraction * radius)))
    substeps = 2 ** max(0, math.ceil(math.log2(omega / F.OMEGA_MAX)))
    return {"dt": F.DT / substeps, "omega": omega, "substeps": substeps,
            "gravity": gravity, "rest_overlap_fraction": gravity / (omega * omega * radius)}


def spring_step(resolution, radius, stiffness, damping, max_degree, density=None):
    """Keep the incumbent symplectic step inside the graph's spring/dashpot bound."""
    density=min(row[2] for row in F.SPECIES) if density is None else density
    if not math.isfinite(density) or density<=0:
        raise ValueError("spring node density must be finite and positive")
    mass=(4.0/3.0)*math.pi*radius**3*density
    spring_omega=math.sqrt(2.0*max_degree*stiffness/mass)
    damping_rate=max_degree*damping/mass
    ratio=max(1.0,spring_omega/F.OMEGA_MAX,damping_rate*F.DT)
    if not math.isfinite(ratio):
        raise ValueError("spring material exceeds finite native timestep range")
    substeps=max(resolution["substeps"],2**max(0,math.ceil(math.log2(ratio))))
    result={**resolution,"dt":F.DT/substeps,"substeps":substeps,
            "spring_omega":spring_omega,"spring_damping_rate":damping_rate}
    if not math.isfinite(result["dt"]) or result["dt"]<=0:
        raise ValueError("spring material underflows the native timestep")
    return result


def build(packet, destination, *, radius, pad=2, active=1, wasm=False,
          spring_surface=None, spring_stiffness=None, spring_damping=None,
          spring_density=None, initial_state=None, spring_exterior_start=0,
          indexed_contact=False):
    """Write a genuine ComputeRuntime-compatible product for a validated scene.

    This is an explicit potentially expensive build, never a request-time
    substitute. Default false WASM avoids accidentally launching native
    lowering; opted-in WASM uses graph_wasm, not a handwritten integrator.
    """
    from src.compiler import ssa_webgpu_backend as webgpu
    from src.compiler.deployment_classification import WebGPUComputeCostModel, webgpu_compute_payoff
    if indexed_contact and (spring_surface is None or wasm):
        raise ValueError("indexed contact currently requires a WebGPU spring product")
    environment = environment_for(packet,indexed_contact=indexed_contact)
    resolution = physical_step(radius)
    spring_slots=0
    initial_named_f32={}
    initial_state_f32={}
    if initial_state is not None:
        if set(initial_state)!=set(F.STATE):
            raise ValueError("initial native state must contain every fountain state column")
        for name in F.STATE:
            values=np.asarray(initial_state[name],dtype=np.float32)
            if values.shape!=(pad,) or not np.all(np.isfinite(values)):
                raise ValueError("initial native state is not a finite full-length column")
            initial_state_f32[name]=base64.b64encode(values.astype('<f4',copy=False).tobytes()).decode('ascii')
    if spring_surface is not None:
        from meowdoku.studio_mesh_bake import IndexedMeshSurface
        if not isinstance(spring_surface,IndexedMeshSurface) or len(spring_surface.vertices)!=active or pad!=active:
            raise ValueError("the native spring graph must cover every compiled subject node exactly")
        spring_slots,columns=spring_surface.fountain_spring_columns(
            stiffness=spring_stiffness,damping=spring_damping)
        if type(spring_density) not in (int,float):
            raise ValueError("a spring graph requires authored node density")
        resolution=spring_step(resolution,radius,float(spring_stiffness),float(spring_damping),
                               spring_slots,float(spring_density))
        for name in F.spring_graph_arguments(spring_slots):
            if name=="spring_intergrain":continue
            values=np.asarray(columns[name],dtype=np.float32)
            if values.shape!=(pad,) or not np.all(np.isfinite(values)):
                raise ValueError("spring graph feed is not a finite native column")
            initial_named_f32[name]=base64.b64encode(values.astype('<f4',copy=False).tobytes()).decode('ascii')
    pair_contacts=spring_surface is None
    if spring_surface is not None and not initial_state_f32:
        raise ValueError("a spring graph product needs every displayed initial state column")
    if pair_contacts and active > F.K_RUN_MAX:
        raise ValueError("Studio active count exceeds the exact native neighbor-walk bound")
    uniforms = F.uniforms(n=active, gravity=(0, -9.81, 0))
    # The compiled spring path has no pair-contact search or neighbor walk.
    # Its node count must not be treated as a population of grid neighbors.
    uniforms.update(environment.grid_uniforms(radius, active if pair_contacts else 1))
    uniforms.update(environment.uniforms())
    if spring_surface is not None:uniforms["spring_intergrain"]=F._f32(0)
    if spring_surface is not None:
        for i in range(len(F.SPECIES)):uniforms[f"rho{i}"]=F._f32(spring_density)
    # The single physical radius must reach the species, emitter and swelling
    # paths as well as rs. Never pass it through the toy slider's 5..20mm clamp.
    for i in range(len(F.SPECIES)):
        uniforms[f"r{i}"] = F._f32(radius)
        uniforms[f"swell{i}"] = F._f32(0)
    uniforms["emit_rate"] = F._f32(0)
    uniforms["omega"] = F._f32(resolution["omega"])
    product, program, outputs, ids = passes(environment, pad, active, dt=resolution["dt"],
        spring_slots=spring_slots,pair_contacts=pair_contacts)
    model = WebGPUComputeCostModel()
    payoff = webgpu_compute_payoff(program.module, "fountain_step", outputs=outputs,
                                  model=model, dispatches=product.dispatches)
    names = environment.arguments_with_springs(spring_slots)
    uniform_names = (F.UNIFORMS + (("spring_intergrain",) if spring_slots else ()) +
                     tuple(name for name in environment.input_names if name not in getattr(environment,"dynamic_input_names",())))
    output_ids = [int(v.id) for v in outputs]
    graph_digest=hashlib.sha256(json.dumps((initial_named_f32,initial_state_f32,
        spring_surface.triangles,spring_surface.source_ids),sort_keys=True).encode()).hexdigest() if spring_slots else ""
    fingerprint = digest(environment, pad, active, resolution["dt"],spring_slots,pair_contacts,graph_digest)
    prefix = f"studio_physics_{fingerprint}"
    record = {
        "tag": "studio", "n": active, "pad": pad, "variant": "studio",
        "route": "webgpu-compute" if payoff.pays else "wasm", "verdict": payoff.as_record(), "source_digest": fingerprint,
        "wgsl": prefix + ".wgsl", "display_stride": 1,
        "wgsl_sha256": hashlib.sha256(product.source.encode("utf-8")).hexdigest(),
        "uniforms": {k: float(v) for k, v in uniforms.items()},
        "geometry": {"room": packet["room"], "topology": topology(environment)},
        "wgsl_abi": {
            "count": pad, "workgroup_size": list(product.workgroup_size), "groups": list(product.groups),
            "entries": list(product.entries), "slots": product.slots, "dispatches": product.dispatches,
            "lane_base": product.lane_base, "arena_elements": product.arena_elements,
            "bindings": product.bindings, "slots_per_binding": product.slots_per_binding,
            "storage_bindings_per_pass": product.bindings + 1, "binding_budget": webgpu.MAX_STORAGE_BINDINGS_PER_STAGE,
            "binding_bytes": min(product.slots_per_binding, product.slots) * pad * 4,
            "arguments": list(names), "uniforms": list(uniform_names), "iota": list(F.IOTA), "outputs": list(F.OUTPUTS),
            "feed_slots": {name: product.feed_slots[ids[name]] for name in names if ids[name] in product.feed_slots},
            "uniform_index": {name: product.uniform_index[ids[name]] for name in uniform_names if ids[name] in product.uniform_index},
            "output_slots": {name: product.output_slots[output_ids[k]] for k, name in enumerate(F.OUTPUTS)},
            "backend_identities": [d.as_record() for d in product.backend_identity_decisions],
        },
        "memory": {"arena_bytes": product.arena_elements * 4, "bytes_per_id": product.arena_elements * 4 / pad,
                   "display_ids": pad, "display_bytes": 3 * 20 * pad},
    }
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    contact_record=(indexed_contact_product(packet,destination,active=active,radius=radius,prefix=prefix)
                    if indexed_contact else None)
    (destination / record["wgsl"]).write_text(product.source, encoding="utf-8", newline="\n")
    if wasm:
        from meowdoku import graph_wasm
        shapes = {name: ((pad,) if name in F.STATE + F.CONSTANTS or name in initial_named_f32 else ()) for name in names}
        abi = graph_wasm._compile(prefix, shapes,
            lambda b: environment.law(pad, active, dt=resolution["dt"],spring_slots=spring_slots,
                                      pair_contacts=pair_contacts)(*(b[name] for name in names)),
            F.OUTPUTS, B.WASM_CONTRACT, destination, {"argument_names": list(names), "count": pad})
        record.update(wasm=prefix + ".wasm", wasm_abi=prefix + ".abi.json", wasm_buffers=len(abi["order"]))
        record["route"] = "webgpu-compute" if payoff.pays else "wasm"
    manifest = {
        "schema": B.SCHEMA, "sizes": {"studio": record}, "initial": {}, "emit_span": 0,
        "cost_model": model.__dict__, "initial_named_f32": initial_named_f32,
        "initial_state_f32":initial_state_f32,
        "law": {"arguments": list(names), "state": list(F.STATE), "constants": list(F.CONSTANTS),
                "uniforms": list(uniform_names), "outputs": list(F.OUTPUTS), "diagnostics": list(F.DIAGNOSTICS),
                "dt": resolution["dt"], "runtime_inputs": list(F.RUNTIME_INPUTS + environment.input_names),
                "gravity": 9.81, "k_run_max": F.K_RUN_MAX, "depth_max": F.DEPTH_MAX,
                "static_feeds":list(initial_named_f32),"pair_contacts":pair_contacts,
                "spring_slots":spring_slots},
        "points": {"x": "x", "y": "y", "z": "z", "vx": "vx", "vy": "vy", "vz": "vz",
                   "rgb": ["cr", "cg", "cb"], "live": "shown", "radius": "rad", "rest_speed": .15, "bytes": 20},
        # Sampling is a recording/display interval, not a physics step. Keep
        # the first full-scene frame inside the native handoff's 96-step
        # allowance without changing dt, forces, or any spring/contact law.
        "settle": {**F.SETTLE, "sample": min(96,F.SETTLE["sample"] * resolution["substeps"])
                   if indexed_contact else F.SETTLE["sample"] * resolution["substeps"]},
        "species": [[item[0], radius, *item[2:]] for item in F.SPECIES],
        "scene_schema": packet["schema"], "source_topology": topology(environment),
        "source_frame": packet.get("frame"),
        "scene_digest": hashlib.sha256(json.dumps(packet, sort_keys=True, allow_nan=False).encode()).hexdigest(),
        "contact_resolution": resolution,
    }
    if spring_slots:
        if type(spring_exterior_start) is not int or spring_exterior_start<0:
            raise ValueError("spring exterior start must name a source triangle boundary")
        manifest["spring_graph"]={"digest":graph_digest,"nodes":active,"edges":len(spring_surface.edges),
            "interiorEdges":len(spring_surface.interior_edges),
            "exteriorStart":spring_exterior_start,
            "restVertices":[list(point) for point in spring_surface.vertices],
            "sourceTriangleIds":list(spring_surface.source_ids),
            "triangles":[list(triangle) for triangle in spring_surface.triangles],
            "maxIdentificationOffset":spring_surface.max_identification_offset,
            "intergrain":False,"material":{"nodeRadiusM":radius,"density":float(spring_density),
                                           "stiffness":float(spring_stiffness),"damping":float(spring_damping)}}
    if contact_record is not None:manifest["indexed_contact"]=contact_record
    if hasattr(environment, "geometry_contract"):
        manifest["geometry_contract"] = environment.geometry_contract
    if "sourceCaptureDigest" in packet:
        manifest["source_capture"] = {"capture_digest":packet["sourceCaptureDigest"],
            "mesh_digest":packet.get("sourceMeshDigest"),"revision":packet.get("sourceRevision")}
    (destination / (prefix + ".manifest.json")).write_text(json.dumps(manifest), encoding="utf-8")
    return manifest
