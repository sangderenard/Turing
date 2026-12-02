"""Compile the fixed-checkpoint score operation through Turing and bundle the standalone page."""
from pathlib import Path
import base64
from functools import lru_cache
import json
import numpy as np
import sys
from kernel_archive import write_kernel_archive

root = Path(__file__).resolve().parent
turing = root.parents[2]
sys.path.insert(0,str(turing))
from src.rendering.ascii_diff.compiled_score import compile_kernel, compile_site_graph, compile_site_heads, compile_cold_decoder_update, fit_appearance, glyph_quadrants
from src.rendering.ascii_diff.lanczos import compile_lanczos3

compile_kernel=lru_cache(maxsize=None)(compile_kernel)
compile_site_graph=lru_cache(maxsize=None)(compile_site_graph)
compile_site_heads=lru_cache(maxsize=None)(compile_site_heads)
compile_cold_decoder_update=lru_cache(maxsize=None)(compile_cold_decoder_update)


def reversible_profile(original):
    h,w=original["h"],original["w"]
    masks=np.frombuffer(base64.b64decode(original["atlas"]),np.uint8).reshape(-1,h,w)
    encoder,projection=fit_appearance(masks)
    masks=np.concatenate((masks,255-masks))
    centers=(masks.reshape(len(masks),h*w)/255) @ glyph_quadrants(w,h) @ projection
    decoder=2*centers.T
    def encode(a):return base64.b64encode(a.tobytes(order="C")).decode()
    return dict(name="Reversible ink",w=w,h=h,ramp=original["ramp"]*2,
                glyphCount=len(original["ramp"]),atlas=encode(masks),encoder=encode(encoder.astype("<f8")),
                decoder=encode(decoder.astype("<f8")),weights=encode((encoder@decoder).astype("<f8")),
                bias=encode((-np.sum(centers**2,axis=1)).astype("<f8")))


def monochrome_profile(source):
    masks=np.frombuffer(base64.b64decode(source["atlas"]),np.uint8).reshape(-1,source["h"],source["w"])
    encoder,projection=fit_appearance(masks)
    centers=(masks.reshape(len(masks),-1)/255) @ glyph_quadrants(source["w"],source["h"]) @ projection
    decoder=2*centers.T
    encode=lambda a:base64.b64encode(a.astype("<f8").tobytes(order="C")).decode()
    return dict(name="Monochrome · "+source["name"],glyphSet=source["name"],colorMode="mono",
                w=source["w"],h=source["h"],ramp=source["ramp"],
                atlas=source["atlas"],encoder=encode(encoder),decoder=encode(decoder),
                weights=encode(encoder@decoder),bias=encode(-np.sum(centers**2,axis=1)),
                glyphCount=source.get("glyphCount",len(source["ramp"])))


def extended_profile(coarse, expanded=True):
    from src.rendering.ascii_diff.glyph_refiner import (
        FANOUT, extended_atlas, area_encoder, train_shortlists, fit_axes, local_weights,
    )
    def decode(key, dtype):
        return np.frombuffer(base64.b64decode(coarse[key]),dtype=dtype)
    def encode(array):
        return base64.b64encode(array.tobytes(order="C")).decode("ascii")
    pixels=coarse["w"]*coarse["h"]
    if expanded:
        atlas,labels,lookup,_=extended_atlas()
    else:
        atlas=decode("atlas",np.uint8).reshape(-1,pixels)
        labels=[{"char":c,"reversed":False} for c in coarse["ramp"]]
        lookup={mask.tobytes():i for i,mask in enumerate(atlas)}
    areas=area_encoder(coarse["w"],coarse["h"])
    coarse_ids=[lookup[m.tobytes()] for m in decode("atlas",np.uint8).reshape(-1,pixels)]
    groups=len(coarse["ramp"])
    if "encoder" in coarse:
        encoder=decode("encoder","<f8").reshape(pixels,-1)
        decoder=decode("decoder","<f8").reshape(encoder.shape[1],groups)
    else:
        encoder=decode("weights","<f8").reshape(pixels,groups)
        decoder=np.eye(groups)
    fast=(encoder,decoder,decode("bias","<f8"))
    counts,bins=train_shortlists(atlas,areas,fast,coarse_ids,coarse["w"],coarse["h"])
    centers=atlas/255 @ areas
    banks=[local_weights(areas,centers[ids],fit_axes(centers[ids],counts[g,ids]+1,4)) for g,ids in enumerate(bins)]
    active=np.unique(bins)
    if len(active)>256:
        raise ValueError("This fitted atlas exceeds the browser's R8UI glyph-index format")
    program=compile_kernel(pixels,FANOUT,classify=True,appearance=True,features=4)
    refiner=dict(wasm=base64.b64encode(program.binary).decode(),entry=program.name,reserved=program.reserved_bytes,pixels=pixels,
                 features=4,slots=FANOUT,labels=[labels[i] for i in active],atlas=encode(atlas[active]),
                 bins=encode(np.searchsorted(active,bins).astype("u1")))
    for name,values in zip(("encoder","decoder","bias"),zip(*banks)):
        refiner[name]=encode(np.stack(values).astype("<f8"))
    def kernel_spec(core):
        return dict(wasm=base64.b64encode(core.binary).decode(),entry=core.name,reserved=core.reserved_bytes)
    # Orthonormal contrast channels on the eight area samples. Each live site
    # grows its own sparse connections; the initial site weights are zero.
    basis=np.array([[(-1)**((i & j).bit_count()) for j in range(8)] for i in range(8)])/np.sqrt(8)
    cores=compile_site_graph()
    cores.update(compile_site_heads(groups,FANOUT,pixels,encoder.shape[1]))
    cores["project"]=compile_kernel(pixels,8)
    cores["select"]=compile_kernel(8,FANOUT,classify=True)
    axes=areas@basis
    refiner["plastic"]=dict(axes=encode(axes.astype("<f8")),
        synthesis=encode(np.linalg.pinv(axes).astype("<f8")),
        kernels={k:{**kernel_spec(v),"shapes":v.buffer_shapes,"dtype":v.buffer_dtypes[-1]} for k,v in cores.items()})
    refiner["fast"]=dict(encoder=encode(encoder.astype("<f8")),decoder=encode(decoder.astype("<f8")),bias=coarse["bias"])
    cold_heads=compile_site_heads(groups,FANOUT,pixels,8,True)
    cold_centers=(decode("atlas",np.uint8).reshape(groups,pixels)/255)@axes
    cold_teacher=compile_kernel(8,groups,classify=True)
    cold_fit=compile_cold_decoder_update(groups)
    refiner["cold"]=dict(encoder=encode(axes.astype("<f8")),decoder=encode(np.zeros((8,groups))),
        bias=encode(np.zeros(groups)),teacherWeights=encode((2*cold_centers.T).astype("<f8")),
        teacherBias=encode((-np.sum(cold_centers**2,axis=1)).astype("<f8")),
        kernels={**{k:{**kernel_spec(cold_heads[k]),"shapes":cold_heads[k].buffer_shapes,"dtype":cold_heads[k].buffer_dtypes[-1]} for k in ("fast","fast_encoder")},
                 "teacher":{**kernel_spec(cold_teacher),"shapes":cold_teacher.buffer_shapes,"dtype":cold_teacher.buffer_dtypes[-1]},
                 "fit":{**kernel_spec(cold_fit),"shapes":cold_fit.buffer_shapes,"dtype":cold_fit.buffer_dtypes[-1]}})
    if not expanded:
        return refiner
    return {**coarse,"name":"Extended refiner","refiner":refiner,
            "glyphCount":len({labels[i]["char"] for i in active})}

def visual_assets():
    import ast
    import math
    from src.compiler.extraction_contract import ExtractionContract
    from src.compiler.glsl_project_ir import compile_glsl_project_to_webgl
    from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
    from src.compiler.ssa_wasm_backend import emit_ssa_module_to_wasm_core

    source_dir = turing/"src/rendering/ascii_diff"
    shaders = {}
    for key, filename in (("vertex","stream.vert"),("pack","stream_pack.frag"),("atlas","stream_atlas.frag"),("resize","stream_resize.frag"),("ghost","stream_ghost.frag")):
        stage = "vertex" if key == "vertex" else "fragment"
        result = compile_glsl_project_to_webgl((source_dir/filename).read_text(),source_name=filename,stage_hint=stage)
        if not result.complete:
            raise ValueError(result.diagnostics)
        shaders[key] = result.source
    motion = {}
    for filename, name in (("clock_renderer.py","hand_vector"),("roll_demo.py","roll_displacement")):
        source = (source_dir/filename).read_text(encoding="utf-8")
        function = next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name)
        module, _, exports = lower_ast_source_to_ssa(ast.get_source_segment(source,function),name,
            extraction_contract=ExtractionContract(turing/"extraction_contracts/program_extraction.yaml").with_program_abi({"values":[dict(function=name,parameter=a.arg,storage="scalar",dtype="float64",rank=0,shape=[],python_type="float") for a in function.args.args],"records":{},"bindings":[]}),
            python_bindings={"math":math},progress_bars=False,progress=lambda _:None)
        binary = emit_ssa_module_to_wasm_core(module,exports[0])
        if not binary.complete:
            raise ValueError(binary.shortfalls)
        print(name,binary.parameters,binary.buffer_dtypes,flush=True)
        motion[name] = dict(wasm=base64.b64encode(binary.binary).decode(),entry=binary.name,reserved=binary.reserved_bytes)
    return shaders,motion

if __name__ == "__main__":
    model = json.loads((root/"model.json").read_text())
    shaders,model["motion"] = visual_assets()
    scale_core = compile_lanczos3()
    scaler = dict(entry=scale_core.name, reserved=scale_core.reserved_bytes,
                  batch=scale_core.buffer_shapes[0][1], wasm=base64.b64encode(scale_core.binary).decode())
    original=next(p for p in model["profiles"] if p["name"]=="Original")
    reversible=reversible_profile(original)
    model["profiles"].append(reversible)
    model["profiles"].append(extended_profile(reversible))
    rgb_profiles=list(model["profiles"])
    for profile in rgb_profiles:
        profile["glyphSet"]=profile["name"]
        profile["colorMode"]="rgb"
    mono_profiles=[monochrome_profile(p) for p in rgb_profiles if "refiner" not in p]
    mono_reversible=next(p for p in mono_profiles if p["glyphSet"]=="Reversible ink")
    mono_extended=extended_profile(mono_reversible)
    mono_extended.update(name="Monochrome · Extended refiner",glyphSet="Extended refiner",colorMode="mono")
    mono_profiles.append(mono_extended)
    model["profiles"].extend(mono_profiles)
    for profile in model["profiles"]:
        w,h=profile["w"],profile["h"]
        count=len(profile["ramp"])
        profile.pop("maskIds",None)
        profile["normalizedBytes"]=base64.b64encode((np.arange(256,dtype=np.float32)/255).astype("<f4").tobytes()).decode()
        scorer = compile_kernel(w*h,count)
        profile.update(wasm=base64.b64encode(scorer.binary).decode(),entry=scorer.name,reserved=scorer.reserved_bytes)
        classifier = compile_kernel(w*h,count,classify=True,appearance="encoder" in profile)
        profile.update(classifierWasm=base64.b64encode(classifier.binary).decode(),
                       classifierEntry=classifier.name,classifierReserved=classifier.reserved_bytes)
    model["adaptive"]={p["colorMode"]+":"+p["glyphSet"]:
        (p["refiner"] if "refiner" in p else extended_profile(p,expanded=False))
        for p in model["profiles"]}
    model["clip"] = base64.b64encode((root/"turing-motion.mp4").read_bytes()).decode()
    model["recordings"] = []
    for manifest in sorted((root/"recordings").glob("*.json")):
        recording = json.loads(manifest.read_text(encoding="utf-8"))
        data = (manifest.parent/recording["file"]).read_bytes()
        model["recordings"].append(dict(id=manifest.stem, label=recording["label"],
                                        mime=recording["mime"], data=base64.b64encode(data).decode()))
    bundle = (root/"page.html").read_text(encoding="utf-8").replace("__MODEL__",json.dumps(model,separators=(",",":")))
    sources=turing/"examples/meowdoku"
    bundle=bundle.replace("__SITE_WORKER__",json.dumps((sources/"ascii_site_worker.js").read_text(encoding="utf-8-sig")))
    bundle=bundle.replace("__SITE_PIPELINE__",(sources/"ascii_site_pipeline.js").read_text(encoding="utf-8-sig"))
    bundle=bundle.replace("__IMAGE_SOURCE__",(sources/"ascii_image_source.js").read_text(encoding="utf-8-sig"))
    dist = root.parent/"web"
    dist.mkdir(exist_ok=True)
    write_kernel_archive(model["profiles"], dist/"ascii-motion-kernels.zip", shaders, scaler)
    binding = (turing/"examples/meowdoku/ascii_motion_pass.js").read_text(encoding="utf-8")
    binding = "const asciiShaders = "+json.dumps(shaders)+";\nconst asciiScaleKernel = "+json.dumps(scaler)+";\n"+binding
    (dist/"ascii-motion.html").write_text(bundle.replace("__POST_PASS__", binding),encoding="utf-8")
    module = binding + "\nconst profiles = " + json.dumps(model["profiles"],separators=(",",":")) + ";\n" + """
export const glyphSets = Object.freeze(profiles.map(p => p.name));
export async function createAsciiPass(name = 'Original') {
  const profile = profiles.find(p => p.name === name);
  if (!profile) throw new RangeError('Unknown glyph set: ' + name);
  const {apply, draw} = await instantiateAsciiPass(profile);
  return {apply, draw};
}
"""
    (dist/"ascii-motion-pass.js").write_text(module,encoding="utf-8")
