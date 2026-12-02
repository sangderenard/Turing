"""Package the two compiled modules and checkpoint data without a browser runtime."""
from base64 import b64decode
import json
from zipfile import ZIP_DEFLATED, ZipFile


def write_kernel_archive(profiles, destination, shaders, scaler):
    manifest = {
        "batch": 64,
        "scoreArguments": ["patches[64,P]", "weights[P,G]", "bias[64,G]", "scores[64,G]"],
        "classifyArguments": ["patches[64,P]", "weights[P,G]", "bias[64,G]", "int64 glyphIds[64]"],
        "scoreLayout": "row-major float64 little-endian, pointers in bytes",
        "input": "P normalized monochrome pixels per patch, R/G/B submitted independently",
        "weights": "Weights are stored in [P,G] order. Repeat the G biases for each batch row.",
        "atlas": "G consecutive top-down 8-bit masks, indexed in ramp order.",
        "profiles": [],
    }
    files = {"wasm": "score.wasm", "classifierWasm": "classify.wasm", "weights": "weights.f64le",
             "bias": "bias.f64le", "atlas": "atlas.u8"}
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
        manifest["resizer"] = {**{k:v for k,v in scaler.items() if k!="wasm"},
            "kernel":"lanczos3.wasm","arguments":["distance[1,64]","at_center[1,64]","tap[1,64]"],
            "application":"webgl2/resize.glsl, horizontal then vertical, truncated normalized edge support"}
        archive.writestr("lanczos3.wasm", b64decode(scaler["wasm"]))
        for name,source in shaders.items():
            archive.writestr("webgl2/"+name+".glsl",source)
        for profile in profiles:
            folder = profile["name"].lower().replace(" ", "-")
            item = {key: profile[key] for key in ("name", "ramp", "w", "h", "entry", "reserved", "classifierEntry", "classifierReserved")}
            item["directory"] = folder
            manifest["profiles"].append(item)
            if "encoder" in profile:
                item["glyphCount"]=profile["glyphCount"]
                item["polarity"]="Second half of atlas reverses ink and paper."
                item["classifyArguments"]=["patches[64,P]","encoder[P,2]","decoder[2,G]","bias[64,G]","int64 glyphIds[64]"]
                for key in ("encoder","decoder"):
                    archive.writestr(f"{folder}/{key}.f64le",b64decode(profile[key]))
            for key, filename in files.items():
                archive.writestr(f"{folder}/{filename}", b64decode(profile[key]))
            if "refiner" in profile:
                spec=profile["refiner"]
                item["refiner"]={key:spec[key] for key in ("entry","reserved","features","slots","labels")}
                item["refiner"].update(directory=f"{folder}/refiner",arguments=[
                    "patches[64,P]","encoder[P,F]","decoder[F,S]","bias[64,S]","int64 slots[64]"],
                    routing="Group patches by first classifier ID. Select its row in each weight bank. Repeat that bank's bias for 64 rows. Map winning local slot through bins[group,S] to a mask in refiner/atlas.u8.",
                    weightLayout="Contiguous groups of float64 little-endian matrices or bias vectors. bins.u8 holds the row-major group-to-atlas map.")
                for key,filename in (("wasm","classify.wasm"),("atlas","atlas.u8"),("bins","bins.u8"),
                                     ("encoder","encoder.f64le"),("decoder","decoder.f64le"),("bias","bias.f64le")):
                    archive.writestr(f"{folder}/refiner/{filename}",b64decode(spec[key]))
                plastic=spec["plastic"]
                location=f"{folder}/plastic"
                desc=dict(directory=location,batch=64,channels=8,activeEdges=3,
                    state="Separate Fast, Refined and Plastic float64 banks, eight weights per RGB site, initially zero.",
                    learning="One local correction per serviced site. Plastic feeds Refined at 0.1, and the combined Refined correction feeds Fast at 0.1. Only Plastic weights decay, on each training update.",
                    scheduling="Highest current eight-region squared glyph error divided by one plus prior direct visits. Browser frame slack grants the worker bounded batches.",
                    axes="Row-major float64 spatial/contrast projection [40,8]. Project the released refiner masks to derive the site decoder.",
                    kernels={})
                archive.writestr(f"{location}/axes.f64le",b64decode(plastic["axes"]))
                archive.writestr(f"{location}/synthesis.f64le",b64decode(plastic["synthesis"]))
                for name,kernel in plastic["kernels"].items():
                    desc["kernels"][name]={k:kernel[k] for k in ("entry","reserved","shapes","dtype")}
                    archive.writestr(f"{location}/{name}.wasm",b64decode(kernel["wasm"]))
                item["plastic"]=desc
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))
