"""Compile the fixed-metric ascii_diff checkpoint scorer for streaming inference."""
import inspect
from pathlib import Path

import numpy as np

from src.common.tensors import AbstractTensor
from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import c_backend_repository_ssa_reference
from src.compiler.affine_matmul_solver import _fit_affine
from src.compiler.extraction_contract import ExtractionContract
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.ssa_wasm_backend import emit_ssa_module_to_wasm_core


def specialize_checkpoint(classifier):
    """Recover the affine weights of this classifier and check 24 held-out patches."""
    width, height = classifier.char_size

    def forward(vector):
        patch = AbstractTensor.get_tensor(vector.reshape(1, 1, 1, height, width))
        return np.asarray(classifier.nn_model.forward(patch).tolist()).ravel()

    weights, bias, error, certified = _fit_affine(
        forward, width * height, probe_count=24, seed=0, atol=1e-10, rtol=1e-10,
    )
    if not certified:
        raise ValueError(f"Checkpoint failed affine verification, maximum error {error}")
    return weights.T, bias, error


def glyph_scores(patches, weights, bias):
    return patches @ weights + bias


def classify_patches(patches, weights, bias):
    logits = patches @ weights + bias
    return logits.argmax(dim=1)


def glyph_quadrants(width, height):
    """Area-average four quadrants, splitting an odd middle pixel by coverage."""
    def halves(size):
        first = np.clip(size / 2 - np.arange(size), 0, 1)
        return np.stack((first, 1 - first)) / (size / 2)

    return np.einsum("ih,jw->hwij", halves(height), halves(width)).reshape(height * width, 4)


def fit_appearance(atlas):
    glyph_count, height, width = atlas.shape
    average = glyph_quadrants(width, height)
    descriptors = atlas.reshape(glyph_count, -1) / 255 @ average
    centered = descriptors - descriptors.mean(1, keepdims=True)
    shape_axis = np.linalg.svd(centered, full_matrices=False)[2][0]
    projection = np.column_stack((np.ones(4) / 2, shape_axis))
    return average @ projection, projection


def classify_appearance(patches, encoder, decoder, bias):
    features = patches @ encoder
    logits = features @ decoder + bias
    return logits.argmax(dim=1)


def site_activity(target, base, activity):
    residual = target - base
    return activity + 0.5 * (residual * residual - activity)


def site_edge(activity, excluded):
    return (activity + excluded).argmax(dim=1)


def decay_site_weights(weights, percent):
    return (1.0 - percent * 0.01) * weights


def site_weights(weights, connections):
    return weights + 0.5 * connections * (1.0 - weights)


def site_predict(target, base, weights, connections):
    return base + connections * weights * (target - base)


def site_accept(target, incumbent, proposal, votes):
    old = target - incumbent
    new = target - proposal
    gain = (old * old - new * new) @ votes
    return gain.argmax(dim=1)


def mask_bias(centers, scale):
    return (centers * centers) @ scale


def site_encoder(synthesis, encoder):
    return synthesis @ encoder


def site_classifier(patches, weights, correction_encoder, encoder, decoder, bias):
    features = patches @ encoder + weights @ correction_encoder
    logits = features @ decoder + bias
    return logits.argmax(dim=1)


def plastic_classifier(base, weights, decoder, bias):
    logits = (base + weights) @ decoder + bias
    return logits.argmax(dim=1)


def cold_decoder_update(features, features_transposed, decoder, targets, rate):
    residual = targets - features @ decoder
    return decoder + (features_transposed @ residual) * rate


def tier_add(weights, correction):
    return weights + correction


def tier_loss(target, glyph, sum_channels):
    residual = target - glyph
    return (residual * residual) @ sum_channels


def tier_choose(loss, visits):
    # Highest-averages allocation. A zero-loss tier stays idle.
    return (loss / (visits + 1.0)).argmax(dim=1)


def tier_visits(visits, serviced):
    return visits + serviced


def tier_correction(target, glyph, connections):
    return 0.5 * connections * (target - glyph)


def tier_direct(correction, serviced):
    return correction * serviced


def tier_feedback(correction, serviced, subordinate):
    return correction * serviced + 0.1 * subordinate


def compile_site_graph():
    rows = (64, 8)
    tiers = (64, 3)
    programs = (
        (site_activity, (rows, rows, rows), rows),
        (site_edge, (rows, rows), (64,)),
        (decay_site_weights, (rows, rows), rows),
        (site_weights, (rows, rows), rows),
        (site_predict, (rows, rows, rows, rows), rows),
        (site_accept, (rows, rows, rows, (8, 2)), (64,)),
        (mask_bias, (rows, (8, 1)), (64, 1)),
        (tier_add, (rows, rows), rows),
        (tier_loss, (rows, rows, (8, 1)), (64, 1)),
        (tier_choose, (tiers, tiers), (64,)),
        (tier_visits, (tiers, tiers), tiers),
        (tier_correction, (rows, rows, rows), rows),
        (tier_direct, (rows, rows), rows),
        (tier_feedback, (rows, rows, rows), rows),
    )
    return {fn.__name__: _compile_shaped(fn, tuple(inspect.signature(fn).parameters),
                                         list(shapes), out) for fn, shapes, out in programs}


def compile_site_heads(groups, slots, pixels=40, fast_features=2, fast_only=False):
    heads = {}
    for tier, width, count in (("fast", fast_features, groups), ("refined", 4, slots)):
        if fast_only and tier != "fast":
            continue
        shapes = [(64, pixels), (64, 8), (8, width), (pixels, width), (width, count), (64, count)]
        heads[tier+"_encoder"] = _compile_shaped(site_encoder, ("synthesis", "encoder"),
                                                 [(8, pixels), (pixels, width)], (8, width))
        heads[tier] = _compile_shaped(site_classifier, tuple(inspect.signature(site_classifier).parameters),
                                      shapes, (64,))
    if not fast_only:
        heads["plastic"] = _compile_shaped(plastic_classifier, tuple(inspect.signature(plastic_classifier).parameters),
                                           [(64, 8), (64, 8), (8, slots), (64, slots)], (64,))
    return heads


def compile_cold_decoder_update(glyph_count):
    shapes = [(64, 8), (8, 64), (8, glyph_count), (64, glyph_count), (1, 1)]
    return _compile_shaped(cold_decoder_update, ("features", "features_transposed", "decoder", "targets", "rate"),
                           shapes, (8, glyph_count))


def compile_kernel(pixels, glyph_count, *, classify=False, appearance=False, features=2):
    """Emit a WASM scorer for 64 monochrome patches. RGB contributes three patches per cell."""
    shapes = [(64, pixels), (pixels, glyph_count), (64, glyph_count)]
    forward = classify_patches if classify else glyph_scores
    parameters = ("patches", "weights", "bias")
    if appearance:
        if not classify:
            raise ValueError("The appearance classifier returns glyph indices")
        parameters = ("patches", "encoder", "decoder", "bias")
        shapes = [(64, pixels), (pixels, features), (features, glyph_count), (64, glyph_count)]
        forward = classify_appearance
    return _compile_shaped(forward, parameters, shapes, (64,) if classify else shapes[-1])


def _compile_shaped(forward, parameters, shapes, output_shape):
    entry = forward.__name__
    values = [
        dict(function=entry, parameter=key, storage="span", dtype="float64", rank=2,
             shape=list(shape), python_type="src.common.tensors.abstraction.AbstractTensor")
        for key, shape in zip(parameters, shapes)
    ]
    spec = Path(__file__).resolve().parents[3] / "extraction_contracts/program_extraction.yaml"
    contract = ExtractionContract(spec).with_program_abi({"values": values, "records": {}, "bindings": []})
    module, _, exports = lower_ast_source_to_ssa(
        inspect.getsource(forward), entry, extraction_contract=contract,
        python_bindings={"AbstractTensor": AbstractTensor},
        tensor_ssa_reference=c_backend_repository_ssa_reference(),
        progress_bars=False, progress=lambda msg: None,
    )
    core = emit_ssa_module_to_wasm_core(module, exports[0])
    if not core.complete or list(core.buffer_shapes) != shapes + [output_shape]:
        raise ValueError((core.shortfalls, core.buffer_shapes))
    return core
