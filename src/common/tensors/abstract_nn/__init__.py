from .core import Linear, Sequential, Model, RectConv2d, RectConv3d, MaxPool2d, Flatten, wrap_module
from .activations import ReLU, Sigmoid, Tanh, Identity
from .attention import MultiheadAttention
from .functional import scaled_dot_product_attention
from .transformer import TransformerEncoder, TransformerEncoderLayer, TransformerDecoder, TransformerDecoderLayer
from .losses import MSELoss, CrossEntropyLoss, BCEWithLogitsLoss
from .optimizer import Adam
from .perforated import PerforatedLinear
from .perforated_recurrent import PerforatedRecurrentTransition
from .train import train_step, train_loop
from .utils import set_seed
from .module import Module, Parameter, ModuleDict, ParameterDict

# Fused-program and completion-training imports pull in the compiler/repository
# graph stack. Keep ordinary AbstractNN layers lightweight while preserving the
# same public package API for callers that request those facilities.
_LAZY_EXPORTS = {
    "Meta": (".fused_program", "Meta"),
    "OpStep": (".fused_program", "OpStep"),
    "FusedProgram": (".fused_program", "FusedProgram"),
    "build_fused_program": (".fused_program", "build_fused_program"),
    "capture_forward_program": (".fused_program", "capture_forward_program"),
    "capture_backward_program": (".fused_program", "capture_backward_program"),
    "BackwardProgramCapture": (".fused_program", "BackwardProgramCapture"),
    "ProgramRunner": (".fused_program", "ProgramRunner"),
    "ReverseProgramCapture": (".reverse_program", "ReverseProgramCapture"),
    "ReverseProgramResult": (".reverse_program", "ReverseProgramResult"),
    "capture_reverse_fused_program": (".reverse_program", "capture_reverse_fused_program"),
    "retain_uncaptured_outputs": (".reverse_program", "retain_uncaptured_outputs"),
    "CallableCorrection": (".forward_reverse_cycle", "CallableCorrection"),
    "ClippedCorrection": (".forward_reverse_cycle", "ClippedCorrection"),
    "FixedTargets": (".forward_reverse_cycle", "FixedTargets"),
    "FortranCycleArtifact": (".forward_reverse_cycle", "FortranCycleArtifact"),
    "FortranCycleExecutable": (".forward_reverse_cycle", "FortranCycleExecutable"),
    "ForwardReverseCycleCapture": (".forward_reverse_cycle", "ForwardReverseCycleCapture"),
    "ForwardReverseCycleResult": (".forward_reverse_cycle", "ForwardReverseCycleResult"),
    "ForwardReverseSolver": (".forward_reverse_cycle", "ForwardReverseSolver"),
    "GradientCorrection": (".forward_reverse_cycle", "GradientCorrection"),
    "InterpolatedTargets": (".forward_reverse_cycle", "InterpolatedTargets"),
    "capture_forward_reverse_cycle": (".forward_reverse_cycle", "capture_forward_reverse_cycle"),
    "fuse_forward_reverse_program": (".forward_reverse_cycle", "fuse_forward_reverse_program"),
    "CompletionTrainer": (".completion_training", "CompletionTrainer"),
    "sample_document_pairs": (".completion_training", "sample_document_pairs"),
    "encode_text": (".completion_training", "encode_text"),
    "decode_text": (".completion_training", "decode_text"),
    "CompilerTrainingDatabase": (
        ".training_data_store", "CompilerTrainingDatabase",
    ),
    "put_reduced_graph_view": (
        ".training_data_store", "put_reduced_graph_view",
    ),
    "GraphTranslationNetwork": (
        ".graph_translation_network", "GraphTranslationNetwork",
    ),
    "ProcessGraphToSSACell": (".graph_transformer", "ProcessGraphToSSACell"),
    "TransformationWeightMatrix": (
        ".graph_translation_network", "TransformationWeightMatrix",
    ),
    "TransformerCellSpec": (
        ".graph_translation_network", "TransformerCellSpec",
    ),
    "TransformerUnavailableError": (
        ".graph_translation_network", "TransformerUnavailableError",
    ),
}


def __getattr__(name):
    if name not in _LAZY_EXPORTS:
        raise AttributeError(name)
    from importlib import import_module

    module_name, attribute = _LAZY_EXPORTS[name]
    value = getattr(import_module(module_name, __name__), attribute)
    globals()[name] = value
    return value


__all__ = [
    "Module", "Parameter", "ModuleDict", "ParameterDict",
    "Linear", "Sequential", "Model", "RectConv2d", "RectConv3d",
    "MultiheadAttention", "scaled_dot_product_attention",
    "TransformerEncoder", "TransformerEncoderLayer", "TransformerDecoder", "TransformerDecoderLayer",
    "MaxPool2d", "Flatten", "wrap_module", "ReLU", "Sigmoid", "Tanh",
    "Identity", "MSELoss", "CrossEntropyLoss", "BCEWithLogitsLoss", "Adam",
    "PerforatedLinear", "PerforatedRecurrentTransition",
    "train_step", "train_loop", "set_seed", *_LAZY_EXPORTS,
]
