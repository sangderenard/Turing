import numpy as np
import pytest

from src.common.tensors.abstraction import AbstractTensor as AT
from src.common.tensors.abstract_nn import (
    TransformerDecoder, TransformerDecoderLayer, TransformerEncoder, TransformerEncoderLayer,
)
from src.common.tensors.abstract_nn.graph_transformer import ProcessGraphToSSACell
from src.common.tensors.abstract_nn.graph_translation_network import TransformerCellSpec, TransformerUnavailableError
from src.common.tensors.abstract_nn.training_data_store import TrainingView
from src.common.tensors.autograd import GradTape, autograd


def test_encoder_layout_named_state_and_gradients():
    rng = np.random.default_rng(19)
    with AT.use_backend("numpy"):
        autograd.tape = GradTape()
        config = dict(d_model=6, nhead=2, dim_feedforward=10, dropout=0., dtype="float64")
        seq = TransformerEncoder(TransformerEncoderLayer(**config), 2)
        batch = TransformerEncoder(TransformerEncoderLayer(**config, batch_first=True), 2)
        batch.load_state_dict(seq.state_dict())
        assert batch.state_dict()["layers.0.linear1.weight"].shape == (10, 6)
        assert batch.state_dict()["layers.0.norm1.weight"].shape == (6,)
        x = AT.tensor(rng.normal(size=(2, 3, 6)))
        observed = batch(x)
        np.testing.assert_allclose(observed.data, seq(x.transpose(0, 1)).data.transpose(1, 0, 2))
        (observed * AT.tensor(rng.normal(size=x.shape))).sum().backward()
        for parameter in batch.parameters():
            assert np.isfinite(parameter.grad.data).all()


def test_decoder_causal_prefix_and_cross_attention_gradient():
    rng = np.random.default_rng(29)
    with AT.use_backend("numpy"):
        autograd.tape = GradTape()
        layer = TransformerDecoderLayer(6, 2, 8, dropout=0., batch_first=True, norm_first=True, dtype="float64")
        decoder = TransformerDecoder(layer, 1)
        data = rng.normal(size=(2, 4, 6))
        memory = AT.tensor(rng.normal(size=(2, 3, 6))).requires_grad_()
        observed = decoder(AT.tensor(data), memory, tgt_is_causal=True)
        altered = data.copy()
        altered[:, 2:] *= 5
        updated = decoder(AT.tensor(altered), memory, tgt_is_causal=True)
        np.testing.assert_allclose(observed.data[:, :2], updated.data[:, :2], atol=1e-12)
        loss = (observed * AT.tensor(rng.normal(size=observed.shape))).sum()
        grad, = autograd.grad(loss, [memory])
        assert np.isfinite(grad.data).all() and np.linalg.norm(grad.data) > 0


def test_process_graph_to_ssa_cell_uses_paired_views_and_requires_checkpoint():
    with AT.use_backend("numpy"):
        spec = TransformerCellSpec("process_graph", "ssa", 3, model_width=4,
                                   attention_heads=2, encoder_layers=1, decoder_layers=1,
                                   feed_forward_width=6, maximum_tokens=5)
        vocabulary = (257 ** 30, 257 ** 31, 257 ** 32)
        cell = ProcessGraphToSSACell(spec, vocabulary)
        pg = TrainingView(1, 7, "process_graph", "graph-sha", ("a", "b"), vocabulary[:2])
        ssa = TrainingView(2, 7, "ssa", "ssa-sha", ("c",), vocabulary[2:])
        source, prefix, target = cell.teacher_inputs(pg, ssa)
        assert source.tolist() == [[2, 3]]
        assert prefix.tolist() == [[0, 4]]
        assert target.tolist() == [[4, 1]]
        assert cell(source, prefix).shape == (1, 2, 5)
        with pytest.raises(TransformerUnavailableError, match="trained checkpoint"):
            cell.predict(pg.token_ids)


@pytest.mark.parametrize("kind", ["attention", "encoder", "decoder"])
def test_transformer_shared_forward_executes_through_llvm(kind, tmp_path):
    from src.common.tensors.abstract_nn.functional import scaled_dot_product_attention
    from src.common.tensors.accelerator_backends.ssa_backend import SSATensorOperations, SSATensorProgram
    from src.compiler.llvm_training_runtime import compile_native_graph_forward
    from src.compiler.ssa_llvm_backend import prepare_artifact_execution

    rng = np.random.default_rng(34)
    program = SSATensorProgram(kind)
    bindings, host = {}, {}

    def bind(name, data):
        host[name] = data
        bindings[name] = SSATensorOperations.input(program, data.shape)
        return bindings[name]

    with AT.use_backend("numpy"):
        if kind == "attention":
            names = ("query", "key", "value")
            inputs = [rng.normal(size=(2, 4)) for _ in names]
            expected = scaled_dot_product_attention(*map(AT.tensor, inputs)).data
            actual = scaled_dot_product_attention(*(bind(name, data) for name, data in zip(names, inputs)))
        else:
            cls = TransformerEncoderLayer if kind == "encoder" else TransformerDecoderLayer
            layer = cls(4, 2, 6, dropout=0., batch_first=True, dtype="float64").eval()
            names = ("src",) if kind == "encoder" else ("tgt", "memory")
            inputs = [rng.normal(size=(1, 2 if which == 0 else 3, 4)) for which in range(len(names))]
            masks = {"tgt_mask": np.array([[0., -np.inf], [0., 0.]])} if kind == "decoder" else {}
            expected = layer(*map(AT.tensor, inputs), **{key: AT.tensor(x) for key, x in masks.items()}).data
            for path, parameter in list(layer.named_parameters()):
                owner = layer
                *parents, leaf = path.split(".")
                for parent in parents:
                    owner = getattr(owner, parent)
                value = bind(path, parameter.data.copy())
                value._nn_parameter = True
                owner.register_parameter(leaf, value)
            with program.activate():
                actual = layer(*(bind(name, data) for name, data in zip(names, inputs)),
                               **{key: bind(key, data) for key, data in masks.items()})
    result = compile_native_graph_forward(actual, bindings=bindings, source=kind,
                                          name=f"transformer_{kind}", directory=tmp_path)
    values = {value_id: host[name] for name, value_id in result.input_value_ids.items()
              if value_id in result.artifact.buffer_order}
    execution = prepare_artifact_execution(result.artifact, values).run()
    observed = np.asarray(execution.buffers[result.output_value_ids[0]]).reshape(expected.shape)
    np.testing.assert_allclose(observed, expected, atol=1e-10, rtol=1e-10)
