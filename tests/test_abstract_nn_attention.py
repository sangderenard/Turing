import numpy as np
import pytest

from src.common.tensors.abstraction import AbstractTensor as AT
from src.common.tensors.abstract_nn import MultiheadAttention
from src.common.tensors.abstract_nn.functional import scaled_dot_product_attention
from src.common.tensors.autograd import GradTape, autograd


@pytest.fixture(autouse=True)
def numpy_tape():
    previous = autograd.tape
    with AT.use_backend("numpy"):
        autograd.tape = GradTape()
        try:
            yield
        finally:
            autograd.tape = previous


@pytest.mark.parametrize("operation", ["softmax", "log_softmax"])
def test_softmax_family_backward_records_axis(operation):
    values = np.array([[1000., 1001.], [1003., 1002.], [1002., 1004.]])
    weights = np.array([[.2, -.7], [1.5, .8], [.6, .9]])
    logits = AT.tensor(values).requires_grad_()
    y = getattr(logits, operation)(dim=0)
    grad, = autograd.grad((y * AT.get_tensor(weights)).sum(), [logits])

    exp = np.exp(values - values.max(axis=0))
    probabilities = exp / exp.sum(axis=0)
    if operation == "softmax":
        expected = (weights - (weights * probabilities).sum(axis=0)) * probabilities
        np.testing.assert_allclose(y.data, probabilities)
    else:
        expected = weights - weights.sum(axis=0) * probabilities
        np.testing.assert_allclose(y.data, np.log(probabilities))
    np.testing.assert_allclose(grad.data, expected, atol=1e-12)


def test_attention_cross_mask_causal_empty_rows_and_gradients():
    rng = np.random.default_rng(17)
    q, k, v = [AT.tensor(rng.normal(size=shape)).requires_grad_()
               for shape in ((2, 2, 3, 4), (2, 2, 5, 4), (2, 2, 5, 6))]
    visible = np.array([[0, 0, 0, 0, 0], [1, 1, 0, 0, 0], [0, 1, 1, 1, 0]], dtype=bool)
    mask = AT.get_tensor(visible & (np.arange(3)[:, None] >= np.arange(5)))
    out = scaled_dot_product_attention(q, k, v, attn_mask=mask)
    expected = np.zeros(out.shape)
    for row, allowed in [(1, [0, 1]), (2, [1, 2])]:
        scores = (q.data[:, :, row, None] @ k.data[:, :, allowed].swapaxes(-1, -2)) * .5
        weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
        weights /= weights.sum(axis=-1, keepdims=True)
        expected[:, :, row] = (weights @ v.data[:, :, allowed]).squeeze(-2)
    np.testing.assert_allclose(out.data, expected, atol=1e-12)

    grads = autograd.grad((out * out).sum(), [q, k, v])
    locations = ((1, 0, 2, 2), (1, 1, 2, 1), (0, 1, 1, 3))
    for tensor, grad, location in zip((q, k, v), grads, locations):
        assert np.isfinite(grad.data).all()
        original = tensor.data[location]
        delta = 1e-5
        losses = []
        with autograd.no_grad():
            for value in (original + delta, original - delta):
                tensor.data[location] = value
                prediction = scaled_dot_product_attention(q, k, v, attn_mask=mask)
                losses.append(np.square(prediction.data).sum())
        tensor.data[location] = original
        np.testing.assert_allclose(grad.data[location], (losses[0] - losses[1]) / (2 * delta), atol=1e-8)
    np.testing.assert_array_equal(grads[0].data[:, :, 0], 0)
    np.testing.assert_array_equal(grads[1].data[:, :, 3:], 0)
    np.testing.assert_array_equal(grads[2].data[:, :, 3:], 0)


def test_multihead_attention_trains_all_projections():
    rng = np.random.default_rng(13)
    inputs = AT.get_tensor(rng.normal(size=(2, 7, 12)))
    layer = MultiheadAttention(12, 3, batch_first=True, bias=False, dtype="float64")
    result, weights = layer(inputs, inputs, inputs, need_weights=False)
    assert result.shape == (2, 7, 12)
    assert weights is None
    (result * result).mean().backward()
    for parameter in layer.parameters():
        assert np.isfinite(parameter.grad.data).all()
        assert np.linalg.norm(parameter.grad.data) > 0
    with autograd.no_grad():
        for parameter in layer.parameters():
            AT.copyto(parameter, parameter - .02 * parameter.grad)
        updated, _ = layer(inputs, inputs, inputs, need_weights=False)
        assert np.square(updated.data).mean() < np.square(result.data).mean()


def test_multihead_torch_parameter_layout_and_padding():
    layer = MultiheadAttention(4, 2, dtype="float64").eval()
    eye = np.eye(4)
    state = {"in_proj_weight": np.concatenate([eye, eye, eye]), "in_proj_bias": np.zeros(12),
             "out_proj.weight": eye, "out_proj.bias": np.zeros(4)}
    assert {name: value.shape for name, value in layer.state_dict().items()} == {
        name: value.shape for name, value in state.items()
    }
    layer.load_state_dict({name: AT.tensor(value) for name, value in state.items()})
    query = AT.tensor([[[1., 0., 0., 1.]], [[0., 1., 1., 0.]]])
    key = AT.tensor([[[1., 0., 0., 1.]], [[50., 50., 50., 50.]], [[0., 1., 1., 0.]]])
    padding = AT.tensor([[False, True, False]])
    block = AT.tensor([[False, False, True], [True, False, False]])
    out, weights = layer(query, key, key, padding, attn_mask=block, average_attn_weights=False)
    np.testing.assert_allclose(out.data, query.data)
    expected = np.array([[[[1., 0., 0.], [0., 0., 1.]]] * 2])
    np.testing.assert_allclose(weights.data, expected)
    unbatched, mean = layer(query.squeeze(1), key.squeeze(1), key.squeeze(1), padding.squeeze(0), attn_mask=block)
    np.testing.assert_allclose(unbatched.data, query.data[:, 0])
    np.testing.assert_allclose(mean.data, expected[0, 0])


def test_torch_functional_gqa_additive_mask_and_scale():
    rng = np.random.default_rng(15)
    q = AT.tensor(rng.normal(size=(2, 4, 3, 4)))
    k = AT.tensor(rng.normal(size=(2, 2, 5, 4)))
    v = AT.tensor(rng.normal(size=(2, 2, 5, 3)))
    mask = AT.tensor(np.array([0.0, -np.inf, -.7, .25, 0.]))
    grouped = scaled_dot_product_attention(q, k, v, mask, scale=.125, enable_gqa=True)
    repeated = scaled_dot_product_attention(q, k.repeat_interleave(2, dim=-3),
                                           v.repeat_interleave(2, dim=-3), mask, scale=.125)
    np.testing.assert_allclose(grouped.data, repeated.data)
    dropped = scaled_dot_product_attention(q, k, v, dropout_p=1., enable_gqa=True)
    np.testing.assert_array_equal(dropped.data, 0)


def test_multihead_separate_projections_bias_tokens_and_eval_dropout():
    layer = MultiheadAttention(4, 2, dropout=1., kdim=3, vdim=2, add_bias_kv=True,
                               add_zero_attn=True, batch_first=True, dtype="float64")
    assert {name: value.shape for name, value in layer.state_dict().items()} == {
        "q_proj_weight": (4, 4), "k_proj_weight": (4, 3), "v_proj_weight": (4, 2),
        "in_proj_bias": (12,), "bias_k": (1, 1, 4), "bias_v": (1, 1, 4),
        "out_proj.weight": (4, 4), "out_proj.bias": (4,),
    }
    q = AT.tensor(np.ones((2, 3, 4)))
    k = AT.tensor(np.ones((2, 5, 3)))
    v = AT.tensor(np.ones((2, 5, 2)))
    masked = AT.tensor(np.zeros((3, 5), dtype=bool))
    output, weights = layer(q, k, v, attn_mask=masked)
    np.testing.assert_array_equal(output.data, 0)
    np.testing.assert_array_equal(weights.data, 0)
    output, weights = layer.eval()(q, k, v, attn_mask=masked)
    assert output.shape == (2, 3, 4)
    assert weights.shape == (2, 3, 7)
    np.testing.assert_allclose(weights.data.sum(axis=-1), 1)


def test_functional_attention_dropout_scales_surviving_weights():
    q = AT.tensor(np.zeros((8, 1)))
    k = AT.tensor(np.zeros((8, 1)))
    v = AT.tensor(np.eye(8))
    result = scaled_dot_product_attention(q, k, v, dropout_p=.5)
    assert set(np.unique(result.data)) == {0., .25}


def test_pure_python_causal_attention_forward():
    with AT.use_backend("pure_python"):
        q = AT.tensor([[1., 0.], [0., 1.]])
        v = AT.tensor([[2., 3.], [4., 5.]])
        out = scaled_dot_product_attention(q, q, v, is_causal=True)
        fraction = 1. / (1. + np.exp(-(2. ** -.5)))
        np.testing.assert_allclose(out.tolist(), [[2., 3.], [2. + 2. * fraction, 3. + 2. * fraction]])
