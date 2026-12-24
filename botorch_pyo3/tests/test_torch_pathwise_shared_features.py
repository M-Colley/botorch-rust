"""Linear paths evaluate all samples that share the inputs with one matrix
multiplication."""

# ruff: noqa: E402
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from botorch_rs.sampling.pathwise import GeneralizedLinearPath


@pytest.mark.parametrize(
    ("sample_shape", "batch_shape", "x_batch_shape"),
    [
        ((), (), ()),
        ((4,), (), ()),
        ((4,), (2,), ()),  # the features do not have a batch dimension
        ((4,), (2,), (2,)),
        ((4,), (2,), (1,)),
        ((4, 6), (2,), (2,)),
        ((0,), (2,), (2,)),
        ((4,), (), (4,)),  # one set of inputs per sample
        ((4,), (2,), (7, 4, 2)),
    ],
)
def test_linear_path_matches_elementwise_sum(sample_shape, batch_shape, x_batch_shape):
    q, d = 5, 3
    weight = torch.rand(*sample_shape, *batch_shape, d, dtype=torch.double, requires_grad=True)
    path = GeneralizedLinearPath(feature_map=torch.nn.Identity(), weight=weight)
    x = torch.rand(*x_batch_shape, q, d, dtype=torch.double, requires_grad=True)
    expected = (x * weight.unsqueeze(-2)).sum(dim=-1)
    output = path(x)
    assert output.shape == expected.shape
    torch.testing.assert_close(output, expected)
    torch.testing.assert_close(
        torch.autograd.grad(output.square().sum(), (x, weight)),
        torch.autograd.grad(expected.square().sum(), (x, weight)),
    )


def test_features_are_not_expanded_to_the_sample_shape():
    # The largest tensor saved for the backward pass must not grow with the samples.
    weight = torch.rand(64, 2, 3, dtype=torch.double, requires_grad=True)
    path = GeneralizedLinearPath(feature_map=torch.nn.Identity(), weight=weight)
    x = torch.rand(2, 50, 3, dtype=torch.double, requires_grad=True)
    sizes = []
    with torch.autograd.graph.saved_tensors_hooks(
        lambda t: sizes.append(t.numel()) or t, lambda t: t
    ):
        path(x)
    assert max(sizes) <= max(weight.numel(), x.numel())
