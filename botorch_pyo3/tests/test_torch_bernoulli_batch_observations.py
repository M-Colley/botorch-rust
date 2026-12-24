"""Bernoulli observations with more batch dimensions than the latent function
(cornellius-gp/gpytorch#2556)."""

# ruff: noqa: E402
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from types import SimpleNamespace

from botorch_rs.models._torch_backend_variational_likelihoods import TorchBernoulliLikelihood


@pytest.mark.parametrize("batch_shape", [(), (3,), (20,), (4, 3)])
@pytest.mark.parametrize("method", ["expected_log_prob", "log_marginal"])
def test_extra_batch_dimensions(method, batch_shape):
    like = torch.zeros((), dtype=torch.double)
    # 20 quadrature points, so that a batch of 20 could be confused with them.
    likelihood = TorchBernoulliLikelihood(SimpleNamespace(num_locs=20), like)
    mean = torch.randn(5, dtype=torch.double, requires_grad=True)
    variance = torch.rand(5, dtype=torch.double) + 0.1
    y = torch.randint(0, 2, (*batch_shape, 5), dtype=torch.double)
    evaluate = getattr(likelihood, method)
    result = evaluate(y, SimpleNamespace(mean=mean, variance=variance))
    expected = evaluate(y, SimpleNamespace(mean=mean.expand_as(y), variance=variance.expand_as(y)))
    assert result.shape == y.shape
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(
        torch.autograd.grad(result.sum(), mean), torch.autograd.grad(expected.sum(), mean)
    )
