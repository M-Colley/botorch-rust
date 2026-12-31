"""The ``LinearTruncatedFidelityKernel`` is positive semi-definite for every power
(meta-pytorch/botorch#2402)."""

# ruff: noqa: E402
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from botorch_rs.models import SingleTaskGP
from botorch_rs.models.kernels import LinearTruncatedFidelityKernel

LENGTHSCALE = 1e4


def _covariance(power, fidelity_dims, backend, X):
    dimension = X.shape[-1]
    kernel = LinearTruncatedFidelityKernel(fidelity_dims=fidelity_dims, dimension=dimension)
    kernel.initialize(power=power)
    # Large lengthscales isolate the polynomial factor of the kernel.
    for module in (kernel.covar_module_unbiased, kernel.covar_module_biased):
        module.initialize(lengthscale=LENGTHSCALE)
    model = SingleTaskGP(X, X[:, :1], covar_module=kernel, outcome_transform=None, backend=backend)
    covariance = model.covar_module(X)
    return covariance if isinstance(covariance, torch.Tensor) else covariance.to_dense()


@pytest.mark.parametrize("backend", ["native", "torch"])
@pytest.mark.parametrize("fidelity_dims", [[1], [1, 2]])
@pytest.mark.parametrize("power", [0.3, 1.0, 1.5, 2.0, 2.7])
def test_kernel_is_positive_semi_definite(power, fidelity_dims, backend):
    dimension = 1 + len(fidelity_dims)
    X = torch.rand(40, dimension, dtype=torch.double, generator=torch.Generator().manual_seed(0))
    covariance = torch.as_tensor(_covariance(power, fidelity_dims, backend, X))
    eigenvalues = torch.linalg.eigvalsh(covariance.detach())
    assert eigenvalues[0] > -1e-13 * eigenvalues[-1]


def polynomial(t, power):
    lower = int(power)
    weight = power - lower
    return (1 - weight) * (1 + t) ** lower + weight * (1 + t) ** (lower + 1)


@pytest.mark.parametrize("backend", ["native", "torch"])
@pytest.mark.parametrize("power", [0.3, 1.0, 2.0, 2.7])
def test_kernel_interpolates_integer_powers(power, backend):
    X = torch.rand(6, 2, dtype=torch.double)
    s = X[:, 1:]
    cross = (1 - s) @ (1 - s).T
    expected = 1 + cross * polynomial(s @ s.T, power)
    covariance = torch.as_tensor(_covariance(power, [1], backend, X)).detach()
    torch.testing.assert_close(covariance, expected, rtol=1e-6, atol=1e-6)
