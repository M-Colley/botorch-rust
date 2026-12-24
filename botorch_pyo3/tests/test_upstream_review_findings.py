"""Regression tests for defects that a review of open BoTorch pull requests found
and that also applied to the port."""

# ruff: noqa: E402
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from botorch_rs.acquisition._torch_backend_acquisition import _log_ei
from botorch_rs.acquisition.analytic import (
    ExpectedImprovement,
    LogExpectedImprovement,
    LogProbabilityOfImprovement,
    ProbabilityOfImprovement,
)
from botorch_rs.acquisition.objective import ExpectationPosteriorTransform
from botorch_rs.models import HeterogeneousMTGP, SingleTaskGP
from botorch_rs.models.empirical_gps.utils import LinearInterpolation1D
from botorch_rs.models.kernels import InfiniteWidthBNNKernel
from botorch_rs.models.transforms.utils import nanstd

pytestmark = pytest.mark.filterwarnings("ignore")

TKW = {"dtype": torch.double}


@pytest.mark.parametrize(
    "acqf_cls",
    [
        ExpectedImprovement,
        LogExpectedImprovement,
        ProbabilityOfImprovement,
        LogProbabilityOfImprovement,
    ],
)
def test_best_f_with_output_dimension(acqf_cls):  # meta-pytorch/botorch#3453
    X = torch.rand(8, 2, **TKW)
    model = SingleTaskGP(X, X.sum(-1, keepdim=True), backend="torch")
    query = torch.rand(3, 1, 2, **TKW)
    best_f = torch.tensor([1.0, 0.5, 0.0], **TKW)
    expected = torch.stack(
        [acqf_cls(model, best_f=b)(x) for b, x in zip(best_f, query, strict=True)]
    ).view(3)
    for value in (best_f, best_f.unsqueeze(-1)):
        torch.testing.assert_close(acqf_cls(model, best_f=value)(query), expected)
    single = acqf_cls(model, best_f=best_f[:1].view(1, 1))(query)
    torch.testing.assert_close(single, acqf_cls(model, best_f=best_f[0])(query))


def test_log_ei_tail_is_independent_of_other_points():  # meta-pytorch/botorch#3519
    # The tail expansion is only evaluated if there is a point in the tail.
    u = torch.tensor([-1000.0, -20.0, -5.0, -0.5, 2.0], **TKW, requires_grad=True)
    together = _log_ei(u)
    alone = torch.cat([_log_ei(v.unsqueeze(0)) for v in u])
    torch.testing.assert_close(together, alone, rtol=1e-15, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(together.sum(), u), torch.autograd.grad(alone.sum(), u)
    )


def test_nanstd_propagates_infinity():  # meta-pytorch/botorch#3520
    X = torch.tensor([[1.0, float("inf"), 2.0], [1.0, 1.0, float("nan")]], **TKW)
    result = nanstd(X, dim=-1)
    assert torch.isnan(result[0])
    assert result[1] == 0


def test_expectation_transform_accepts_numpy_integers():  # meta-pytorch/botorch#3467
    ExpectationPosteriorTransform(n_w=np.int64(2))
    with pytest.raises(ValueError, match="positive integer"):
        ExpectationPosteriorTransform(n_w=np.float64(2.0))


@pytest.mark.parametrize("evaluate", [False, True])
def test_interpolation_state_after_inference_mode(evaluate):  # meta-pytorch/botorch#3508
    knots = torch.linspace(0, 1, 5, **TKW)
    with torch.inference_mode():
        interpolation = LinearInterpolation1D(knots, knots.square())
        if evaluate:
            interpolation(knots)
    interpolation.load_state_dict(LinearInterpolation1D(knots, knots.pow(3)).state_dict())
    torch.testing.assert_close(interpolation(knots), knots.pow(3))


def test_heterogeneous_conditioning_layouts():  # meta-pytorch/botorch#3484
    Xs = [torch.rand(6, 2, **TKW) for _ in range(2)]
    model = HeterogeneousMTGP(
        train_Xs=Xs,
        train_Ys=[X.sum(-1, keepdim=True) for X in Xs],
        train_Yvars=None,
        feature_indices=[[0, 1], [1, 2]],
        full_feature_dim=3,
    )
    model.eval()
    query = torch.cat([torch.rand(4, 2, **TKW), torch.zeros(4, 1, **TKW)], dim=-1)
    model.posterior(query)
    X = torch.cat([torch.rand(2, 2, **TKW), torch.zeros(2, 1, **TKW)], dim=-1)
    full = torch.as_tensor(model._target_full_inputs(X))
    assert full.shape == (2, 4)
    Y = torch.rand(2, 1, **TKW)
    means = [model.condition_on_observations(x, Y).posterior(query).mean for x in (X, full)]
    torch.testing.assert_close(*means)


def test_neural_kernel_coincident_points():  # meta-pytorch/botorch#3492
    X = torch.rand(5, 3, **TKW)
    model = SingleTaskGP(X, X[:, :1], covar_module=InfiniteWidthBNNKernel(depth=2), backend="torch")
    X2 = torch.cat([X[:2], torch.rand(3, 3, **TKW)])
    full = model.covar_module(X, X2)
    paired = model.covar_module(X, X2, diag=True)
    full = full if isinstance(full, torch.Tensor) else full.to_dense()
    torch.testing.assert_close(full.diagonal(), paired, rtol=1e-14, atol=0)
