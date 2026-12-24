"""Loading a state in eval mode: no stale transforms and no writes to caller data.

BoTorch keeps training inputs transformed with the parameters from before
loading (meta-pytorch/botorch#1471). The Torch models of botorch_rs transform
their training inputs on evaluation and are compared with the source model.
"""

# ruff: noqa: E402
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from botorch_rs.models import (
    HigherOrderGP,
    KroneckerMultiTaskGP,
    MixedSingleTaskGP,
    ModelListGP,
    MultiTaskGP,
    PairwiseGP,
    SingleTaskGP,
    SingleTaskMultiFidelityGP,
    SingleTaskVariationalGP,
)
from botorch_rs.models.transforms.input import Normalize, Warp

TKW = {"dtype": torch.double}


def _normalize(d, upper, indices=None):
    bounds = torch.tensor([[0.0] * d, [upper] * d], **TKW)
    return Normalize(d, indices=indices, bounds=bounds)


def _warp(d, upper, indices=None):
    transform = Warp(d=d, indices=indices or list(range(d)))
    transform._set_concentration(0, upper)
    transform._set_concentration(1, 1.0)
    return transform


MODELS = {
    "exact": lambda X, Y, t: SingleTaskGP(X, Y[:, :1], input_transform=t, backend="torch"),
    "fidelity": lambda X, Y, t: SingleTaskMultiFidelityGP(
        X, Y[:, :1], data_fidelities=[1], input_transform=t, backend="torch"
    ),
    "mixed": lambda X, Y, t: MixedSingleTaskGP(
        X, Y[:, :1], cat_dims=[2], input_transform=t, backend="torch"
    ),
    "multitask": lambda X, Y, t: MultiTaskGP(
        X, Y[:, :1], task_feature=-1, input_transform=t, backend="torch"
    ),
    "kronecker": lambda X, Y, t: KroneckerMultiTaskGP(X, Y, input_transform=t, backend="torch"),
    "higher_order": lambda X, Y, t: HigherOrderGP(X, Y, input_transform=t, backend="torch"),
    "variational": lambda X, Y, t: SingleTaskVariationalGP(
        X, Y[:, :1], input_transform=t, backend="torch"
    ),
    "pairwise": lambda X, Y, t: PairwiseGP(
        X, torch.tensor([[0, 1], [2, 3], [4, 5]]), input_transform=t, backend="torch"
    ),
    "list": lambda X, Y, t: ModelListGP(
        SingleTaskGP(X, Y[:, :1], input_transform=t, backend="torch"),
        SingleTaskGP(X, Y[:, 1:], backend="torch"),
    ),
}


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("assign", [False, True])
@pytest.mark.parametrize("transform", [_normalize, _warp])
@pytest.mark.parametrize("name", MODELS)
def test_load_state_in_eval_mode(name, transform, assign):
    torch.manual_seed(0)
    d = 3 if name in ("mixed", "multitask") else 2
    X = torch.rand(8, d, **TKW)
    if d == 3:
        X[:, 2] = torch.arange(8).remainder(2)
    Y = torch.stack([X.sin().sum(-1), X.cos().sum(-1)], dim=-1)
    indices = [0, 1] if d == 3 else None
    other_X = X.clone()
    other_X[:, :2] = other_X[:, :2] ** 2
    target = MODELS[name](X, Y, transform(d, 1.0, indices))
    source = MODELS[name](other_X, 2 * Y + 1, transform(d, 2.0, indices))
    query = X[:3] if name == "mixed" else X[:3, :2]
    target.eval(), source.eval()
    with torch.no_grad():
        # The first evaluations fill the prediction caches and the
        # variational parameters.
        before = target.posterior(query).mean
        expected = source.posterior(query)
        X_before, Y_before = X.clone(), Y.clone()
        target.load_state_dict(
            {key: value.clone() for key, value in source.state_dict().items()}, assign=assign
        )
        actual = target.posterior(query)
    assert not torch.allclose(before, expected.mean, rtol=1e-6, atol=0.0)
    torch.testing.assert_close(actual.mean, expected.mean)
    torch.testing.assert_close(actual.variance, expected.variance)
    # The models register the caller's training data without a copy.
    assert torch.equal(X, X_before)
    assert torch.equal(Y, Y_before)
