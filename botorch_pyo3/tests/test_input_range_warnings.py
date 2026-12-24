"""Warnings about the ranges of fidelities, inputs and outcomes."""

from __future__ import annotations

import warnings

import pytest

from botorch_rs import settings
from botorch_rs.exceptions.warnings import InputDataWarning
from botorch_rs.models import SingleTaskMultiFidelityGP, SingleTaskVariationalGP
from botorch_rs.models.transforms.input import Normalize
from botorch_rs.models.utils.assorted import validate_input_scaling

Y = [[-1.0], [0.0], [1.0]]


def _messages(fn):
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        fn()
    return [(r, str(r.message)) for r in records if issubclass(r.category, InputDataWarning)]


@pytest.mark.parametrize("backend", ["native", "torch"])
@pytest.mark.parametrize(
    ("fidelity", "kwargs", "expected"),
    [
        ([0.0, 0.5, 1.0], {"data_fidelities": [1]}, False),
        ([0.0, 0.5, 1.0 + 1e-9], {"data_fidelities": [1]}, False),
        ([0.0, 1.0, 3.0], {"data_fidelities": [1]}, True),
        ([0.0, 1.0, 3.0], {"data_fidelities": [-1]}, True),
        ([-0.5, 0.5, 1.0], {"data_fidelities": [1]}, True),
        ([0.0, 1.0, 3.0], {"iteration_fidelity": 1}, True),
        ([0.0, 1.0, 3.0], {"data_fidelities": [1], "linear_truncated": False}, True),
        # `ExponentialDecayKernel` supports fidelities greater than 1.
        ([0.0, 1.0, 3.0], {"iteration_fidelity": 1, "linear_truncated": False}, False),
        # The range is checked after the input transform.
        ([0.0, 1.0, 3.0], {"data_fidelities": [1], "input_transform": True}, False),
    ],
)
def test_fidelity_range(backend, fidelity, kwargs, expected):
    x, y = [[0.0, fidelity[0]], [0.5, fidelity[1]], [1.0, fidelity[2]]], Y
    if backend == "torch":
        torch = pytest.importorskip("torch")
        x, y = torch.tensor(x, dtype=torch.double), torch.tensor(y, dtype=torch.double)
    if "input_transform" in kwargs:
        kwargs = {**kwargs, "input_transform": Normalize(2)}
    found = [
        r
        for r, message in _messages(
            lambda: SingleTaskMultiFidelityGP(x, y, backend=backend, **kwargs)
        )
        if "fidelity parameters" in message
    ]
    assert len(found) == expected
    if expected:
        assert found[0].filename == __file__


def test_validate_input_scaling():
    x, y = [[0.0], [0.5], [1.0]], [[0.0], [1.0], [1.0]]
    assert len(_messages(lambda: validate_input_scaling(x, y))) == 1
    assert not _messages(lambda: validate_input_scaling(x, y, ignore_Y_standardization=True))
    # The inputs are still checked.
    outside = [[0.0], [0.5], [3.0]]
    assert (
        len(_messages(lambda: validate_input_scaling(outside, y, ignore_Y_standardization=True)))
        == 1
    )


def test_variational_model_scaling_warnings():
    torch = pytest.importorskip("torch")
    from botorch_rs.likelihoods import BernoulliLikelihood

    x = torch.linspace(0, 1, 8, dtype=torch.double).unsqueeze(-1)
    y = (x > 0.3).to(x)
    assert _messages(lambda: SingleTaskVariationalGP(x, y))
    # Binary targets cannot be standardized (meta-pytorch/botorch#1827).
    assert not _messages(lambda: SingleTaskVariationalGP(x, y, likelihood=BernoulliLikelihood()))
    with settings.validate_input_scaling(False):
        assert not _messages(lambda: SingleTaskVariationalGP(x, y))
