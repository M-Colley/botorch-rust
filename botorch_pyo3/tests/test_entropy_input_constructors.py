"""Input constructors of the entropy search acquisition functions without one
in the pinned BoTorch revision (meta-pytorch/botorch#1763)."""

# ruff: noqa: E402
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from botorch_rs.acquisition.input_constructors import get_acqf_input_constructor
from botorch_rs.acquisition.max_value_entropy_search import (
    qLowerBoundMaxValueEntropy,
    qMaxValueEntropy,
)
from botorch_rs.acquisition.multi_objective.joint_entropy_search import (
    qLowerBoundMultiObjectiveJointEntropySearch,
)
from botorch_rs.acquisition.multi_objective.max_value_entropy_search import (
    qLowerBoundMultiObjectiveMaxValueEntropySearch,
)
from botorch_rs.acquisition.multi_objective.objective import (
    GenericMCMultiOutputObjective,
    IdentityMCMultiOutputObjective,
    WeightedMCMultiOutputObjective,
)
from botorch_rs.acquisition.multi_objective.predictive_entropy_search import (
    qMultiObjectivePredictiveEntropySearch,
)
from botorch_rs.acquisition.objective import ScalarizedPosteriorTransform
from botorch_rs.acquisition.predictive_entropy_search import qPredictiveEntropySearch
from botorch_rs.exceptions.errors import UnsupportedError
from botorch_rs.models import ModelListGP, SingleTaskGP
from botorch_rs.utils.datasets import SupervisedDataset

pytestmark = pytest.mark.filterwarnings("ignore")

TKW = {"dtype": torch.double}
MULTI_OBJECTIVE = [
    qMultiObjectivePredictiveEntropySearch,
    qLowerBoundMultiObjectiveMaxValueEntropySearch,
    qLowerBoundMultiObjectiveJointEntropySearch,
]


def test_lower_bound_max_value_entropy():
    X = torch.rand(6, 2, **TKW)
    model = SingleTaskGP(X, X.sum(-1, keepdim=True))
    constructor = get_acqf_input_constructor(qLowerBoundMaxValueEntropy)
    assert constructor is get_acqf_input_constructor(qMaxValueEntropy)
    dataset = SupervisedDataset(
        X, X.sum(-1, keepdim=True), feature_names=["a", "b"], outcome_names=["y"]
    )
    kwargs = constructor(
        model=model, training_data=dataset, bounds=[(0.0, 1.0)] * 2, candidate_size=32
    )
    assert torch.isfinite(qLowerBoundMaxValueEntropy(**kwargs)(X[:1])).all()


@pytest.mark.parametrize(("weight", "optimum"), [(None, 1.0), (2.0, 1.0), (-2.0, 0.0)])
def test_predictive_entropy_search(weight, optimum):
    # The outcome is maximized at x=1 and minimized at x=0.
    X = torch.linspace(0, 1, 6, **TKW).unsqueeze(-1)
    model = SingleTaskGP(X, X, train_Yvar=torch.full_like(X, 1e-6))
    transform = (
        None if weight is None else ScalarizedPosteriorTransform(torch.tensor([weight], **TKW))
    )
    X_pending = torch.tensor([[0.35]], **TKW)
    kwargs = get_acqf_input_constructor(qPredictiveEntropySearch)(
        model=model,
        bounds=[(0.0, 1.0)],
        num_optima=3,
        posterior_transform=transform,
        X_pending=X_pending,
    )
    assert kwargs["maximize"] == (optimum == 1.0)
    assert kwargs["X_pending"] is X_pending
    assert kwargs["optimal_inputs"].shape == (3, 1)
    assert (kwargs["optimal_inputs"] - optimum).abs().max() < 0.2
    acqf = qPredictiveEntropySearch(**kwargs)
    assert torch.isfinite(acqf(X[:2].unsqueeze(-2))).all()


def test_predictive_entropy_search_errors():
    X = torch.rand(5, 1, **TKW)
    constructor = get_acqf_input_constructor(qPredictiveEntropySearch)
    common = {"model": SingleTaskGP(X, X), "bounds": [(0.0, 1.0)]}
    for weights in (torch.zeros(1), torch.ones(2)):
        with pytest.raises(UnsupportedError, match="single, nonzero weight"):
            constructor(posterior_transform=ScalarizedPosteriorTransform(weights), **common)
    with pytest.raises(UnsupportedError, match="Outcome constraints"):
        constructor(constraints=[lambda Y: Y[..., 0]], **common)


def _problem(model_kind="native"):
    # The Pareto set of the maximization problem is 0.25 <= x <= 0.75. If the
    # outcomes are negated, this is the set of the minimization problem.
    X = torch.linspace(0, 1, 9, **TKW).unsqueeze(-1)
    Y = torch.cat([-((X - 0.25) ** 2), -((X - 0.75) ** 2)], dim=-1)
    dataset = SupervisedDataset(X, Y, feature_names=["x"], outcome_names=["y1", "y2"])

    def model(Y):
        if model_kind == "list":
            models = [SingleTaskGP(X, Y[:, [i]]) for i in range(2)]
            for m in models:
                m.likelihood.noise = 1e-4
            return ModelListGP(*models)
        result = SingleTaskGP(X, Y)
        result.likelihood.noise = 1e-4
        return result

    common = {
        "training_data": dataset,
        "bounds": [(0.0, 1.0)],
        "num_pareto_samples": 2,
        "num_pareto_points": 3,
        "optimizer_kwargs": {"pop_size": 128},
    }
    return X, Y, model, common


@pytest.mark.parametrize("model_kind", ["native", "list"])
@pytest.mark.parametrize("acqf_cls", MULTI_OBJECTIVE)
@pytest.mark.parametrize("case", ["none", "identity", "negative"])
def test_multi_objective(acqf_cls, case, model_kind):
    X, Y, build, common = _problem(model_kind)
    maximize = case != "negative"
    objective = {
        "none": None,
        "identity": IdentityMCMultiOutputObjective(),
        "negative": WeightedMCMultiOutputObjective(torch.tensor([-2.0, -2.0], **TKW)),
    }[case]
    X_pending = torch.tensor([[0.35]], **TKW)
    kwargs = get_acqf_input_constructor(acqf_cls)(
        model=build(Y if maximize else -Y), objective=objective, X_pending=X_pending, **common
    )
    assert kwargs["X_pending"] is X_pending
    assert kwargs.get("maximize", maximize) == maximize
    if acqf_cls is not qLowerBoundMultiObjectiveMaxValueEntropySearch:
        assert kwargs["pareto_sets"].shape == (2, 3, 1)
        assert kwargs["pareto_sets"].min() > 0.1
        assert kwargs["pareto_sets"].max() < 0.9
    if "hypercell_bounds" in kwargs:
        # The dominated space is unbounded in the direction that is worse.
        lower, upper = kwargs["hypercell_bounds"].unbind(dim=1)
        assert (lower.min().item() < -1e9) == maximize
        assert (upper.max().item() > 1e9) == (not maximize)
    acqf = acqf_cls(**kwargs)
    assert torch.isfinite(acqf(X[:2].unsqueeze(-2))).all()


@pytest.mark.parametrize("acqf_cls", MULTI_OBJECTIVE)
def test_multi_objective_errors(acqf_cls):
    _, Y, build, common = _problem()
    model = build(Y)
    constructor = get_acqf_input_constructor(acqf_cls)
    for objective in (
        WeightedMCMultiOutputObjective(torch.tensor([1.0, -1.0])),
        WeightedMCMultiOutputObjective(torch.tensor([1.0, 0.0])),
        IdentityMCMultiOutputObjective(outcomes=[0, 1]),
        GenericMCMultiOutputObjective(lambda Y, X: Y),
    ):
        with pytest.raises(UnsupportedError, match="same sign"):
            constructor(model=model, objective=objective, **common)
    with pytest.raises(UnsupportedError, match="Outcome constraints"):
        constructor(model=model, constraints_tuple=(torch.ones(1, 2), torch.ones(1, 1)), **common)


def test_torch_backend_is_not_supported():
    # The sample paths of the optima are only implemented for the native backend.
    X, Y, _, common = _problem()
    for acqf_cls in MULTI_OBJECTIVE:
        with pytest.raises(UnsupportedError, match="Torch backend"):
            get_acqf_input_constructor(acqf_cls)(
                model=SingleTaskGP(X, Y, backend="torch"), **common
            )
    with pytest.raises(UnsupportedError, match="Torch backend"):
        get_acqf_input_constructor(qPredictiveEntropySearch)(
            model=SingleTaskGP(X, Y[:, :1], backend="torch"), bounds=[(0.0, 1.0)]
        )
