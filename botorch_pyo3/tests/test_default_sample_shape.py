"""``settings.default_sample_shape`` (meta-pytorch/botorch#2482)."""

from __future__ import annotations

import pytest

from botorch_rs import settings
from botorch_rs.acquisition.logei import qLogExpectedImprovement, qLogNoisyExpectedImprovement
from botorch_rs.acquisition.monte_carlo import qSimpleRegret
from botorch_rs.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement
from botorch_rs.models import SingleTaskGP
from botorch_rs.sampling.normal import SobolQMCNormalSampler

X = [[0.1, 0.9], [0.4, 0.2], [0.6, 0.7], [0.95, 0.35]]
Y = [[0.3, -0.2], [1.1, 0.4], [-0.7, 0.9], [0.2, -1.3]]


def test_nesting_restores_the_previous_value():
    assert settings.default_sample_shape.value() is None
    with settings.default_sample_shape([32]):
        assert settings.default_sample_shape.value() == (32,)
        with settings.default_sample_shape(None):
            assert settings.default_sample_shape.value() is None
        assert settings.default_sample_shape.value() == (32,)
    with pytest.raises(RuntimeError), settings.default_sample_shape((8, 2)):
        assert settings.default_sample_shape.value() == (8, 2)
        raise RuntimeError
    assert settings.default_sample_shape.value() is None


@pytest.mark.parametrize("backend", ["native", "torch"])
@pytest.mark.filterwarnings("ignore")
def test_acquisition_functions(backend):
    x, y, ref_point = X, Y, [-2.0, -2.0]
    if backend == "torch":
        torch = pytest.importorskip("torch")
        x, y = torch.tensor(X, dtype=torch.double), torch.tensor(Y, dtype=torch.double)
        ref_point = torch.tensor(ref_point, dtype=torch.double)
    y0 = y[:, :1] if backend == "torch" else [row[:1] for row in y]
    single = SingleTaskGP(x, y0, backend=backend)
    multi = SingleTaskGP(x, y, backend=backend)
    cases = [
        (512, lambda **kw: qSimpleRegret(single, **kw)),
        (512, lambda **kw: qLogExpectedImprovement(single, best_f=0.5, **kw)),
        (512, lambda **kw: qLogNoisyExpectedImprovement(single, X_baseline=x, **kw)),
        (
            128,
            lambda **kw: qLogNoisyExpectedHypervolumeImprovement(
                multi, ref_point=ref_point, X_baseline=x, **kw
            ),
        ),
    ]
    for default, build in cases:
        assert tuple(build().sample_shape) == (default,)
        with settings.default_sample_shape([16]):
            acqf = build()
            explicit = build(sampler=SobolQMCNormalSampler((8,), seed=0))
        # The value is read at construction, and `sampler` takes precedence.
        assert tuple(acqf.sample_shape) == (16,)
        assert tuple(explicit.sample_shape) == (8,)
        acqf(x[:1])
        assert tuple(acqf.sample_shape) == (16,)
        # The samples are those of an explicit sampler of this shape.
        same = build(sampler=SobolQMCNormalSampler((16,), seed=acqf.sampler.seed))
        assert float(acqf(x[:1])[0]) == pytest.approx(float(same(x[:1])[0]), rel=1e-6)


@pytest.mark.parametrize("backend", ["native", "torch"])
def test_ensemble_model(backend):
    torch = pytest.importorskip("torch")
    from botorch_rs.models.map_saas import EnsembleMapSaasSingleTaskGP

    x, y = torch.tensor(X, dtype=torch.double), torch.tensor(Y, dtype=torch.double)[:, :1]
    model = EnsembleMapSaasSingleTaskGP(x, y, num_taus=2, backend=backend)
    with settings.default_sample_shape([16]):
        acqf = qSimpleRegret(model)
    assert tuple(acqf.sample_shape) == (16,)
    assert torch.isfinite(acqf(x[:1])).all()
