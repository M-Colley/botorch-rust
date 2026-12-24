"""Posterior transforms and MC objectives (``botorch.acquisition.objective``).

``ScalarizedPosteriorTransform`` scalarizes multi-output posteriors. The MC
objectives map posterior samples (``sample_shape x batch_shape x q x m``) to
objective values (``sample_shape x batch_shape x q``): ``IdentityMCObjective``,
``LinearMCObjective`` (evaluated in Rust), and ``GenericMCObjective``,
``ConstrainedMCObjective`` and other ``MCAcquisitionObjective`` subclasses,
whose callables operate on torch tensors as in BoTorch. Monte-Carlo
acquisition functions evaluate these callables, and their vector-Jacobian
products (via ``torch.autograd``), from within the Rust computation, so that
acquisition values and gradients stay exact. BoTorch's own objective objects
are accepted as well.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from numbers import Integral
from typing import Any

from botorch_rs._arrays import as_float, from_flat, is_torch_tensor, kind_of, to_flat
from botorch_rs.exceptions.errors import BotorchTensorDimensionError, UnsupportedError

_tensor_outcome_ensemble: ContextVar[bool] = ContextVar(
    "botorch_rs_tensor_outcome_ensemble", default=False
)


@contextmanager
def _tensor_objective_context(outcome_ensemble: bool) -> Iterator[None]:
    token = _tensor_outcome_ensemble.set(outcome_ensemble)
    try:
        yield
    finally:
        _tensor_outcome_ensemble.reset(token)


def _clamp_min_zero(x: Any) -> Any:
    """``x.clamp_min(0)`` of a torch tensor with PyTorch ≥ 2.14's subgradient
    at the bound under any torch version: the gradient passes where ``x > 0``
    only (torch ≤ 2.13 also passed it at ``x == 0``), as in the Rust
    computations. The value is the native one."""
    import torch

    clamped = x.clamp_min(0)
    if not (torch.is_grad_enabled() and x.requires_grad):
        return clamped
    return torch.where(x > 0, x, clamped.detach())


class PosteriorTransform:
    """Base class of the posterior transforms."""

    #: Whether the transform maps a multi-output posterior to a single output.
    scalarize: bool = False

    def evaluate(self, Y: Any, X: Any = None) -> Any:  # pragma: no cover - abstract
        raise NotImplementedError

    def forward(self, posterior: Any, X: Any = None) -> Any:  # pragma: no cover - abstract
        raise NotImplementedError

    def __call__(self, posterior: Any, X: Any = None) -> Any:
        return self.forward(posterior, X)


class ScalarizedPosteriorTransform(PosteriorTransform):
    r"""An affine posterior transform for scalarizing multi-output posteriors.

    For a Gaussian posterior with mean ``mu`` and covariance ``Sigma`` over
    ``m`` outputs, this yields the single-output posterior of
    ``offset + weights^T f`` (mean ``offset + weights^T mu``, covariance
    ``weights^T Sigma weights`` for every pair of points).

    Example:
        >>> weights = torch.tensor([0.5, 0.25], dtype=torch.float64)
        >>> posterior_transform = ScalarizedPosteriorTransform(weights)
        >>> EI = ExpectedImprovement(model, best_f=0.1, posterior_transform=posterior_transform)
    """

    scalarize = True

    def __init__(self, weights: Any, offset: Any = 0.0) -> None:
        data, shape = to_flat(weights, "weights")
        if len(shape) != 1:
            raise ValueError("weights must be a one-dimensional tensor.")
        self.weights = weights
        self.offset = offset
        self._weights = [float(w) for w in data]
        self._offset = as_float(offset, "offset")

    def evaluate(self, Y: Any, X: Any = None) -> Any:
        """The transform applied to outcomes ``Y`` (``batch_shape x q x m``):
        ``offset + Y @ weights`` (shape ``batch_shape x q``)."""
        m = len(self._weights)
        if is_torch_tensor(Y) and Y.ndim > 0 and Y.shape[-1] == m:
            import torch

            # BoTorch's ``offset + Y @ weights`` (the same rounding).
            w = torch.as_tensor(self.weights, dtype=Y.dtype, device=Y.device)
            return self.offset + Y @ w
        data, shape = to_flat(Y, "Y")
        if not shape or shape[-1] != m:
            raise BotorchTensorDimensionError(
                f"Expected outcomes with {m} outputs (the number of weights), got shape {shape}."
            )
        out = [
            self._offset + sum(data[i * m + t] * self._weights[t] for t in range(m))
            for i in range(len(data) // m)
        ]
        return from_flat(out, tuple(shape[:-1]), kind_of(Y))

    def forward(self, posterior: Any, X: Any = None) -> Any:
        """The scalarized (single-output) posterior of a botorch_rs posterior."""
        from botorch_rs.posteriors.gpytorch import scalarize_posterior

        offset = (
            self.offset if getattr(posterior, "_tensor_backend", None) == "torch" else self._offset
        )
        return scalarize_posterior(posterior, self.weights, offset)

    def __repr__(self) -> str:
        return f"ScalarizedPosteriorTransform(weights={self._weights}, offset={self._offset})"


def _reshape_array(value: Any, shape: tuple[int, ...]) -> Any:
    """Reshape without numerical work or detaching tensor gradients."""
    if hasattr(value, "reshape"):
        return value.reshape(shape)
    return from_flat(to_flat(value)[0], shape, kind_of(value))


class ExpectationPosteriorTransform(PosteriorTransform):
    r"""Weighted expectations over consecutive blocks of ``n_w`` points.

    Maps ``batch x (q * n_w) x m`` Gaussian posteriors to
    ``batch x q x m`` posteriors, retaining all cross-output covariances.
    Normalization and moment contractions run in Rust. As in BoTorch,
    interleaved multitask posteriors are unsupported. Every weight column
    must have a positive finite sum (invalid zero-sum columns raise instead
    of producing the NaNs returned by official BoTorch b0dd01be6).

    ``evaluate`` propagates tensor gradients through outcomes and weights.
    Gaussian posterior moments follow the native model API's value semantics.
    Compiled acquisition functions currently accept scalarization transforms
    only; this transform can be applied directly or in ``model.posterior``.
    """

    def __init__(self, n_w: int, weights: Any = None) -> None:
        import math

        from botorch_rs import _ops

        count: Any = n_w  # typeshed does not register int as Integral
        if not isinstance(count, Integral) or isinstance(count, bool) or n_w <= 0:
            raise ValueError("`n_w` must be a positive integer.")
        n_w = int(n_w)
        if weights is None:
            weights = [[1.0] for _ in range(n_w)]
        values, shape = to_flat(weights, "weights")
        if len(shape) != 2 or shape[0] != n_w or shape[1] == 0:
            raise ValueError("`weights` must be a tensor of size `n_w x m`.")
        if any(v < 0 or not math.isfinite(v) for v in values):
            raise ValueError("`weights` must be non-negative and finite.")
        totals = _ops.reduce("sum", weights, dim=0, keepdim=True)
        if any(v <= 0 or not math.isfinite(v) for v in to_flat(totals)[0]):
            raise ValueError("Every weight column must have a positive finite sum.")
        self.weights = _ops.apply("div_raw", weights, totals)
        self.n_w = n_w

    def evaluate(self, Y: Any, X: Any = None) -> Any:
        from botorch_rs import _ops

        _, shape = to_flat(Y, "Y")
        if len(shape) < 2 or shape[-2] % self.n_w:
            raise BotorchTensorDimensionError("The number of outcomes must be divisible by n_w.")
        m = shape[-1]
        if to_flat(self.weights)[1][-1] not in (1, m):
            raise BotorchTensorDimensionError("The weights must have one column or m columns.")
        blocks = _reshape_array(Y, (*shape[:-2], shape[-2] // self.n_w, self.n_w, m))
        weighted = _ops.apply("mul_raw", blocks, self.weights, kind=kind_of(Y))
        return _ops.reduce("sum", weighted, dim=-2)

    def forward(self, posterior: Any, X: Any = None) -> Any:
        from botorch_rs import _ops
        from botorch_rs.posteriors.gpytorch import GPyTorchPosterior, _MomentPosterior

        if not isinstance(posterior, GPyTorchPosterior):
            raise UnsupportedError(
                "ExpectationPosteriorTransform requires a native Gaussian posterior."
            )
        if posterior._is_mt and posterior._interleaved_mt:
            raise UnsupportedError(
                "`ExpectationPosteriorTransform` does not support interleaved posteriors."
            )
        nw, m, nq = self.n_w, posterior._m, posterior._q
        if nq % nw:
            raise BotorchTensorDimensionError(
                "The number of posterior points must be divisible by n_w."
            )
        q, batch, kind = nq // nw, posterior._batch, posterior._kind
        mean = self.evaluate(posterior.mean)
        _, cov = posterior._get_joint()
        covariance = from_flat(cov[0], tuple(cov[1]), kind)
        covariance = _reshape_array(covariance, (*batch, m, q, nw, m, q, nw))
        data, wshape = to_flat(self.weights)
        wm = wshape[-1]
        # Structural transpose only; weighted arithmetic stays in Rust.
        transposed = from_flat(
            [data[i * wm + t] for t in range(wm) for i in range(nw)], (wm, nw), kind
        )
        left = _reshape_array(transposed, (*(1 for _ in batch), wm, 1, nw, 1, 1, 1))
        right = _reshape_array(transposed, (*(1 for _ in batch), 1, 1, 1, wm, 1, nw))
        weighted = _ops.apply("mul_raw", _ops.apply("mul_raw", covariance, left), right)
        reduced = _ops.reduce("sum", weighted, dim=(-4, -1))
        covariance = _reshape_array(reduced, (*batch, q * m, q * m))
        mu = to_flat(mean)
        if m == 1:
            mu = (mu[0], (*batch, q))
        return _MomentPosterior(mu, to_flat(covariance), kind, num_outputs=m)


def transform_arg(
    posterior_transform: Any, num_outputs: int | None = None
) -> tuple[list[float], float] | None:
    """The ``(weights, offset)`` of a posterior transform for the extension
    (``None`` without a transform), checked against ``num_outputs``."""
    if posterior_transform is None:
        return None
    if not isinstance(posterior_transform, ScalarizedPosteriorTransform):
        raise UnsupportedError(
            "botorch_rs supports posterior transforms of type "
            "botorch_rs.acquisition.objective.ScalarizedPosteriorTransform, got "
            f"{type(posterior_transform).__name__}."
        )
    weights = posterior_transform._weights
    if num_outputs is not None and len(weights) != num_outputs:
        raise RuntimeError(
            "Output shape not equal to that of weights. Output shape is "
            f"{num_outputs} and weights are {len(weights)}"
        )
    return weights, posterior_transform._offset


# -- MC objectives -------------------------------------------------------------


def _q_batch_check(output: Any, X: Any, is_mo: bool) -> None:
    q_batch_idx = -2 if is_mo else -1
    if X is None:
        return
    output_shape = tuple(output.shape) if hasattr(output, "shape") else to_flat(output, "output")[1]
    x_shape = tuple(X.shape) if hasattr(X, "shape") else to_flat(X, "X")[1]
    if output_shape[q_batch_idx] != x_shape[-2]:
        raise RuntimeError(
            "The q-batch shape of the objective values does not agree with "
            f"the q-batch shape of X. Got {output_shape[q_batch_idx]} and "
            f"{x_shape[-2]}. This may happen if you used a one-to-many input "
            "transform but forgot to use a corresponding objective."
        )


class MCAcquisitionObjective:
    r"""Base class of the MC-based objectives.

    Subclasses implement ``forward(samples, X=None)``, mapping posterior
    samples (``sample_shape x batch_shape x q x m``) and optionally the inputs
    ``X`` (``batch_shape x q x d``) to objective values (``sample_shape x
    batch_shape x q``), on torch tensors. Acquisition functions call the
    objective from Rust through torch (so ``forward`` must be differentiable
    with torch.autograd for gradient-based optimization).

    Attributes:
        _verify_output_shape: If True and ``X`` is given, check that the q-batch
            shape of the objectives agrees with that of X.
        _is_mo: Whether the objectives are multi-output (not supported by the
            botorch_rs acquisition functions).
    """

    _verify_output_shape: bool = True
    _is_mo: bool = False

    def forward(self, samples: Any, X: Any = None) -> Any:  # pragma: no cover - abstract
        raise NotImplementedError

    def __call__(self, samples: Any, X: Any = None) -> Any:
        output = self.forward(samples, X=X)
        if self._verify_output_shape:
            _q_batch_check(output, X, self._is_mo)
        return output

    def _spec(self) -> tuple[Any, ...]:
        """The objective as passed to the extension: evaluated by calling it."""
        return ("callable", self)


class IdentityMCObjective(MCAcquisitionObjective):
    r"""Trivial objective extracting the last dimension (single-output samples).

    Example:
        >>> identity_objective = IdentityMCObjective()
        >>> samples = sampler(posterior)
        >>> objective = identity_objective(samples)
    """

    def forward(self, samples: Any, X: Any = None) -> Any:
        if is_torch_tensor(samples):
            return samples.squeeze(-1)
        data, shape = to_flat(samples, "samples")
        target = shape[:-1] if shape and shape[-1] == 1 else shape
        return from_flat(data, target, kind_of(samples))

    def _spec(self) -> tuple[Any, ...]:
        return ("identity",)

    def __repr__(self) -> str:
        return "IdentityMCObjective()"


class LinearMCObjective(MCAcquisitionObjective):
    r"""Linear objective ``sum_i weights[i] * samples[..., i]`` (evaluated in
    Rust by the acquisition functions).

    Example:
        >>> weights = torch.tensor([0.75, 0.25], dtype=torch.float64)
        >>> linear_objective = LinearMCObjective(weights)
        >>> samples = sampler(posterior)
        >>> objective = linear_objective(samples)
    """

    def __init__(self, weights: Any) -> None:
        data, shape = to_flat(weights, "weights")
        if len(shape) != 1:
            raise ValueError("weights must be a one-dimensional tensor.")
        self.weights = weights
        self._weights = [float(w) for w in data]

    def forward(self, samples: Any, X: Any = None) -> Any:
        if tuple(samples.shape)[-1] != len(self._weights):
            raise RuntimeError("Output shape of samples not equal to that of weights")
        if is_torch_tensor(samples):
            import torch

            w = torch.as_tensor(self.weights, dtype=samples.dtype, device=samples.device)
            return torch.einsum("...m, m", [samples, w])
        import numpy as np

        return np.asarray(samples) @ np.asarray(self._weights)

    def _spec(self) -> tuple[Any, ...]:
        return ("linear", list(self._weights))

    def __repr__(self) -> str:
        return f"LinearMCObjective(weights={self._weights})"


class GenericMCObjective(MCAcquisitionObjective):
    r"""Objective given by a callable ``f(samples, X)`` on torch tensors.

    Gradients of acquisition functions are propagated through the callable
    with torch.autograd.

    Example:
        >>> generic_objective = GenericMCObjective(
        ...     lambda Y, X: torch.sqrt(Y).sum(dim=-1),
        ... )
        >>> samples = sampler(posterior)
        >>> objective = generic_objective(samples)
    """

    def __init__(self, objective: Callable[..., Any]) -> None:
        self.objective = objective

    @property
    def _tensor_preference_ensemble(self) -> bool:
        return bool(getattr(self.objective, "_tensor_preference_ensemble", False))

    def forward(self, samples: Any, X: Any = None) -> Any:
        return self.objective(samples, X=X)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(objective={self.objective!r})"


def _eta_list(eta: Any, k: int) -> list[float]:
    """One temperature per constraint (a float is used for every constraint)."""
    if isinstance(eta, (int, float)):
        return [float(eta)] * k
    data, shape = to_flat(eta, "eta")
    if not shape:
        return [float(data[0])] * k
    return [float(e) for e in data]


class ConstrainedMCObjective(GenericMCObjective):
    r"""Feasibility-weighted objective (the legacy way of handling outcome
    constraints in MC acquisition functions):

    ``max(objective(samples) + infeasible_cost, 0) * prod_i sigmoid(-constraint_i(samples) / eta_i)
    - infeasible_cost``.

    Example:
        >>> bound = 0.0
        >>> objective = lambda Y, X=None: Y[..., 0]
        >>> # apply non-negativity constraint on f(x)[1]
        >>> constraint = lambda Y: bound - Y[..., 1]
        >>> constrained_objective = ConstrainedMCObjective(objective, [constraint])
    """

    def __init__(
        self,
        objective: Callable[..., Any],
        constraints: list[Callable[[Any], Any]],
        infeasible_cost: Any = 0.0,
        eta: Any = 1e-3,
    ) -> None:
        super().__init__(objective=objective)
        self.constraints = constraints
        self.eta = eta
        self.infeasible_cost = infeasible_cost
        self._eta = _eta_list(eta, len(constraints))
        self._infeasible_cost = as_float(infeasible_cost, "infeasible_cost")

    def forward(self, samples: Any, X: Any = None) -> Any:
        import torch

        from botorch_rs.acquisition.utils import repeat_to_match_aug_dim

        obj = self.objective(samples, X=X)
        if is_torch_tensor(samples):
            from botorch_rs.acquisition._torch_backend_acquisition import _objective_samples

            samples = _objective_samples(samples, obj, 1, self._tensor_preference_ensemble)
        else:
            samples = repeat_to_match_aug_dim(samples, obj)
        if len(self._eta) != len(self.constraints):
            raise ValueError(
                "Number of provided constraints and number of provided etas do not match."
            )
        if not all(e > 0 for e in self._eta):
            raise ValueError("eta must be positive.")
        log_ind = torch.zeros_like(samples[..., 0])
        for constraint, eta in zip(self.constraints, self._eta, strict=True):
            log_ind = log_ind + torch.nn.functional.logsigmoid(-constraint(samples) / eta)
        cost = self._infeasible_cost
        return _clamp_min_zero(obj.add(cost)).mul(log_ind.exp()).add(-cost)

    def _spec(self) -> tuple[Any, ...]:
        return (
            "constrained",
            self.objective,
            list(self.constraints),
            self._infeasible_cost,
            list(self._eta),
        )


def _botorch_class_names(obj: Any) -> list[str]:
    """Names of the BoTorch classes in the MRO of ``obj``."""
    return [
        c.__name__ for c in type(obj).__mro__ if getattr(c, "__module__", "").startswith("botorch.")
    ]


def _floats(x: Any, name: str) -> list[float]:
    data, _ = to_flat(x, name)
    return [float(v) for v in data]


def objective_arg(objective: Any) -> tuple[Any, ...] | None:
    """The specification of an MC objective for the extension: ``None``,
    ``("identity",)``, ``("linear", weights)``, ``("callable", f)`` with
    ``f(samples, X=X)``, or ``("constrained", f, constraints,
    infeasible_cost, etas)``. BoTorch's own objectives are converted."""
    if objective is None:
        return None
    spec: tuple[Any, ...]
    if isinstance(objective, MCAcquisitionObjective):
        if objective._is_mo:
            raise UnsupportedError("Multi-output MC objectives are not supported by botorch_rs.")
        spec = objective._spec()
    else:
        names = _botorch_class_names(objective)
        if "MCAcquisitionObjective" not in names:
            raise UnsupportedError(
                "`objective` must be an MCAcquisitionObjective (of botorch_rs or BoTorch), "
                f"got {type(objective).__name__}."
            )
        if getattr(objective, "_is_mo", False):
            raise UnsupportedError("Multi-output MC objectives are not supported by botorch_rs.")
        name = type(objective).__name__ if type(objective).__name__ in names else None
        if name == "ConstrainedMCObjective":
            spec = (
                "constrained",
                objective.objective,
                list(objective.constraints),
                float(objective.infeasible_cost),
                _floats(objective.eta, "eta"),
            )
        elif name == "LinearMCObjective":
            spec = ("linear", _floats(objective.weights, "weights"))
        elif name == "IdentityMCObjective":
            spec = ("identity",)
        elif name == "PenalizedMCObjective" and getattr(objective, "expand_dim", None) is None:
            from botorch_rs.acquisition.penalized import penalized_objective_spec

            spec = penalized_objective_spec(
                objective.objective,
                objective.penalty_objective,
                objective.regularization_parameter,
            )
        else:
            from botorch_rs.acquisition.risk_measures import risk_measure_from_botorch

            # BoTorch's risk measures are computed in Rust.
            native = risk_measure_from_botorch(objective)
            spec = ("callable", objective) if native is None else native._spec()
    if spec[0] in ("callable", "constrained", "penalized"):
        from botorch_rs._torch_bridge import require_torch

        require_torch()
    return spec


def is_constrained_objective(objective: Any) -> bool:
    """Whether ``objective`` is a ``ConstrainedMCObjective`` (of botorch_rs or
    BoTorch)."""
    return isinstance(objective, ConstrainedMCObjective) or (
        objective is not None
        and not isinstance(objective, MCAcquisitionObjective)
        and "ConstrainedMCObjective" in _botorch_class_names(objective)
    )


def _requires_joint_sampling(objective: Any) -> bool:
    """Whether baseline and candidate utilities share a stochastic GP draw."""
    names = [c.__name__ for c in type(objective).__mro__] if objective is not None else []
    if "LearnedObjective" in names:
        return getattr(objective, "sampler", None) is not None or bool(
            _objective_batch_shape(objective)
        )
    if any(name in names for name in ("ConstrainedMCObjective", "PenalizedMCObjective")):
        return _requires_joint_sampling(objective.objective)
    return False


def _objective_batch_shape(objective: Any) -> tuple[int, ...]:
    names = [c.__name__ for c in type(objective).__mro__] if objective is not None else []
    if "LearnedObjective" in names:
        return tuple(objective.pref_model.batch_shape or ())
    if any(name in names for name in ("ConstrainedMCObjective", "PenalizedMCObjective")):
        return _objective_batch_shape(objective.objective)
    return ()


def constraints_arg(
    constraints: Sequence[Callable[[Any], Any]] | None, eta: Any
) -> tuple[list[Any] | None, list[float] | None]:
    """Outcome constraints (callables on torch tensors) and one temperature
    per constraint for the extension."""
    if constraints is None:
        return None, None
    if callable(constraints) or not isinstance(constraints, Sequence):
        raise TypeError("`constraints` must be a list of callables.")
    cons = list(constraints)
    for c in cons:
        if not callable(c):
            raise TypeError(f"Constraints must be callables, got {type(c).__name__}.")
    if cons:
        from botorch_rs._torch_bridge import require_torch

        require_torch()
    return cons, _eta_list(eta, len(cons))


def fat_arg(fat: Any) -> tuple[bool, list[bool | None] | None]:
    """BoTorch's ``fat`` (a bool, or one entry per constraint: ``True``
    (fatmoid), ``False`` (sigmoid) or ``None`` (the constraint returns
    probabilities)) as ``(bool(fat), per-constraint list or None)``."""
    if isinstance(fat, (list, tuple)):
        return bool(fat), [None if f is None else bool(f) for f in fat]
    return bool(fat), None


DEFAULT_NUM_PREF_SAMPLES = 16

LEARNED_OBJECTIVE_PREF_MODEL_MIXED_DTYPE_WARN = (
    "pref_model has double-precision data, but single-precision data "
    "was passed to the LearnedObjective. Upcasting to double."
)


def _is_deterministic_model(model: Any) -> bool:
    from botorch_rs.models.deterministic import DeterministicModel

    return isinstance(model, DeterministicModel)


def _learned_samples_autograd(
    handle: Any, Y: Any, z: Any, out_shape: tuple[int, ...], model_index: int | None = None
) -> Any:
    """``LearnedObjective``'s samples connected to torch's autograd (the
    exact vector-Jacobian product of the preference posterior's samples
    with respect to the outcome samples, from Rust)."""
    import torch

    from botorch_rs import _botorch_rs as _rs

    class _LearnedSamples(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, Yt: Any) -> Any:  # type: ignore[override]
            ctx.save_for_backward(Yt)
            (vals, _), _ = _rs.learned_objective_samples(
                handle, to_flat(Yt), z, model_index=model_index
            )
            return torch.tensor(vals, dtype=Yt.dtype, device=Yt.device).reshape(out_shape)

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> Any:  # type: ignore[override]
            (Yt,) = ctx.saved_tensors
            adj = to_flat(grad_out.reshape(out_shape))
            _, grads = _rs.learned_objective_samples(handle, to_flat(Yt), z, adj, model_index)
            assert grads is not None
            return torch.tensor(list(grads[0]), dtype=Yt.dtype, device=Yt.device).reshape(Yt.shape)

    return _LearnedSamples.apply(Y)


class LearnedObjective(MCAcquisitionObjective):
    r"""Learned preference objective constructed from a preference model.

    For input ``samples``, it samples each individual sample again from the
    latent preference posterior distribution using ``pref_model`` and return the
    posterior mean.

    The preference posterior is sampled in Rust with the base samples of an
    ``IIDNormalSampler`` (torch's draws for ``seed``, as in BoTorch), and its
    exact vector-Jacobian product connects the result to torch's autograd.
    Monte-Carlo acquisition functions retain its additional preference-sample
    axis in their native utility reductions and contract its exact native
    preference-posterior adjoint through the outcome-model samples.

    Example:
        >>> train_X = torch.rand(2, 2)
        >>> train_comps = torch.LongTensor([[0, 1]])
        >>> pref_model = PairwiseGP(train_X, train_comps)
        >>> learned_pref_obj = LearnedObjective(pref_model)
        >>> samples = sampler(posterior)
        >>> objective = learned_pref_obj(samples)
    """

    def __init__(
        self,
        pref_model: Any,
        sample_shape: Any = None,
        seed: int | None = None,
    ) -> None:
        r"""
        Args:
            pref_model: A BoTorch model, which models the latent preference/utility
                function. Given an input tensor of size
                ``sample_size x batch_shape x q x d``, its ``posterior`` method should
                return a ``Posterior`` object with single outcome representing the
                utility values of the input.
            sample_shape: Determines the number of preference-model samples drawn
                *per outcome-model sample* when the ``LearnedObjective`` is called.
                Note that this is an additional layer of sampling relative to what
                is needed when evaluating most MC acquisition functions in order to
                account for uncertainty in the preference model. If ``None``, it will
                default to ``torch.Size([16])``, so that 16 samples will be drawn
                from the preference model at each outcome sample. This number is
                relatively high because sampling from the preference model is general
                cheap relative to generating the outcome model posterior.
            seed: The seed of the sampler.
        """
        from botorch_rs.sampling.normal import IIDNormalSampler

        self.pref_model = pref_model
        self.sampler: Any
        if _is_deterministic_model(pref_model):
            if sample_shape is not None:
                raise ValueError("sample_shape must be None for DeterministicModel.")
            self.sampler = None
        else:
            if sample_shape is None:
                sample_shape = (DEFAULT_NUM_PREF_SAMPLES,)
            # using an IIDNormalSampler instead of a SobolQMCNormalSampler by default
            # because SobolQMCNormalSampler can support up to 21201 total samples and
            # becomes noticeably slower than uniform sampling when the sample size is
            # large.
            self.sampler = IIDNormalSampler(sample_shape=sample_shape, seed=seed)
            self.sampler.batch_range_override = (1, -1)

    def forward(self, samples: Any, X: Any = None) -> Any:
        r"""Sample each element of samples.

        Args:
            samples: A ``sample_size x batch_shape x q x d``-dim Tensors of
                samples from a model posterior.

        Returns:
            A ``(sample_size * num_samples) x batch_shape x q``-dim Tensor of
            objective values sampled from utility posterior using ``pref_model``.
        """
        import warnings

        from botorch_rs.exceptions.warnings import InputDataWarning

        if is_torch_tensor(samples):
            import torch

            if (
                samples.dtype != torch.float64
                and torch.float64 in self.pref_model.dtypes_of_buffers
            ):
                warnings.warn(
                    LEARNED_OBJECTIVE_PREF_MODEL_MIXED_DTYPE_WARN,
                    InputDataWarning,
                    stacklevel=2,
                )
                samples = samples.to(torch.float64)
        from botorch_rs._torch_bridge import objective_context

        context = objective_context()
        pref_batch = tuple(self.pref_model.batch_shape or ())
        if pref_batch and context is not None:
            if context[0] is None:
                raise UnsupportedError(
                    "Batched learned objectives require explicit per-candidate member dispatch; "
                    "native optimization without a selected preference member is unsupported."
                )
            import math

            from botorch_rs._arrays import broadcast_to

            candidate_batch, index = context[0]
            shape = tuple(samples.shape)
            axes = len(pref_batch) if index is None else len(candidate_batch)
            inputs = samples.reshape(shape[0], *((1,) * axes), *shape[-2:])
            selected = None
            if index is not None:
                indices = broadcast_to(
                    list(range(math.prod(pref_batch))), pref_batch, candidate_batch
                )
                selected = int(indices[index])
            values = self._native_samples(inputs, selected)
            if index is not None:
                return values.reshape(-1, 1, shape[-2])
            p = 1 if self.sampler is None else math.prod(self.sampler.sample_shape)
            values = values.reshape(p, shape[0], *pref_batch, shape[-2])
            order = (0, *range(2, 2 + len(pref_batch)), 1, 2 + len(pref_batch))
            return values.permute(order).reshape(-1, 1, shape[-2])
        return self._native_samples(samples)

    @property
    def _tensor_preference_ensemble(self) -> bool:
        from botorch_rs.utils.transforms import is_ensemble

        return getattr(self.pref_model, "_tensor_backend", None) == "torch" and is_ensemble(
            self.pref_model
        )

    def _native_samples(self, samples: Any, model_index: int | None = None) -> Any:
        import math

        if getattr(self.pref_model, "_tensor_backend", None) == "torch":
            if not is_torch_tensor(samples):
                raise TypeError("A Torch preference model requires Tensor outcome samples.")
            if samples.ndim < 3:
                raise ValueError("samples should have at least 3 dimensions.")
            if model_index is not None:
                raise UnsupportedError(
                    "Selected native preference-member callbacks require a native preference "
                    "model; use a Torch outcome model for device-resident learned utilities."
                )
            from botorch_rs.utils.transforms import is_ensemble

            # Isolate the outcome MCMC axis from ordinary preference batches.
            # Preserve leading outcome MC so common normals retain their public
            # sharing pattern. Restore the member axis after posterior sampling.
            outcome_ensemble = _tensor_outcome_ensemble.get()
            preference_ensemble = is_ensemble(self.pref_model)
            if outcome_ensemble:
                samples = samples.movedim(-3, 1)
            missing = (
                len(self.pref_model.batch_shape)
                - int(preference_ensemble)
                - (samples.ndim - (4 if outcome_ensemble else 3))
            )
            if missing > 0:
                prefix = 2 if outcome_ensemble else 1
                samples = samples.reshape(
                    *samples.shape[:prefix], *((1,) * missing), *samples.shape[prefix:]
                )
            posterior = self.pref_model.posterior(samples)
            axes = 0 if self.sampler is None else len(self.sampler.sample_shape)
            utility = (
                posterior.mean.squeeze(-1)
                if self.sampler is None
                else self.sampler(posterior).squeeze(-1)
            )
            if outcome_ensemble:
                utility = utility.movedim(axes + 1, -3 if preference_ensemble else -2)
            if self.sampler is None:
                return utility
            # Preference MC dimensions combine with the first outcome MC axis;
            # both independent MCMC axes remain available to utility reduction.
            return utility.reshape(-1, *utility.shape[axes + 1 :])

        from botorch_rs import _botorch_rs as _rs

        shape = tuple(to_flat(samples, "samples")[1])
        if len(shape) < 3:
            raise ValueError("samples should have at least 3 dimensions.")
        if self.sampler is None:
            from botorch_rs.models.deterministic import GenericDeterministicModel

            if isinstance(self.pref_model, GenericDeterministicModel):
                if model_index is not None:
                    raise UnsupportedError(
                        "Batched caller-defined deterministic preferences require explicit utility selection."
                    )
                # Explicit caller-defined utilities retain their Torch graph
                # and need no extra native input-dimension annotation.
                mean = self.pref_model.posterior(samples).mean
                if is_torch_tensor(mean):
                    return mean.squeeze(-1)
                data, mshape = to_flat(mean, "mean")
                return from_flat(data, mshape[:-1], kind_of(samples))
        from botorch_rs._arrays import broadcast_shapes

        batch = broadcast_shapes(
            shape[:-2], () if model_index is not None else tuple(self.pref_model.batch_shape)
        )
        if batch is None:
            raise BotorchTensorDimensionError(
                f"Outcome sample batch {shape[:-2]} does not broadcast with preference model "
                f"batch {tuple(self.pref_model.batch_shape)}."
            )
        s0 = batch[0]
        nb = math.prod(batch[1:])
        q = shape[-2]
        if self.sampler is None:
            n = 1
            z = [0.0] * (s0 * nb * q)
        else:
            posterior = self.pref_model.posterior(samples)
            # Preference draws retain the outcome MC axis, and are shared
            # across t-batches, as in BoTorch's batch_range_override.
            self.sampler._construct_base_samples(posterior)
            z_col, _ = to_flat(self.sampler.base_samples, "base_samples")
            n = math.prod(self.sampler.sample_shape)
            z = []
            for i in range(n):
                for s in range(s0):
                    block = list(z_col[(i * s0 + s) * q : (i * s0 + s + 1) * q])
                    for _ in range(nb):
                        z.extend(block)
        zpair = (z, (n, *batch, q))
        handle = self.pref_model._acquisition_model(None)
        out_shape = (n * s0, *batch[1:], q)
        if is_torch_tensor(samples) and samples.requires_grad:
            import torch

            if torch.is_grad_enabled():
                return _learned_samples_autograd(handle, samples, zpair, out_shape, model_index)
        (vals, _), _ = _rs.learned_objective_samples(
            handle, to_flat(samples, "samples"), zpair, model_index=model_index
        )
        return from_flat(vals, out_shape, kind_of(samples))

    def _spec(self) -> tuple[Any, ...]:
        return ("callable", self)


__all__ = [
    "ConstrainedMCObjective",
    "ExpectationPosteriorTransform",
    "GenericMCObjective",
    "IdentityMCObjective",
    "LearnedObjective",
    "LinearMCObjective",
    "MCAcquisitionObjective",
    "PosteriorTransform",
    "ScalarizedPosteriorTransform",
]
