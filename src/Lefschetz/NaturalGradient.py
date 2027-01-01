"""Matrix-free projected natural-gradient steps for one Empool scorer.

For a fixed sampled history, let J be the Jacobian of the conditioned scores
with respect to this scorer's trainable parameters (NG-02), F the block
conditional forest Fisher (NG-01), P the score-gauge projector, and B the
number of original graphs. For a gradient g of the *mean* training surrogate,
solve

    [J^T P (F + lambda I) P J / B + mu I] delta = -eta g.

This is the mean-batch convention of experiments VI/VII. Damping is in the
projected score space and in parameter space, not on the raw forest logits.
Use a cached VJP and a fresh JVP per CG iteration; neither J nor its parameter
Gram matrix is materialized. The safeguarded result is a parameter increment
to ADD directly (not an Adam gradient). No model/optimizer mutation occurs.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import math
from typing import Literal

import torch
from torch import Tensor

from .ScoreReplay import ScoreReplay
from .NGProfiling import StageProfiler, timed


@dataclass(frozen=True)
class NaturalGradientOptions:
    step_size: float = 0.25
    score_damping: float = 1e-3
    parameter_damping: float = 1e-3
    cg_iterations: int = 8
    cg_rtol: float = 1e-10
    score_cap: float = 2.0
    max_backtracks: int = 32
    fisher_mode: Literal["full", "diagonal"] = "full"
    fisher_factorization: Literal["cholesky", "qr"] = "cholesky"
    fisher_dtype: torch.dtype = torch.float64
    solver_dtype: torch.dtype = torch.float64

    def __post_init__(self) -> None:
        scalars = (self.step_size, self.score_damping, self.parameter_damping,
                   self.cg_rtol, self.score_cap)
        if not all(math.isfinite(x) for x in scalars):
            raise ValueError("natural-gradient options must be finite")
        if self.step_size < 0 or self.score_damping < 0 or self.parameter_damping <= 0:
            raise ValueError("require step_size, score_damping >= 0 and parameter_damping > 0")
        if self.cg_iterations < 1 or self.max_backtracks < 0 or self.cg_rtol < 0 or self.score_cap <= 0:
            raise ValueError("invalid CG or score-step safeguard settings")
        if self.fisher_mode not in ("full", "diagonal"):
            raise ValueError("fisher_mode must be full or diagonal")
        if self.fisher_factorization not in ("cholesky", "qr"):
            raise ValueError("fisher_factorization must be cholesky or qr")
        if any(d not in (torch.float32, torch.float64) for d in (self.fisher_dtype, self.solver_dtype)):
            raise ValueError("Fisher and CG arithmetic require float32 or float64")


@dataclass(frozen=True)
class CGResult:
    solution: Tensor
    iterations: Tensor
    relative_residual: Tensor
    breakdown: Tensor


@torch.no_grad()
def conjugate_gradient(matvec: Callable[[Tensor], Tensor], rhs: Tensor, *,
                       iterations: int = 8, rtol: float = 1e-10) -> CGResult:
    """Zero-start CG with a fixed device-side schedule and safe inactive masks.

    Normalize the RHS to avoid underflow for small, nonzero policy gradients.
    Convergence and breakdown are tracked on-device; CUDA does not synchronize
    at every iteration. CPU may exit early. A breakdown is exposed explicitly;
    callers must not apply an untrusted partial iterate.
    """
    if rhs.ndim != 1 or not rhs.is_floating_point():
        raise ValueError("CG expects a floating-point vector")
    if iterations < 1 or not math.isfinite(rtol) or rtol < 0:
        raise ValueError("invalid CG settings")
    rhs = rhs.detach()
    norm = torch.linalg.vector_norm(rhs)
    x = torch.zeros_like(rhs)
    count = torch.zeros((), device=rhs.device, dtype=torch.long)
    failed = ~torch.isfinite(norm)
    # One early check prevents all operator work for a truly zero RHS.
    if not bool(torch.isfinite(norm) & (norm > 0)):
        residual = torch.where(failed, norm.new_tensor(float("inf")), norm.new_zeros(()))
        return CGResult(x, count, residual, failed)

    r = rhs / norm
    p = r.clone()
    rr = r.dot(r)
    active = torch.ones((), device=rhs.device, dtype=torch.bool)
    threshold = rr * (rtol ** 2)
    for _ in range(iterations):
        ap = matvec(p)
        denom = p.dot(ap)
        valid = active & torch.isfinite(ap).all() & torch.isfinite(denom) & (denom > 0)
        alpha = rr / torch.where(valid, denom, 1.0)
        alpha = torch.where(valid, alpha, 0.0)
        trial_x = x + alpha * p
        trial_r = r - alpha * torch.where(valid, ap, 0.0)
        trial_rr = trial_r.dot(trial_r)
        valid = (valid & torch.isfinite(trial_x).all() & torch.isfinite(trial_r).all()
                 & torch.isfinite(trial_rr))
        failed = failed | (active & ~valid)
        count = count + valid.long()
        x = torch.where(valid, trial_x, x)
        r = torch.where(valid, trial_r, r)
        new_rr = torch.where(valid, trial_rr, rr)
        active = valid & (new_rr > threshold)
        beta = new_rr / torch.where(active & (rr > 0), rr, 1.0)
        p = torch.where(active, r + beta * p, 0.0)
        rr = new_rr
        if rhs.device.type == "cpu" and not bool(active):
            break
    x = x * norm
    finite = torch.isfinite(x).all()
    return CGResult(torch.where(finite, x, 0.0), count, rr.clamp_min(0).sqrt(), failed | ~finite)


class _ParameterVector:
    """Stable scorer-local parameter order, with FP64 Krylov arithmetic by default."""

    def __init__(self, params: Mapping[str, Tensor], device: torch.device,
                 dtype: torch.dtype) -> None:
        self.params = dict(params)
        self.names = tuple(self.params)
        self.sizes = tuple(p.numel() for p in self.params.values())
        self.size = sum(self.sizes)
        self.prototype = torch.empty(0, device=device, dtype=dtype)
        if any(p.device != device or not p.is_floating_point() for p in self.params.values()):
            raise ValueError("scorer parameters must be floating point on the replay device")

    def pack(self, values: Mapping[str, Tensor | None], *, allow_missing: bool = False) -> Tensor:
        extras = values.keys() - self.params.keys()
        if extras or (not allow_missing and values.keys() != self.params.keys()):
            raise ValueError("parameter vector keys must match the trainable scorer")
        parts = []
        for name, p in self.params.items():
            value = values.get(name)
            if value is None:
                if not allow_missing:
                    raise ValueError(f"missing parameter vector entry {name}")
                parts.append(self.prototype.new_zeros(p.numel()))
            else:
                if value.shape != p.shape or value.device != p.device or not value.is_floating_point():
                    raise ValueError(f"invalid parameter vector entry {name}")
                parts.append(value.reshape(-1).to(self.prototype.dtype))
        return torch.cat(parts) if parts else self.prototype.new_empty(0)

    def unpack(self, vector: Tensor) -> dict[str, Tensor]:
        if vector.shape != (self.size,) or vector.device != self.prototype.device or not vector.is_floating_point():
            raise ValueError("expected a packed scorer parameter vector")
        if not self.names:
            return {}
        return {name: chunk.reshape_as(self.params[name]).to(self.params[name].dtype)
                for name, chunk in zip(self.names, vector.split(self.sizes))}


class ProjectedFisherOperator:
    """Mean-batch damped Fisher pullback at the captured parameter primals.

    A single reverse graph is cached for the VJP. Every JVP replays only the
    conditioned scorer, with fixed features/topology. Compute score-space
    products in solver precision, and cast AD inputs to their primal dtypes.
    The operator is valid until the scorer parameters or replay state change.
    """

    @torch.no_grad()
    def __init__(self, replay: ScoreReplay, options: NaturalGradientOptions = NaturalGradientOptions(), *,
                 profiler: StageProfiler | None = None) -> None:
        self.replay = replay
        self.profiler = profiler
        self.options = options
        self.params = replay.parameters()
        self.observed = replay.observed_scores()
        self.layout = _ParameterVector(self.params, self.observed.device, options.solver_dtype)
        if not self.layout.size or not replay.size or replay.num_graphs < 1:
            raise ValueError("cannot build a Fisher pullback for an empty scorer/replay")
        with timed(profiler, "vjp_setup"):
            base, self._pullback = torch.func.vjp(replay.scores, self.params)
            self.base_scores = base.detach()
        with timed(profiler, "fisher_build"):
            self.metrics = replay.fisher_metrics(mode=options.fisher_mode,
                                                 factorization=options.fisher_factorization,
                                                 dtype=options.fisher_dtype)
        self.fisher_fallbacks = sum(metric.fallback_count for metric in self.metrics)
        if profiler is not None:
            buckets = [bucket for metric in self.metrics for bucket in metric.buckets]
            tensors = [t for bucket in buckets for t in
                       (bucket.score_index, bucket.valid, bucket.marginals, bucket.diagonal, bucket.coupling)
                       if t is not None]
            profiler.observe("score_coordinates", replay.size)
            profiler.observe("parameter_coordinates", self.layout.size)
            profiler.observe("fisher_storage_bytes", sum(t.numel() * t.element_size() for t in tensors))
            profiler.observe("fisher_blocks", sum(bucket.valid.shape[0] for bucket in buckets))
            profiler.observe("max_padded_score_width", max((bucket.valid.shape[1] for bucket in buckets), default=0))

    def pack(self, values: Mapping[str, Tensor | None], *, allow_missing: bool = False) -> Tensor:
        return self.layout.pack(values, allow_missing=allow_missing)

    def unpack(self, vector: Tensor) -> dict[str, Tensor]:
        return self.layout.unpack(vector)

    @torch.no_grad()
    def jvp(self, direction: Tensor) -> Tensor:
        _, tangent = torch.func.jvp(self.replay.scores, (self.params,), (self.unpack(direction),))
        return tangent.detach().to(self.options.solver_dtype)

    @torch.no_grad()
    def vjp(self, cotangent: Tensor) -> Tensor:
        if cotangent.shape != self.base_scores.shape or cotangent.device != self.base_scores.device:
            raise ValueError("expected a packed conditional score cotangent")
        result, = self._pullback(cotangent.to(self.base_scores.dtype))
        return self.pack(result).detach()

    @torch.no_grad()
    def project(self, vector: Tensor) -> Tensor:
        return torch.cat([metric.project(z) for metric, z in zip(self.metrics, self.replay.split(vector))])

    @torch.no_grad()
    def score_action(self, vector: Tensor) -> Tensor:
        """P(F + lambda I)P; also projects the diagonal approximation."""
        parts = []
        for metric, z in zip(self.metrics, self.replay.split(vector)):
            z = metric.project(z)
            parts.append(metric.project(metric.matvec(z) + self.options.score_damping * z))
        return torch.cat(parts)

    @torch.no_grad()
    def matvec(self, direction: Tensor) -> Tensor:
        with timed(self.profiler, "cg.jvp"):
            tangent = self.jvp(direction)
        with timed(self.profiler, "cg.fisher_action"):
            weighted = self.score_action(tangent)
        with timed(self.profiler, "cg.vjp"):
            return (self.vjp(weighted) / self.replay.num_graphs
                    + self.options.parameter_damping * direction)


@dataclass(frozen=True)
class NaturalGradientResult:
    """Detached increments and diagnostics; rejected/skipped steps are all zero."""

    delta: dict[str, Tensor]
    status: str
    gradient_norm: float
    cg_iterations: int = 0
    relative_residual: float = 0.0
    step_scale: float = 0.0
    linearized_score_change: float = 0.0
    actual_score_change: float = 0.0
    backtracks: int = 0
    fisher_fallbacks: int = 0

    @property
    def accepted(self) -> bool:
        return self.status == "accepted"


@torch.no_grad()
def solve_natural_gradient(replay: ScoreReplay, gradients: Mapping[str, Tensor | None],
                           options: NaturalGradientOptions = NaturalGradientOptions(), *,
                           profiler: StageProfiler | None = None) -> NaturalGradientResult:
    """Return a safeguarded scorer increment for a mean-loss gradient mapping.

    Missing/None entries are zero (e.g. an empty rank). A zero RHS avoids
    constructing the Fisher/VJP. Nonfinite gradients/scores, CG breakdown and
    exhausted backtracking give explicit zero-step statuses. Unexpected
    programming errors propagate. No parameters or .grad fields are modified.

    One scale is used for the entire shared scorer. First limit max|P J delta|;
    then replay trial parameters and halve the scale as needed until the actual
    max|P(s(theta + delta) - s(theta))| is finite and <= score_cap. Trial
    increments use the parameter's dtype, exactly as they will in a direct add.
    For bounded readouts the linear estimate uses the proposed direction,
    while the nonlinear guard and the returned increment use the projected step.
    """
    params = replay.parameters()
    observed = replay.observed_scores()
    layout = _ParameterVector(params, observed.device, options.solver_dtype)
    gradient = layout.pack(gradients, allow_missing=True).detach()
    grad_norm = float(torch.linalg.vector_norm(gradient))
    zero = layout.unpack(torch.zeros_like(gradient))

    def skip(status: str, **stats) -> NaturalGradientResult:
        return NaturalGradientResult(zero, status, grad_norm, **stats)

    if not math.isfinite(grad_norm):
        return skip("nonfinite_gradient")
    if not layout.size or not replay.size or replay.num_graphs < 1:
        return skip("empty_replay")
    if grad_norm == 0:
        return skip("zero_gradient")
    if options.step_size == 0:
        return skip("zero_step_size")
    # The trainable scorer normally produces finite scores. Reject nonfinite
    # primals rather than centering infinities in the nonlinear safeguard.
    if not bool(torch.isfinite(observed).all()):
        return skip("nonfinite_scores")

    op = ProjectedFisherOperator(replay, options, profiler=profiler)
    stats = {"fisher_fallbacks": op.fisher_fallbacks}
    if not torch.allclose(op.base_scores, op.observed, atol=1e-6, rtol=1e-5):
        return skip("replay_mismatch", **stats)
    with timed(profiler, "cg"):
        result = conjugate_gradient(op.matvec, -options.step_size * gradient,
                                    iterations=options.cg_iterations, rtol=options.cg_rtol)
    n_iter, residual, failed = torch.stack((
        result.iterations.to(torch.float64), result.relative_residual.to(torch.float64),
        result.breakdown.to(torch.float64),
    )).cpu().tolist()
    stats.update(cg_iterations=int(n_iter), relative_residual=residual)
    if failed:
        return skip("cg_breakdown", **stats)
    direction = result.solution
    # Very small steps may round to zero in the scorer's parameter dtype.
    with timed(profiler, "guard.linearized"):
        linear_max = float(op.project(op.jvp(direction)).abs().amax())
    if not math.isfinite(linear_max):
        return skip("nonfinite_direction", **stats)
    scale = min(1.0, options.score_cap / linear_max) if linear_max > 0 else 1.0
    for backtracks in range(options.max_backtracks + 1):
        with timed(profiler, "guard.trial"):
            delta = layout.unpack(direction * scale)
            if isinstance(replay, ScoreReplay) and replay.scorer.readout_bounds:
                replay.scorer.project_step_(params, delta)
            trial = {name: params[name] + update for name, update in delta.items()}
            trial_scores = replay.scores(trial)
            actual = op.project((trial_scores - op.base_scores).to(options.solver_dtype)).abs().amax()
            finite = torch.stack([torch.isfinite(t).all() for t in trial.values()]).all()
            actual = torch.where(finite & torch.isfinite(trial_scores).all(), actual, float("inf"))
            actual_max = float(actual)
        if math.isfinite(actual_max) and actual_max <= options.score_cap:
            return NaturalGradientResult(delta, "accepted", grad_norm, step_scale=scale,
                                         linearized_score_change=linear_max * scale,
                                         actual_score_change=actual_max, backtracks=backtracks, **stats)
        scale *= 0.5
    return skip("cap_rejected", backtracks=options.max_backtracks, **stats)
