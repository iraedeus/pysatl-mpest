"""Experiment code for the research on scale regularization in the M-step (issue #92).

A short EM for a univariate normal mixture whose only replaceable part is the update of ``sigma``,
the variants of that update, the scenarios and the metrics. The notebook
``92-variance-regularization.ipynb`` next to this module runs them and shows the results. Nothing here
is part of the library.
"""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy import stats
from scipy.special import logsumexp

NORMAL_IQR = float(2 * stats.norm.ppf(0.75))
WIDTH_C = 1e-6
"""`RELATIVE_WIDTH_TOLERANCE` of the library."""


# ----------------------------------------------------------------------------------------------------
# Variants of the sigma update
# ----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Variant:
    """One rule of the M-step for a normal mixture.

    ``update`` gets the sample, the responsibilities and the new weights and returns ``(mu, sigma)``.
    ``penalty`` is the log-prior added to the log-likelihood in the objective (zero for the variants
    without a prior); the multistart selects the run with the largest objective.
    """

    name: str
    label: str
    update: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
    penalty: Callable[[np.ndarray, np.ndarray], float] = field(default=lambda mu, sigma: 0.0)


def _weighted_moments(X: np.ndarray, H: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    N = H.sum(axis=0)
    mu = (H * X[:, None]).sum(axis=0) / N
    v = (H * (X[:, None] - mu) ** 2).sum(axis=0) / N
    return N, mu, v


def width_bound(X: np.ndarray, c: float = WIDTH_C) -> Variant:
    """A: the rule of the library after #51, sigma is raised to c * std(X) / NORMAL_IQR."""

    floor = c * X.std() / NORMAL_IQR

    def update(X: np.ndarray, H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        _, mu, v = _weighted_moments(X, H)
        return mu, np.maximum(np.sqrt(v), floor)

    return Variant("A" if c == WIDTH_C else f"A{c:g}", f"A: width bound c={c:g}", update)


def additive(X: np.ndarray, eps: float) -> Variant:
    """B: sigma^2 = v + eps * var(X), the relative analogue of scikit-learn's reg_covar.

    It is not the maximizer of a penalized objective, so the multistart selects by the log-likelihood.
    """

    add = eps * X.var()

    def update(X: np.ndarray, H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        _, mu, v = _weighted_moments(X, H)
        return mu, np.sqrt(v + add)

    return Variant(f"B{eps:g}", f"B: additive eps={eps:g}", update)


def conjugate_prior(X: np.ndarray, k: int, kappa: float = 0.01, nu: float = 3.0) -> Variant:
    """C: MAP M-step with the default conjugate prior of Fraley and Raftery (2007) for one dimension.

    Prior: mu | sigma^2 ~ N(mean(X), sigma^2 / kappa), sigma^2 ~ InvGamma(nu / 2, zeta / 2),
    zeta = var(X) / k^2, kappa = 0.01, nu = d + 2 = 3. The update is the joint posterior mode, and EM
    with it increases the posterior monotonically.
    """

    mu_p = X.mean()
    zeta = X.var() / k**2

    def update(X: np.ndarray, H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        N, xbar, v = _weighted_moments(X, H)
        mu = (N * xbar + kappa * mu_p) / (N + kappa)
        scatter = N * v + kappa * N / (kappa + N) * (xbar - mu_p) ** 2
        sigma2 = (zeta + scatter) / (nu + N + 3)
        return mu, np.sqrt(sigma2)

    def penalty(mu: np.ndarray, sigma: np.ndarray) -> float:
        s2 = sigma**2
        log_mu = stats.norm.logpdf(mu, mu_p, np.sqrt(s2 / kappa))
        log_s2 = stats.invgamma.logpdf(s2, nu / 2, scale=zeta / 2)
        return float(np.sum(log_mu + log_s2))

    return Variant("C", "C: conjugate prior (Fraley-Raftery)", update, penalty)


def ratio_constraint(X: np.ndarray, r: float) -> Variant:
    """D: sigma_min / sigma_max >= r, by raising the small sigmas after the step (an approximate projection)."""

    floor = WIDTH_C * X.std() / NORMAL_IQR

    def update(X: np.ndarray, H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        _, mu, v = _weighted_moments(X, H)
        sigma = np.maximum(np.sqrt(v), floor)
        return mu, np.maximum(sigma, r * sigma.max())

    return Variant(f"D{r:g}", f"D: ratio r={r:g}", update)


def all_variants(X: np.ndarray, k: int) -> list[Variant]:
    """The variants of the first round, in the order of the tables."""

    return [
        width_bound(X),
        *(additive(X, eps) for eps in (1e-6, 1e-4, 1e-3, 1e-2)),
        conjugate_prior(X, k),
        *(ratio_constraint(X, r) for r in (0.01, 0.1)),
    ]


# ----------------------------------------------------------------------------------------------------
# EM
# ----------------------------------------------------------------------------------------------------


@dataclass
class Fit:
    weights: np.ndarray
    mu: np.ndarray
    sigma: np.ndarray
    loglik: float
    objective: float
    iterations: int
    H: np.ndarray


def loglik(X: np.ndarray, w: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:
    return float(logsumexp(np.log(w) + stats.norm.logpdf(X[:, None], mu, sigma), axis=1).sum())


def em(
    X: np.ndarray,
    w: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    variant: Variant,
    max_iter: int = 200,
    tol: float = 1e-9,
) -> Fit:
    """EM with the M-step of ``variant``: the E-step and the weights are those of the library.

    It stops when the objective changes by at most ``tol`` per point. The change is absolute: the
    log-likelihood shifts by ``-n log(scale)`` when the units change, its increments do not, so the stop
    does not depend on the units.
    """

    w, mu, sigma = (np.asarray(a, dtype=float).copy() for a in (w, mu, sigma))
    previous = -np.inf
    with np.errstate(all="ignore"):
        for iteration in range(1, max_iter + 1):
            joint = np.log(w) + stats.norm.logpdf(X[:, None], mu, sigma)
            H = np.exp(joint - logsumexp(joint, axis=1, keepdims=True))
            H[np.isnan(H)] = 0.0
            N = H.sum(axis=0)
            # Like the library: a component with total responsibility at most 1e-9 is not updated.
            alive = N > 1e-9
            w = N / len(X)
            new_mu, new_sigma = variant.update(X, H)
            mu = np.where(alive, new_mu, mu)
            sigma = np.where(alive, new_sigma, sigma)
            current = loglik(X, w, mu, sigma) + variant.penalty(mu, sigma)
            if abs(current - previous) <= tol * len(X):
                break
            previous = current
    ll = loglik(X, w, mu, sigma)
    return Fit(w, mu, sigma, ll, ll + variant.penalty(mu, sigma), iteration, H)


# ----------------------------------------------------------------------------------------------------
# Scenarios
# ----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    k: int
    truth: tuple[tuple[float, float, float], ...]
    """(weight, mu, sigma) of the true mixture without atoms."""
    make: Callable[[np.random.Generator], np.ndarray]
    scale: float = 1.0
    dataset: str = ""
    """Name of the data set; scenarios that differ only in ``k`` share it."""


def _draw(rng: np.random.Generator, truth: tuple[tuple[float, float, float], ...], n: int) -> np.ndarray:
    weights = np.array([t[0] for t in truth])
    labels = rng.choice(len(truth), size=n, p=weights)
    mu = np.array([t[1] for t in truth])[labels]
    sigma = np.array([t[2] for t in truth])[labels]
    return rng.normal(mu, sigma)


TWO_MODES = ((0.5, 0.0, 1.0), (0.5, 4.0, 1.0))
NARROW = ((0.9, 0.0, 1.0), (0.1, 3.0, 0.1))
ATOM_VALUE = 4.25


def scenarios_round2(scale: float = 1.0) -> list[Scenario]:
    """The scenarios of the second round: the cost (S1, S4), atoms of three sizes and rounding with k = 3."""

    def atoms(m: int) -> Callable[[np.random.Generator], np.ndarray]:
        return lambda rng: np.concatenate([_draw(rng, TWO_MODES, 500), np.full(m, ATOM_VALUE)]) * scale

    return [
        Scenario("S1", "two modes, no atoms (control)", 2, TWO_MODES, lambda rng: _draw(rng, TWO_MODES, 500) * scale, scale),
        Scenario("S4", "a real narrow component, k = 2", 2, NARROW, lambda rng: _draw(rng, NARROW, 500) * scale, scale),
        Scenario("S4k3", "a real narrow component, k = 3", 3, NARROW, lambda rng: _draw(rng, NARROW, 500) * scale, scale),
        Scenario("S2k3-5", "5 points at 4.25, k = 3", 3, TWO_MODES, atoms(5), scale),
        Scenario("S2k3-25", "25 points at 4.25, k = 3", 3, TWO_MODES, atoms(25), scale),
        Scenario("S2k3-50", "50 points at 4.25, k = 3", 3, TWO_MODES, atoms(50), scale),
        Scenario("S3k3", "rounded to 0.1, k = 3", 3, TWO_MODES, lambda rng: np.round(_draw(rng, TWO_MODES, 500), 1) * scale, scale),
    ]


def variants_round2(X: np.ndarray, k: int) -> list[Variant]:
    """The variants of the second round: A, a finer grid of B, C and D with r = 0.1."""

    return [
        width_bound(X),
        *(additive(X, eps) for eps in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)),
        conjugate_prior(X, k),
        ratio_constraint(X, 0.1),
    ]


def variants_round3(X: np.ndarray, k: int) -> list[Variant]:
    """The variants of the third round: the width bound with a larger c against B with eps = 1e-3."""

    return [
        width_bound(X),
        *(width_bound(X, c) for c in (1e-3, 1e-2, 4e-2, 1e-1)),
        additive(X, 1e-3),
    ]


def scenarios(scale: float = 1.0) -> list[Scenario]:
    """S1-S4 of the plan, with S2 and S3 also for k = 3 (one component more than the truth)."""

    def s1(rng: np.random.Generator) -> np.ndarray:
        return _draw(rng, TWO_MODES, 500)

    def s2(rng: np.random.Generator) -> np.ndarray:
        return np.concatenate([_draw(rng, TWO_MODES, 500), np.full(25, ATOM_VALUE)])

    def s3(rng: np.random.Generator) -> np.ndarray:
        return np.round(_draw(rng, TWO_MODES, 500), 1)

    def s4(rng: np.random.Generator) -> np.ndarray:
        return _draw(rng, NARROW, 500)

    def scaled(make: Callable[[np.random.Generator], np.ndarray]) -> Callable[[np.random.Generator], np.ndarray]:
        return lambda rng: make(rng) * scale

    return [
        Scenario("S1", "two modes, no atoms (control)", 2, TWO_MODES, scaled(s1), scale),
        Scenario("S2", "S1 + 25 points at 4.25 (stuck sensor)", 2, TWO_MODES, scaled(s2), scale),
        Scenario("S2k3", "S2 with k = 3", 3, TWO_MODES, scaled(s2), scale),
        Scenario("S3", "S1 rounded to 0.1", 2, TWO_MODES, scaled(s3), scale),
        Scenario("S3k3", "S3 with k = 3", 3, TWO_MODES, scaled(s3), scale),
        Scenario("S4", "0.9 N(0, 1) + 0.1 N(3, 0.1): a real narrow component", 2, NARROW, scaled(s4), scale),
    ]


@dataclass(frozen=True)
class Dataset:
    """A data set of the final run: the true mixture and what is added to it."""

    name: str
    truth: tuple[tuple[float, float, float], ...]
    n: int = 500
    atom_count: int = 0
    rounding: float | None = None

    def make(self, rng: np.random.Generator, scale: float = 1.0) -> np.ndarray:
        X = _draw(rng, self.truth, self.n)
        if self.rounding is not None:
            X = np.round(X / self.rounding) * self.rounding
        if self.atom_count:
            X = np.concatenate([X, np.full(self.atom_count, ATOM_VALUE)])
        return X * scale


DATASETS = {
    d.name: d
    for d in (
        Dataset("two-modes", TWO_MODES),
        Dataset("atom5", TWO_MODES, atom_count=5),
        Dataset("atom25", TWO_MODES, atom_count=25),
        Dataset("atom50", TWO_MODES, atom_count=50),
        Dataset("rounded", TWO_MODES, rounding=0.1),
        Dataset("narrow", NARROW),
    )
}

FINAL_SCENARIOS = (
    ("two-modes", 2),
    ("atom25", 2),
    ("rounded", 2),
    ("narrow", 2),
    ("narrow", 3),
    ("atom5", 3),
    ("atom25", 3),
    ("atom50", 3),
    ("rounded", 3),
)
"""(data set, k) of the final run."""


def scenarios_final(scale: float = 1.0) -> list[Scenario]:
    """Every data set of :data:`DATASETS` with the numbers of components of :data:`FINAL_SCENARIOS`."""

    out = []
    for name, k in FINAL_SCENARIOS:
        d = DATASETS[name]
        out.append(
            Scenario(f"{name}-k{k}", f"{name}, k = {k}", k, d.truth, lambda rng, d=d: d.make(rng, scale), scale, name)
        )
    return out


def variants_final(X: np.ndarray, k: int) -> list[Variant]:
    """The variants of the final run: the width bound with three c, two B, C and D with r = 0.1."""

    return [
        width_bound(X),
        width_bound(X, 1e-2),
        width_bound(X, 1e-1),
        additive(X, 1e-3),
        additive(X, 3e-3),
        conjugate_prior(X, k),
        ratio_constraint(X, 0.1),
    ]


# ----------------------------------------------------------------------------------------------------
# Starts from the library
# ----------------------------------------------------------------------------------------------------


def library_starts(X: np.ndarray, k: int, n_starts: int, seed: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Starts of ``ClusterInitializer`` with k-means and random centers, half each; failed runs are skipped."""

    from pysatl_core.families import ParametricFamilyRegister
    from pysatl_core.types import FamilyName

    import pysatl_mpest  # noqa: F401  (registers the families)
    from pysatl_mpest.initializers import (
        ClusterInitializer,
        InitializationError,
        KMeansPartitioner,
        RandomCentersPartitioner,
    )

    normal = ParametricFamilyRegister.get(FamilyName.NORMAL)
    initializers = [ClusterInitializer(KMeansPartitioner()), ClusterInitializer(RandomCentersPartitioner())]
    starts = []
    for i in range(n_starts):
        initializer = initializers[i % 2]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mixture = initializer.initialize(X, [normal] * k, random_state=seed * 1000 + i)
        except InitializationError:
            continue
        w = np.asarray(mixture.weights, dtype=float)
        mu = np.array([c.parameters["mu"] for c in mixture])
        sigma = np.array([c.parameters["sigma"] for c in mixture])
        starts.append((w, mu, sigma))
    return starts


# ----------------------------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------------------------


def atom_share(X: np.ndarray, H: np.ndarray) -> np.ndarray:
    """For every component, the largest share of its responsibility that sits on one value of the sample."""

    values, inverse = np.unique(X, return_inverse=True)
    mass = np.zeros((len(values), H.shape[1]))
    np.add.at(mass, inverse, H)
    return mass.max(axis=0) / H.sum(axis=0)


def is_degenerate(X: np.ndarray, fit: Fit) -> bool:
    """Degenerate: some sigma below 1e-3 * std(X), or a component with more than half its weight on one value."""

    return bool(fit.sigma.min() < 1e-3 * X.std() or atom_share(X, fit.H).max() > 0.5)


def parameter_error(fit: Fit, truth: tuple[tuple[float, float, float], ...], scale: float) -> float:
    """Max over the true components of |mu - mu*| / sigma* after matching by mu (nearest fitted component)."""

    errors = []
    for _, mu_t, sigma_t in truth:
        j = int(np.argmin(np.abs(fit.mu / scale - mu_t)))
        errors.append(abs(fit.mu[j] / scale - mu_t) / sigma_t)
    return float(max(errors))


def sigma_bias(fit: Fit, truth: tuple[tuple[float, float, float], ...], scale: float) -> float:
    """Max over the true components of |log(sigma / sigma*)| after matching by mu."""

    biases = []
    for _, mu_t, sigma_t in truth:
        j = int(np.argmin(np.abs(fit.mu / scale - mu_t)))
        biases.append(abs(np.log(fit.sigma[j] / scale / sigma_t)))
    return float(max(biases))


def heldout_loglik(fit: Fit, truth: tuple[tuple[float, float, float], ...], scale: float, rng: np.random.Generator) -> float:
    """Mean log-density of 5000 points of the true mixture without atoms, in the units of scale 1."""

    Y = _draw(rng, truth, 5000) * scale
    return loglik(Y, fit.weights, fit.mu, fit.sigma) / len(Y) + np.log(scale)


# ----------------------------------------------------------------------------------------------------
# One round
# ----------------------------------------------------------------------------------------------------


@dataclass
class Result:
    scenario: str
    variant: str
    seed: int
    degenerate: bool
    min_sigma_rel: float
    heldout: float
    param_error: float
    sigma_bias: float
    iterations: int
    winner: Fit


def run_round(
    n_samples: int,
    n_starts: int,
    scale: float = 1.0,
    only: tuple[str, ...] | None = None,
    scenario_list: Callable[[float], list[Scenario]] = scenarios,
    variant_list: Callable[[np.ndarray, int], list[Variant]] = all_variants,
) -> list[Result]:
    """Multistart of every variant on every sample of every scenario; the winner is the best objective."""

    results = []
    for scenario in scenario_list(scale):
        if only is not None and scenario.name not in only:
            continue
        for seed in range(n_samples):
            X = scenario.make(np.random.default_rng(seed))
            starts = library_starts(X, scenario.k, n_starts, seed)
            for variant in variant_list(X, scenario.k):
                fits = [em(X, *start, variant) for start in starts]
                fits = [f for f in fits if np.isfinite(f.objective)]
                winner = max(fits, key=lambda f: f.objective)
                results.append(
                    Result(
                        scenario.name,
                        variant.name,
                        seed,
                        is_degenerate(X, winner),
                        float(winner.sigma.min() / X.std()),
                        heldout_loglik(winner, scenario.truth, scale, np.random.default_rng(10_000 + seed)),
                        parameter_error(winner, scenario.truth, scale),
                        sigma_bias(winner, scenario.truth, scale),
                        winner.iterations,
                        winner,
                    )
                )
    return results


# ----------------------------------------------------------------------------------------------------
# Records and tables
# ----------------------------------------------------------------------------------------------------


def to_records(results: list[Result], scale: float) -> list[dict]:
    """Plain dictionaries for JSON: the metrics and the parameters of the winner."""

    return [
        {
            "scenario": r.scenario,
            "variant": r.variant,
            "seed": r.seed,
            "scale": scale,
            "degenerate": r.degenerate,
            "min_sigma_rel": r.min_sigma_rel,
            "heldout": r.heldout,
            "param_error": r.param_error,
            "sigma_bias": r.sigma_bias,
            "iterations": r.iterations,
            "weights": [float(x) for x in r.winner.weights],
            "mu": [float(x) for x in r.winner.mu],
            "sigma": [float(x) for x in r.winner.sigma],
        }
        for r in results
    ]


def summary_table(records: list[dict], scenario_names: list[str], variant_names: list[str], scale: float = 1.0) -> str:
    """Markdown table: degenerate winners and medians of the metrics by scenario and variant."""

    lines = [
        "| Scenario | Variant | Degenerate | median min σ / s | median held-out ℓ | median μ error | median σ bias | median iterations |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for sc in scenario_names:
        for v in variant_names:
            rs = [r for r in records if r["scenario"] == sc and r["variant"] == v and r["scale"] == scale]
            if not rs:
                continue
            lines.append(
                f"| {sc} | {v} | {sum(r['degenerate'] for r in rs)}/{len(rs)} "
                f"| {np.median([r['min_sigma_rel'] for r in rs]):.2e} "
                f"| {np.median([r['heldout'] for r in rs]):.4f} "
                f"| {np.median([r['param_error'] for r in rs]):.3f} "
                f"| {np.median([r['sigma_bias'] for r in rs]):.3f} "
                f"| {np.median([r['iterations'] for r in rs]):.0f} |"
            )
    return "\n".join(lines)


def scale_differences(records: list[dict], scenario: str, variant: str, other_scale: float) -> list[float]:
    """Per seed: the largest difference between the winners at scale 1 and at ``other_scale``, in units of sigma.

    ``inf`` when the winners have a different number of components or the multistart chose another run.
    """

    base = {r["seed"]: r for r in records if r["scenario"] == scenario and r["variant"] == variant and r["scale"] == 1.0}
    out = []
    for r in records:
        if r["scenario"] != scenario or r["variant"] != variant or r["scale"] != other_scale:
            continue
        a = base[r["seed"]]
        mu_a, s_a = np.array(a["mu"]), np.array(a["sigma"])
        mu_b, s_b = np.array(r["mu"]) / other_scale, np.array(r["sigma"]) / other_scale
        if len(mu_a) != len(mu_b):
            out.append(np.inf)
            continue
        ia, ib = np.argsort(mu_a), np.argsort(mu_b)
        out.append(float(max(np.max(np.abs(mu_a[ia] - mu_b[ib]) / s_a[ia]), np.max(np.abs(np.log(s_a[ia] / s_b[ib]))))))
    return out
