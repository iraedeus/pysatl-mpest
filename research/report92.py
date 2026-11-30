"""Tables and figures of the notebook of the research on scale regularization (#92).

The notebook ``92-variance-regularization.ipynb`` only calls these functions, so that its cells stay short. The
results come from ``results/final/*.json`` written by ``run_rounds.py final``.
"""

__author__ = "Danil Totmyanin"
__copyright__ = "Copyright (c) 2026 PySATL project"
__license__ = "SPDX-License-Identifier: MIT"

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown
from scipy import stats

import em92

RESULTS = Path(__file__).parent / "results" / "final"

DATASET_TITLES = {
    "two-modes": "Две моды",
    "atom5": "Две моды + атом из 5 точек",
    "atom25": "Две моды + атом из 25 точек",
    "atom50": "Две моды + атом из 50 точек",
    "rounded": "Две моды, округление до 0.1",
    "narrow": "Широкая + узкая компонента",
}

DATASET_ADDED = {
    "two-modes": "—",
    "atom5": "5 точек ровно в 4.25 (1 % выборки)",
    "atom25": "25 точек ровно в 4.25 (5 % выборки)",
    "atom50": "50 точек ровно в 4.25 (9 % выборки)",
    "rounded": "все значения округлены до 0.1",
    "narrow": "—",
}

VARIANT_TITLES = {
    "A": "A: граница ширины, c = 1e-6 (сейчас)",
    "A0.01": "A: граница ширины, c = 0.01",
    "A0.1": "A: граница ширины, c = 0.1",
    "B0.001": "B: добавка к дисперсии, ε = 1e-3",
    "B0.003": "B: добавка к дисперсии, ε = 3e-3",
    "C": "C: априорное (Fraley–Raftery)",
    "D0.1": "D: σ_min / σ_max ≥ 0.1",
}
VARIANTS = list(VARIANT_TITLES)


def load() -> list[dict]:
    """Every record of the final run."""

    records = []
    for path in sorted(RESULTS.glob("*.json")):
        records += json.loads(path.read_text())
    return records


def scenario_title(name: str) -> str:
    """Title of a scenario: the data set and the number of components of the fit."""

    dataset, k = name.rsplit("-k", 1)
    return f"{DATASET_TITLES[dataset]}, оцениваем k = {k}"


# ----------------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------------


def datasets_table() -> Markdown:
    """True mixture and additions of every data set."""

    lines = [
        "| Данные | Компонента 1: вес, μ, σ | Компонента 2: вес, μ, σ | Что добавлено | Точек |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, d in em92.DATASETS.items():
        comps = [f"{w:g}, {m:g}, {s:g}" for w, m, s in d.truth]
        lines.append(f"| {DATASET_TITLES[name]} | {comps[0]} | {comps[1]} | {DATASET_ADDED[name]} | {d.n + d.atom_count} |")
    return Markdown("\n".join(lines))


def _true_density(grid: np.ndarray, truth: tuple[tuple[float, float, float], ...]) -> np.ndarray:
    return sum(w * stats.norm.pdf(grid, m, s) for w, m, s in truth)


def plot_datasets(seed: int = 0) -> None:
    """One sample of every data set with the true mixture over it."""

    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    for ax, (name, d) in zip(axes.flat, em92.DATASETS.items()):
        X = d.make(np.random.default_rng(seed))
        grid = np.linspace(-4, 8, 3000)
        ax.hist(X, bins=np.arange(-4, 8.05, 0.1), density=True, color="lightgrey", label="выборка")
        ax.plot(grid, _true_density(grid, d.truth), color="black", lw=1.5, label="истинная смесь")
        for w, m, s in d.truth:
            ax.plot(grid, w * stats.norm.pdf(grid, m, s), color="black", lw=0.8, ls="--")
        if d.atom_count:
            ax.annotate(
                f"атом: {d.atom_count} точек в {em92.ATOM_VALUE}",
                (em92.ATOM_VALUE, 0.5),
                xytext=(-170, 0),
                textcoords="offset points",
                color="red",
            )
        ax.set_ylim(0, 0.6)
        ax.set_title(DATASET_TITLES[name])
    axes[0, 0].legend(loc="upper left")
    fig.suptitle(f"Одна выборка каждого набора (сид {seed}); пунктир — компоненты истинной смеси")
    plt.tight_layout()


def scenarios_table() -> Markdown:
    """Scenarios: a data set and the number of components of the fit."""

    lines = ["| Сценарий | Данные | Компонент в истине | Оцениваем k | Что проверяет |", "| --- | --- | --- | --- | --- |"]
    purpose = {
        "two-modes-k2": "контроль: ничего плохого в данных нет, сколько стоит защита",
        "atom25-k2": "атом при правильном k",
        "rounded-k2": "округление при правильном k",
        "narrow-k2": "не задавит ли защита настоящую узкую компоненту",
        "narrow-k3": "то же при лишней компоненте",
        "atom5-k3": "лишняя компонента и маленький атом",
        "atom25-k3": "лишняя компонента и средний атом",
        "atom50-k3": "лишняя компонента и крупный атом",
        "rounded-k3": "лишняя компонента и округление",
    }
    for s in em92.scenarios_final():
        d = em92.DATASETS[s.dataset]
        lines.append(f"| {s.name} | {DATASET_TITLES[s.dataset]} | {len(d.truth)} | {s.k} | {purpose[s.name]} |")
    return Markdown("\n".join(lines))


def variants_table() -> Markdown:
    """The rules of the sigma update of every variant."""

    rules = {
        "A": r"$\sigma_j = \max(\sqrt{v_j},\ \sigma_{\min})$, $\sigma_{\min} = c \cdot s / 1.349$, $c = 10^{-6}$",
        "A0.01": r"то же, $c = 0.01$: $\sigma_{\min} \approx 0.0074\, s$",
        "A0.1": r"то же, $c = 0.1$: $\sigma_{\min} \approx 0.074\, s$",
        "B0.001": r"$\sigma_j^2 = v_j + \varepsilon s^2$, $\varepsilon = 10^{-3}$: $\sigma_j \ge 0.032\, s$",
        "B0.003": r"то же, $\varepsilon = 3 \cdot 10^{-3}$: $\sigma_j \ge 0.055\, s$",
        "C": r"$\sigma_j^2 = (N_j v_j + \zeta + \dots) / (N_j + 6)$, $\zeta = s^2 / k^2$ — MAP с априорным",
        "D0.1": r"$\sigma_j = \max(\sqrt{v_j},\ 0.1 \max_l \sigma_l)$",
    }
    meaning = {
        "A": "не даёт компоненте стать уже доли разброса выборки, остальные не трогает",
        "A0.01": "",
        "A0.1": "",
        "B0.001": "прибавляет к дисперсии каждой компоненты одну и ту же величину, как `reg_covar` в scikit-learn",
        "B0.003": "",
        "C": "тянет дисперсию каждой компоненты к $s^2/k^2$, тем сильнее, чем меньше в ней точек",
        "D0.1": "самая узкая компонента не уже 10 % самой широкой",
    }
    lines = ["| Вариант | Правило для σ | Смысл |", "| --- | --- | --- |"]
    for v in VARIANTS:
        lines.append(f"| {VARIANT_TITLES[v]} | {rules[v]} | {meaning[v]} |")
    return Markdown("\n".join(lines))


# ----------------------------------------------------------------------------------------------------
# Results of a scenario
# ----------------------------------------------------------------------------------------------------


def _scenario(name: str, scale: float = 1.0) -> em92.Scenario:
    return next(s for s in em92.scenarios_final(scale) if s.name == name)


def _records(records: list[dict], scenario: str, variant: str, scale: float = 1.0) -> list[dict]:
    return [r for r in records if r["scenario"] == scenario and r["variant"] == variant and r["scale"] == scale]


def representative_seed(records: list[dict], scenario: str) -> int:
    """The first sample on which the current bound A gives a degenerate winner, else sample 0."""

    return next((r["seed"] for r in _records(records, scenario, "A") if r["degenerate"]), 0)


def _degenerate_components(X: np.ndarray, r: dict) -> np.ndarray:
    """Mask of the components that are degenerate by the criterion of the research."""

    w, mu, sigma = (np.asarray(r[key]) for key in ("weights", "mu", "sigma"))
    with np.errstate(all="ignore"):
        joint = np.log(w) + stats.norm.logpdf(X[:, None], mu, sigma)
        H = np.exp(joint - joint.max(axis=1, keepdims=True))
        H /= H.sum(axis=1, keepdims=True)
    return (sigma < 1e-3 * X.std()) | (em92.atom_share(X, H) > 0.5)


def plot_scenario(records: list[dict], scenario: str) -> None:
    """The winner of every variant on one sample of the scenario, over its histogram and the true mixture."""

    sc = _scenario(scenario)
    seed = representative_seed(records, scenario)
    X = sc.make(np.random.default_rng(seed))
    ymax = 0.6
    fig, axes = plt.subplots(2, 4, figsize=(18, 7), sharex=True, sharey=True)
    base = np.linspace(-4, 8, 3000)
    for ax, v in zip(axes.flat, VARIANTS):
        r = next(r for r in _records(records, scenario, v) if r["seed"] == seed)
        mu, sigma, w = np.asarray(r["mu"]), np.asarray(r["sigma"]), np.asarray(r["weights"])
        grid = np.sort(np.concatenate([base, (mu[:, None] + sigma[:, None] * np.linspace(-4, 4, 81)).ravel()]))
        bad = _degenerate_components(X, r)
        ax.hist(X, bins=np.arange(-4, 8.05, 0.1), density=True, color="lightgrey")
        ax.plot(base, _true_density(base, sc.truth), color="black", lw=1, ls="--")
        ax.plot(grid, sum(wj * stats.norm.pdf(grid, m, s) for wj, m, s in zip(w, mu, sigma)), color="tab:blue", lw=1.5)
        for j, (wj, m, s) in enumerate(zip(w, mu, sigma)):
            peak = wj * stats.norm.pdf(0, 0, s)
            color = "red" if bad[j] else "tab:blue"
            ax.plot(grid, wj * stats.norm.pdf(grid, m, s), color=color, lw=0.8, alpha=0.7)
            if bad[j] or peak > ymax:
                ax.axvline(m, color=color, lw=1)
                ax.annotate(
                    f"σ = {s:.1e}\nвес {wj:.3f}", (m, ymax * 0.8), xytext=(-75, 0), textcoords="offset points", color=color
                )
        status = "ВЫРОЖДЕНО" if r["degenerate"] else "норм"
        ax.set_title(f"{VARIANT_TITLES[v]}\n{status}", color="red" if r["degenerate"] else "black", fontsize=10)
        ax.set_ylim(0, ymax)
    legend = axes.flat[-1]
    legend.axis("off")
    legend.plot([], [], color="black", ls="--", label="истинная смесь")
    legend.plot([], [], color="tab:blue", lw=1.5, label="оценка (победитель мультистарта)")
    legend.plot([], [], color="tab:blue", lw=0.8, label="компоненты оценки")
    legend.plot([], [], color="red", lw=0.8, label="вырожденная компонента")
    legend.legend(loc="center")
    fig.suptitle(f"{scenario_title(scenario)} — выборка с сидом {seed}")
    plt.tight_layout()


def _true_heldout(truth: tuple[tuple[float, float, float], ...], seed: int) -> float:
    """Held-out mean log-density of the true mixture on the same points as the winners."""

    Y = em92._draw(np.random.default_rng(10_000 + seed), truth, 5000)
    w, mu, sigma = (np.array([t[i] for t in truth]) for i in range(3))
    return em92.loglik(Y, w, mu, sigma) / len(Y)


def errors_table(records: list[dict], scenario: str) -> Markdown:
    """Medians over the 30 samples of the scenario for every variant."""

    truth = _scenario(scenario).truth
    lines = [
        "| Вариант | Вырождено (из 30) | Ошибка μ, в σ* | Ошибка σ, % | min σ / s | Потеря ℓ на новых данных | Итераций |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for v in VARIANTS:
        rs = _records(records, scenario, v)
        loss = [_true_heldout(truth, r["seed"]) - r["heldout"] for r in rs]
        lines.append(
            f"| {VARIANT_TITLES[v]} | {sum(r['degenerate'] for r in rs)} "
            f"| {np.median([r['param_error'] for r in rs]):.2f} "
            f"| {100 * (np.exp(np.median([r['sigma_bias'] for r in rs])) - 1):.0f} "
            f"| {np.median([r['min_sigma_rel'] for r in rs]):.1e} "
            f"| {np.median(loss):.3f} "
            f"| {np.median([r['iterations'] for r in rs]):.0f} |"
        )
    return Markdown("\n".join(lines))


# ----------------------------------------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------------------------------------


def overview_table(records: list[dict], metric: str = "degenerate") -> Markdown:
    """Variants by scenarios: the number of degenerate winners, or the median sigma error in percent."""

    names = [s.name for s in em92.scenarios_final()]
    lines = ["| Вариант | " + " | ".join(names) + " |", "| --- |" + " --- |" * len(names)]
    for v in VARIANTS:
        cells = []
        for sc in names:
            rs = _records(records, sc, v)
            if metric == "degenerate":
                cells.append(f"{sum(r['degenerate'] for r in rs)}")
            else:
                cells.append(f"{100 * (np.exp(np.median([r['sigma_bias'] for r in rs])) - 1):.0f}")
        lines.append(f"| {VARIANT_TITLES[v]} | " + " | ".join(cells) + " |")
    return Markdown("\n".join(lines))


def scale_table(records: list[dict]) -> Markdown:
    """Largest difference of the winners at scales 1 and 1e-5 over the samples."""

    lines = ["| Сценарий | Вариант | Наибольшая разница | Другой победитель |", "| --- | --- | --- | --- |"]
    for sc in ("atom25-k3", "narrow-k3"):
        for v in VARIANTS:
            d = em92.scale_differences(records, sc, v, 1e-5)
            finite = [x for x in d if np.isfinite(x)]
            lines.append(f"| {sc} | {VARIANT_TITLES[v]} | {max(finite):.1e} | {sum(np.isinf(d))}/{len(d)} |")
    return Markdown("\n".join(lines))
