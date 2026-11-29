"""Fit all models, compute feature effects and store scores, curves and plots.

Usage::

    uv run python scripts/run_experiment.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from iml_feature_effects import (
    EffectRange,
    PartialDependence,
    Roughness,
    evaluate,
    get_models,
    load_german_credit,
    load_heart_failure,
    load_parole_violators,
)

RESULTS = Path("results")
SEED = 0

# Alpha range of the "fit" models per dataset, picked by hand from results/model_selection.png.
# Smaller alphas overfit, larger ones underfit.
FIT_RANGES = {
    "parole": (6, 25),
    "heart_failure": (6, 16),
    "german_credit": (20, 35),
}


def fit_groups(dataset: str, models: pd.Series) -> pd.Series:
    """Label every model as overfit, fit or underfit using ``FIT_RANGES``."""
    low, high = FIT_RANGES[dataset]
    alpha = models.str.removeprefix("mlp_alpha_").astype(float)
    return pd.Series(np.select([alpha < low, alpha > high], ["overfit", "underfit"], "fit"), index=models.index)


def plot_curves(curves: pd.DataFrame, dataset: str, path: Path) -> None:
    """One row per feature, one column per fit group, one line per model."""
    data = curves[curves["dataset"] == dataset]
    features = data["feature"].unique()
    models = data["model"].unique()
    colors = dict(zip(models, plt.cm.viridis(np.linspace(0, 1, len(models))), strict=True))
    group_of = fit_groups(dataset, data["model"])
    fig, axes = plt.subplots(
        len(features), 3, figsize=(11, 3 * len(features)), sharex="row", sharey="row", squeeze=False
    )
    for row, feature in zip(axes, features, strict=True):
        for ax, group in zip(row, ["underfit", "fit", "overfit"], strict=True):
            subset = data[(data["feature"] == feature) & (group_of == group)]
            for model, curve in subset.groupby("model", sort=False):
                ax.plot(curve["value"], curve["effect"], color=colors[model], label=model.removeprefix("mlp_"))
            ax.set_title(group)
            ax.set_xlabel(feature)
        row[0].set_ylabel("centered partial dependence")
    handles = {
        label: line for ax in axes[0] for line, label in zip(*ax.get_legend_handles_labels(), strict=True)
    }
    labels = sorted(handles, key=lambda label: float(label.removeprefix("alpha_")))
    fig.legend([handles[s] for s in labels], labels, loc="center left", bbox_to_anchor=(1, 0.5), fontsize=8)
    fig.suptitle(dataset)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_properties(scores: pd.DataFrame, path: Path) -> None:
    """Effect range and roughness against alpha: one column per dataset, one line per feature.

    The shaded band marks the "fit" models, left of it they overfit and right of it they underfit.
    """
    datasets = scores["dataset"].unique()
    measures = ["effect_range", "roughness"]
    fig, axes = plt.subplots(len(measures), len(datasets), figsize=(4 * len(datasets), 6), sharex=True, squeeze=False)
    for column, dataset in enumerate(datasets):
        data = scores[scores["dataset"] == dataset]
        alpha = data["model"].str.removeprefix("mlp_alpha_").astype(float)
        fit = alpha[fit_groups(dataset, data["model"]) == "fit"]
        for row, measure in enumerate(measures):
            ax = axes[row][column]
            for feature, group in data.groupby("feature", sort=False):
                ax.plot(alpha[group.index], group[measure], marker=".", label=feature)
            ax.axvspan(fit.min(), fit.max(), color="grey", alpha=0.2)
            ax.set_xscale("log")
        axes[0][column].set_title(dataset)
        axes[0][column].legend(fontsize=7)
        axes[-1][column].set_xlabel("alpha")
    for row, measure in enumerate(measures):
        axes[row][0].set_ylabel(measure.replace("_", " "))
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    datasets = [
        (load_parole_violators(), ["age", "time.served", "max.sentence"]),
        (load_heart_failure(), ["ejection_fraction", "serum_creatinine", "age"]),
        (load_german_credit(), ["duration", "credit_amount", "age"]),
    ]
    models = get_models(seed=SEED)

    scores, curves = zip(
        *[
            evaluate(
                datasets=[(ds, features)],
                models=models,
                effect=PartialDependence(),
                properties=[EffectRange(), Roughness()],
                seed=SEED,
            )
            for ds, features in tqdm(datasets, desc="datasets")
        ],
        strict=True,
    )
    scores = pd.concat(scores, ignore_index=True)
    curves = pd.concat(curves, ignore_index=True)

    RESULTS.mkdir(parents=True, exist_ok=True)
    scores.to_csv(RESULTS / "scores.csv", index=False)
    curves.to_csv(RESULTS / "curves.csv", index=False)
    for dataset in curves["dataset"].unique():
        plot_curves(curves, dataset, RESULTS / f"effects_{dataset}.png")
    plot_properties(scores, RESULTS / "properties.png")
    print(scores.to_string(index=False))


if __name__ == "__main__":
    main()
