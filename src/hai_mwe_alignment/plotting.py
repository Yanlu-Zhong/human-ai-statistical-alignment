from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METRIC_ORDER = ["frequency", "dispersion", "forward", "backward"]
GROUP_ORDER = ["Human", "ChatGPT", "LLaMA", "DeepSeek"]


def plot_alignment_bars(metrics: pd.DataFrame, out_dir: str | Path) -> None:
    """Write bar plots for correlation, quartile match, and mean absolute error."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_data = metrics.copy()
    plot_data["metric"] = pd.Categorical(plot_data["metric"], categories=METRIC_ORDER, ordered=True)
    plot_data["rater_group"] = pd.Categorical(plot_data["rater_group"], categories=GROUP_ORDER, ordered=True)
    for stat, ylabel, fname in [
        ("pearson_r", "Pearson correlation with corpus statistics", "correlation_by_group_metric.png"),
        ("quartile_match_rate", "Quartile match rate", "quartile_match_by_group_metric.png"),
        ("mean_abs_standardized_error", "Mean absolute standardized error", "mae_by_group_metric.png"),
    ]:
        pivot = plot_data.pivot(index="metric", columns="rater_group", values=stat).reindex(index=METRIC_ORDER, columns=GROUP_ORDER)
        ax = pivot.plot(kind="bar", figsize=(10, 5))
        ax.set_xlabel("Statistical dimension")
        ax.set_ylabel(ylabel)
        ax.legend(title="Rater group", bbox_to_anchor=(1.02, 1), loc="upper left")
        plt.tight_layout()
        plt.savefig(out_dir / fname, dpi=180)
        plt.close()


def plot_hexbin_alignment(data: pd.DataFrame, out_dir: str | Path) -> None:
    """Write hexbin corpus-rating alignment plots for each metric."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for metric in METRIC_ORDER:
        fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharex=True, sharey=True)
        for ax, group in zip(axes, GROUP_ORDER):
            g = data[data["proficiency_label"] == group]
            x = pd.to_numeric(g[f"{metric}_corpus_z"], errors="coerce")
            y = pd.to_numeric(g[f"{metric}_z"], errors="coerce")
            mask = x.notna() & y.notna()
            if mask.sum() > 0:
                ax.hexbin(x[mask], y[mask], gridsize=25, mincnt=1)
                try:
                    coef = np.polyfit(x[mask], y[mask], 1)
                    xs = np.linspace(x[mask].min(), x[mask].max(), 100)
                    ax.plot(xs, coef[0] * xs + coef[1], linewidth=1)
                except Exception:
                    pass
            ax.set_title(group)
            ax.set_xlabel("Corpus z-score")
            if ax is axes[0]:
                ax.set_ylabel("Rating z-score")
        fig.suptitle(f"{metric.title()} alignment: corpus statistics vs. ratings")
        plt.tight_layout()
        plt.savefig(out_dir / f"hexbin_{metric}_alignment.png", dpi=180)
        plt.close()
