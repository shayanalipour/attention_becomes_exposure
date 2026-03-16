from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr

from .config import PlotConfig, PLOT
from .logging_config import get_logger

log = get_logger("plot")


def scatter_jaccard_vs_kendall(
    df: pd.DataFrame,
    x_col: str = "jaccard_all",
    y_col: str = "kendall_all",
    title: str = "",
    save_path: Path | None = None,
    cfg: PlotConfig = PLOT,
) -> None:
    """
    Scatter plot of Jaccard similarity vs Kendall's tau with Pearson r
    annotation.
    """
    plot_df = df.dropna(subset=[x_col, y_col]).copy()
    if plot_df.empty:
        log.warning("No data to plot for '%s'", title)
        return

    # Pearson correlation
    x_vals, y_vals = plot_df[x_col].values, plot_df[y_col].values
    if len(plot_df) >= 3 and np.unique(x_vals).size > 1 and np.unique(y_vals).size > 1:
        r, _ = pearsonr(x_vals, y_vals)
        corr_txt = f"Pearson r = {r:.2f}"
    else:
        corr_txt = "Pearson r = n/a"

    sns.set_context(cfg.context)
    sns.set_style(cfg.style)

    fig, ax = plt.subplots(figsize=cfg.figsize)
    sns.scatterplot(
        data=plot_df,
        x=x_col,
        y=y_col,
        legend=False,
        ax=ax,
        alpha=cfg.marker_alpha,
        edgecolor=None,
        s=cfg.marker_size,
    )

    ax.set_xlabel("Jaccard similarity", fontsize=cfg.label_fontsize)
    ax.set_ylabel("Kendall's tau", fontsize=cfg.label_fontsize)
    if title:
        ax.set_title(title)

    # Axis padding
    for vals, setter in [(x_vals, ax.set_xlim), (y_vals, ax.set_ylim)]:
        lo, hi = vals.min(), vals.max()
        pad = 0.05 * (hi - lo if hi > lo else 1.0)
        setter(lo - pad, hi + pad)

    ax.tick_params(axis="both", labelsize=cfg.tick_fontsize)
    ax.text(
        0.02,
        0.98,
        corr_txt,
        transform=ax.transAxes,
        va="top",
        fontsize=cfg.annotation_fontsize,
    )
    ax.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        log.info("Scatter plot saved to %s", save_path)

    plt.show()
