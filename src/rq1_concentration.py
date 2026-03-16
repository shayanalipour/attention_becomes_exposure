"""
RQ1 - How concentrated is Web3's creator ecosystem?

Computes Jaccard similarity and Kendall's tau between two leaderboard
snapshots, then visualises the relationship.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr

from .logging_config import get_logger

log = get_logger("rq1")


# ── Jaccard ──────────────────────────────────────────────────────────────────


def jaccard_index(a, b) -> float:
    a, b = set(a), set(b)
    union = a | b
    return len(a & b) / len(union) if union else float("nan")


def compute_jaccard(
    sep_df: pd.DataFrame,
    oct_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute per-project Jaccard similarity between the two snapshots.

    Returns a DataFrame with columns ``[project, jaccard_all]``.
    """
    projects = sep_df["Project"].unique()
    rows: list[dict] = []

    for prj in projects:
        handles_sep = sep_df.loc[sep_df["Project"] == prj, "Handle"].tolist()
        handles_oct = oct_df.loc[oct_df["Project"] == prj, "Handle"].tolist()
        rows.append(
            {
                "project": prj,
                "jaccard_all": round(jaccard_index(handles_sep, handles_oct), 4),
            }
        )

    result = (
        pd.DataFrame(rows)
        .sort_values("jaccard_all", ascending=False)
        .reset_index(drop=True)
    )
    mean_j = result["jaccard_all"].mean(skipna=True)
    log.info("Mean Jaccard (all handles): %.4f  (n=%d projects)", mean_j, len(result))
    return result


# ── Kendall's tau ────────────────────────────────────────────────────────────


def _kendall_tau_for_project(
    sep_df: pd.DataFrame,
    oct_df: pd.DataFrame,
    project: str,
    top_n: int | None = None,
) -> float:
    """Kendall's tau between the Sep and Oct rank vectors for project."""
    s = sep_df.loc[sep_df["Project"] == project, ["Handle", "Rank"]].copy()
    o = oct_df.loc[oct_df["Project"] == project, ["Handle", "Rank"]].copy()

    for frame in (s, o):
        frame["Rank"] = pd.to_numeric(frame["Rank"], errors="coerce")
        frame.dropna(subset=["Rank"], inplace=True)

    if top_n is not None:
        s = s.nsmallest(top_n, "Rank")
        o = o.nsmallest(top_n, "Rank")

    merged = s.merge(o, on="Handle", how="inner", suffixes=("_sep", "_oct"))
    if len(merged) < 2:
        return np.nan

    tau, _ = kendalltau(merged["Rank_sep"], merged["Rank_oct"], method="auto")
    return tau


def compute_kendall(
    sep_df: pd.DataFrame,
    oct_df: pd.DataFrame,
    projects: pd.Series | list[str],
    top_n: int | None = None,
) -> pd.DataFrame:
    """
    Compute per-project Kendall's tau.

    Returns a DataFrame with columns ``[project, kendall_all]``.
    """
    rows: list[dict] = []
    for prj in projects:
        tau = _kendall_tau_for_project(sep_df, oct_df, prj, top_n=top_n)
        rows.append(
            {
                "project": prj,
                "kendall_all": round(tau, 4) if not np.isnan(tau) else np.nan,
            }
        )

    result = pd.DataFrame(rows).sort_values("kendall_all", ascending=False)
    mean_tau = result["kendall_all"].mean(skipna=True)
    log.info("Mean Kendall tau (all handles): %.4f", mean_tau)
    return result


# ── Combined dataframe ───────────────────────────────────────────────────────


def merge_rq1_results(
    jaccard_df: pd.DataFrame, kendall_df: pd.DataFrame
) -> pd.DataFrame:
    """Inner-join the Jaccard and Kendall results on project."""
    return jaccard_df.merge(kendall_df, on="project", how="inner")
