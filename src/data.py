"""
Data loading, validation, and project-level filtering.
"""

from __future__ import annotations

import pandas as pd
from pathlib import Path

from .config import FilterConfig, FILTER, PATHS
from .logging_config import get_logger

log = get_logger("data")


def load_csv(path: Path, label: str | None = None) -> pd.DataFrame:
    """Load a CSV file and log its shape."""
    label = label or path.stem
    df = pd.read_csv(path)
    log.info("Loaded %-30s  shape=%s", label, df.shape)
    return df


def load_leaderboards(
    sep_path: Path = PATHS.sep_leaderboard,
    oct_path: Path = PATHS.oct_leaderboard,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the September and October leaderboard snapshots."""
    sep_df = load_csv(sep_path, "sep_leaderboard")
    oct_df = load_csv(oct_path, "oct_leaderboard")

    all_handles = set(sep_df["Handle"].unique()) | set(oct_df["Handle"].unique())
    log.info("Total unique handles across both snapshots: %d", len(all_handles))

    return sep_df, oct_df


def filter_projects(
    sep_df: pd.DataFrame,
    oct_df: pd.DataFrame,
    cfg: FilterConfig = FILTER,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Keep only projects whose unique-handle count in both snapshots falls
    within [min_unique_handles, max_unique_handles] and that are not in the
    exclusion list.

    Returns
    -------
    filtered_projects : DataFrame  - one row per qualifying project
    sep_filtered      : DataFrame  - September rows for those projects
    oct_filtered      : DataFrame  - October  rows for those projects
    """
    sep_counts = (
        sep_df.groupby("Project")["Handle"]
        .nunique()
        .reset_index()
        .rename(columns={"Handle": "Sep_Unique_handles"})
    )
    oct_counts = (
        oct_df.groupby("Project")["Handle"]
        .nunique()
        .reset_index()
        .rename(columns={"Handle": "Oct_Unique_handles"})
    )

    merged = sep_counts.merge(oct_counts, on="Project")

    mask = (
        (merged["Sep_Unique_handles"] >= cfg.min_unique_handles)
        & (merged["Oct_Unique_handles"] >= cfg.min_unique_handles)
        & (
            merged[["Sep_Unique_handles", "Oct_Unique_handles"]].max(axis=1)
            <= cfg.max_unique_handles
        )
        & (~merged["Project"].isin(cfg.excluded_projects))
    )
    filtered_projects = merged.loc[mask].reset_index(drop=True)
    log.info("Projects after filtering: %d", len(filtered_projects))

    project_set = set(filtered_projects["Project"])
    sep_filtered = sep_df[sep_df["Project"].isin(project_set)].copy()
    oct_filtered = oct_df[oct_df["Project"].isin(project_set)].copy()

    return filtered_projects, sep_filtered, oct_filtered


def load_inference_datasets() -> dict[str, pd.DataFrame]:
    """Load the three GSE inference CSVs, keyed by model label."""
    return {
        "grok": load_csv(PATHS.grok_inference, "grok_inference"),
        "grok_x": load_csv(PATHS.grok_inference_x, "grok_inference_x"),
        "pplx_x": load_csv(PATHS.pplx_inference_x, "pplx_inference_x"),
    }
