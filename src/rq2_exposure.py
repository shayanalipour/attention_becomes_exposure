"""
RQ2 - To what extent do GSEs cite these creators, and does external
prominence increase citation exposure?

Computes exposure statistics, Normalized Cumulative Gain (NCG), and
bootstrap confidence intervals.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import GainConfig, GAIN
from .logging_config import get_logger

log = get_logger("rq2")


# ── Gain function ────────────────────────────────────────────────────────────


def gain_from_rank(rank: float, scheme: str = "graded") -> float:
    """Map an external rank to a non-negative relevance gain."""
    if pd.isna(rank):
        return 0.0
    rank = float(rank)

    if scheme == "graded":
        if rank <= 10:
            return 3.0
        if rank <= 50:
            return 2.0
        if rank <= 100:
            return 1.0
        return 0.0

    raise ValueError(f"Unknown gain scheme: {scheme}")


# ── Exposure statistics ──────────────────────────────────────────────────────


def compute_exposure_stats(inference_df: pd.DataFrame) -> pd.DataFrame:
    """
    Per-project summary of how many cited sources map to known handles and
    leaderboard entries.
    """
    rows: list[dict] = []
    for prj, sub in inference_df.groupby("project"):
        sub = sub.drop_duplicates(subset=["source_url"])
        total = len(sub)
        if total == 0:
            continue

        found = int(sub["handle_found"].sum())
        in_lb = int(sub["in_leaderboard"].sum())

        rows.append(
            {
                "project": prj,
                "total_sources": total,
                "found_handles": found,
                "pct_found_handles": round(found / total * 100, 2),
                "sources_in_leaderboard": in_lb,
                "pct_in_leaderboard": round(in_lb / total * 100, 2),
            }
        )

    result = pd.DataFrame(rows)
    log.info("Exposure stats computed for %d projects", len(result))
    return result


def summarize_exposure(stats_df: pd.DataFrame, model_name: str) -> pd.DataFrame:
    """Aggregate exposure stats across all projects for a single model."""
    total = stats_df["total_sources"].sum()
    found = stats_df["found_handles"].sum()
    in_lb = stats_df["sources_in_leaderboard"].sum()

    return pd.DataFrame(
        {
            "model": [model_name],
            "total_sources": [total],
            "total_found_handles": [found],
            "pct_found_handles": [round(found / total * 100, 2)],
            "total_in_leaderboard": [in_lb],
            "pct_in_leaderboard": [round(in_lb / total * 100, 2)],
        }
    )


# ── Project gain statistics ──────────────────────────────────────────────────


def build_project_gain_stats(
    oct_df: pd.DataFrame, scheme: str = "graded"
) -> pd.DataFrame:
    """
    Compute per-project mean / max gain from the candidate pool defined by
    the October leaderboard.
    """
    rows: list[dict] = []
    for prj, grp in oct_df.groupby("Project"):
        N = int(grp["Rank"].max())
        gains = [gain_from_rank(r, scheme) for r in range(1, N + 1)]
        rows.append(
            {
                "project": prj,
                "N": N,
                "mean_gain": float(np.mean(gains)) if N > 0 else 0.0,
                "max_gain": float(gain_from_rank(1, scheme)),
            }
        )
    return pd.DataFrame(rows)


# ── Normalized Cumulative Gain ───────────────────────────────────────────────


def compute_ncg(
    inference_df: pd.DataFrame,
    proj_stats: pd.DataFrame,
    scheme: str = "graded",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute Normalized Cumulative Gain per project-question panel.

    Returns
    -------
    panel_df   - one row per (project, question_key) panel
    project_df - project-level averages
    """
    stats = proj_stats.set_index("project")[["mean_gain", "max_gain"]]
    df = inference_df.copy()

    df["gain"] = df["external_rank"].apply(lambda r: gain_from_rank(r, scheme))

    panel = df.groupby(["project", "question_key"], as_index=False).agg(
        obs_sum_gain=("gain", "sum"),
        m=("gain", "size"),
    )
    panel = panel.join(stats, on="project", how="left").dropna(
        subset=["mean_gain", "max_gain"]
    )

    panel["ideal_sum"] = panel["m"] * panel["max_gain"]
    panel["NCG_obs"] = np.where(
        panel["ideal_sum"] > 0, panel["obs_sum_gain"] / panel["ideal_sum"], np.nan
    )
    panel["NCG_rand"] = np.where(
        panel["max_gain"] > 0, panel["mean_gain"] / panel["max_gain"], np.nan
    )
    panel["delta"] = panel["NCG_obs"] - panel["NCG_rand"]
    panel["delta_pp"] = panel["delta"] * 100.0

    project_df = panel.groupby("project", as_index=False).agg(
        NCG_obs=("NCG_obs", "mean"),
        NCG_rand=("NCG_rand", "mean"),
        delta=("delta", "mean"),
        delta_pp=("delta_pp", "mean"),
        panels=("question_key", "nunique"),
    )

    log.info(
        "NCG computed: %d panels across %d projects",
        len(panel),
        project_df["project"].nunique(),
    )
    return panel, project_df


# ── Bootstrap CI ─────────────────────────────────────────────────────────────


def bootstrap_ci(
    values: np.ndarray | pd.Series,
    B: int = 1_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) via non-parametric bootstrap."""
    rng = np.random.default_rng(seed)
    x = pd.Series(values).dropna().to_numpy()
    if x.size == 0:
        return np.nan, np.nan, np.nan

    n = x.size
    boot_means = np.array([x[rng.integers(0, n, n)].mean() for _ in range(B)])
    lo, hi = np.quantile(boot_means, [alpha / 2, 1 - alpha / 2])
    return float(x.mean()), float(lo), float(hi)


def summarize_ncg_projects(
    proj_df: pd.DataFrame,
    cfg: GainConfig = GAIN,
) -> pd.DataFrame:
    """Bootstrap CIs across projects for the delta (observed - random)."""
    mean, lo, hi = bootstrap_ci(
        proj_df["delta"], B=cfg.bootstrap_iterations, alpha=cfg.alpha_ci, seed=cfg.seed
    )
    mean_pp, lo_pp, hi_pp = bootstrap_ci(
        proj_df["delta_pp"],
        B=cfg.bootstrap_iterations,
        alpha=cfg.alpha_ci,
        seed=cfg.seed,
    )

    summary = pd.DataFrame(
        [
            {
                "projects": int(proj_df["project"].nunique()),
                "mean_delta": round(mean, 4),
                "ci_low": round(lo, 4),
                "ci_high": round(hi, 4),
                "mean_delta_pp": round(mean_pp, 2),
                "ci_low_pp": round(lo_pp, 2),
                "ci_high_pp": round(hi_pp, 2),
            }
        ]
    )
    log.info(
        "NCG summary  Δ=%.4f  [%.4f, %.4f]  (%d projects)",
        mean,
        lo,
        hi,
        summary["projects"].iloc[0],
    )
    return summary


def prepare_inference_for_ncg(df: pd.DataFrame) -> pd.DataFrame:
    """Filter to leaderboard entries and rename the rank column."""
    out = df[df["in_leaderboard"] == True].copy()
    if "rank" in out.columns:
        out = out.rename(columns={"rank": "external_rank"})
    return out
