"""
RQ3 - Which factors explain higher citation visibility?

Fits an OLS model with cluster-robust standard errors.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from .logging_config import get_logger

log = get_logger("rq3")


def prepare_regression_data(
    inference_df: pd.DataFrame,
    jaccard_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge inference data with Jaccard scores, compute log-transforms,
    and mean-centre the predictors.
    """
    merged = inference_df.merge(
        jaccard_df[["project", "jaccard_all"]], on="project", how="left"
    )
    merged = merged.dropna(subset=["jaccard_all", "followers", "external_rank"])

    merged["log_followers"] = np.log1p(merged["followers"])
    merged["log_rank"] = np.log(merged["external_rank"])

    for col in ("jaccard_all", "log_followers"):
        merged[f"{col}_c"] = merged[col] - merged[col].mean()

    log.info("Regression dataset ready: %d observations", len(merged))
    return merged


def fit_ols_clustered(
    df: pd.DataFrame,
    formula: str = "log_rank ~ jaccard_all_c + log_followers_c",
    cluster_col: str = "project",
) -> object:

    model = smf.ols(formula, data=df).fit()
    robust = model.get_robustcov_results(cov_type="cluster", groups=df[cluster_col])
    log.info("OLS fitted  R²=%.4f  n=%d", robust.rsquared, robust.nobs)
    return robust
