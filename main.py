from src.logging_config import setup_logging, get_logger
from src.config import GAIN
from src.data import load_leaderboards, filter_projects, load_inference_datasets
from src.rq1_concentration import compute_jaccard, compute_kendall, merge_rq1_results
from src.rq2_exposure import (
    compute_exposure_stats,
    summarize_exposure,
    build_project_gain_stats,
    compute_ncg,
    summarize_ncg_projects,
    prepare_inference_for_ncg,
)
from src.rq3_regression import prepare_regression_data, fit_ols_clustered
from src.plotting import scatter_jaccard_vs_kendall

import pandas as pd


def main() -> None:
    setup_logging()
    log = get_logger("main")

    # ── Load & filter ────────────────────────────────────────────────────
    log.info("=" * 60)
    log.info("Loading data")
    log.info("=" * 60)

    sep_df, oct_df = load_leaderboards()
    filtered_projects, sep_filtered, oct_filtered = filter_projects(sep_df, oct_df)

    # ── RQ1: ecosystem concentration ─────────────────────────────────────
    log.info("=" * 60)
    log.info("RQ1 - concentration")
    log.info("=" * 60)

    jaccard_df = compute_jaccard(sep_filtered, oct_filtered)
    kendall_df = compute_kendall(
        sep_filtered, oct_filtered, filtered_projects["Project"]
    )
    rq1_df = merge_rq1_results(jaccard_df, kendall_df)

    scatter_jaccard_vs_kendall(rq1_df)

    # ── RQ2: GSE citation exposure ───────────────────────────────────────
    log.info("=" * 60)
    log.info("RQ2 - GSE citation exposure")
    log.info("=" * 60)

    inference_dfs = load_inference_datasets()

    # Exposure summaries
    summaries = []
    for name, df in inference_dfs.items():
        stats = compute_exposure_stats(df)
        summaries.append(summarize_exposure(stats, name))
    exposure_summary = pd.concat(summaries, ignore_index=True)
    log.info("Exposure summary:\n%s", exposure_summary.to_string(index=False))

    # NCG analysis
    proj_stats = build_project_gain_stats(oct_df, scheme=GAIN.scheme)

    ncg_models = {
        "grok": inference_dfs["grok"],
        "grok_x": inference_dfs["grok_x"],
        "pplx_x": inference_dfs["pplx_x"],
    }

    for name, raw_df in ncg_models.items():
        log.info("--- NCG: %s ---", name)
        prepared = prepare_inference_for_ncg(raw_df)
        panel, proj = compute_ncg(prepared, proj_stats, scheme=GAIN.scheme)
        summary = summarize_ncg_projects(proj)
        log.info("%s NCG summary:\n%s", name, summary.to_string(index=False))

    # ── RQ3: regression ──────────────────────────────────────────────────
    log.info("=" * 60)
    log.info("RQ3 - Factors explaining citation visibility")
    log.info("=" * 60)

    grok_x_prepared = prepare_inference_for_ncg(inference_dfs["grok_x"])
    reg_df = prepare_regression_data(grok_x_prepared, jaccard_df)
    robust_model = fit_ols_clustered(reg_df)
    print(robust_model.summary())

    log.info("Analysis complete.")


if __name__ == "__main__":
    main()
