from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class DataPaths:
    """File paths for input datasets."""

    sep_leaderboard: Path = Path("data/leaderboards_curated_20250928.csv")
    oct_leaderboard: Path = Path("data/leaderboards_curated_20251018.csv")
    grok_inference: Path = Path("data/grok_inference.csv")
    grok_inference_x: Path = Path("data/grok_inference_x.csv")
    pplx_inference_x: Path = Path("data/pplx_inference_x.csv")


@dataclass(frozen=True)
class FilterConfig:
    """Thresholds for the project-filtering step (RQ1)."""

    min_unique_handles: int = 80
    max_unique_handles: int = 100
    excluded_projects: tuple[str, ...] = ("Kaito",)


@dataclass(frozen=True)
class GainConfig:
    """Parameters for the Normalized Cumulative Gain analysis (RQ2)."""

    scheme: str = "graded"
    bootstrap_iterations: int = 1_000
    alpha_ci: float = 0.05
    seed: int = 0


@dataclass(frozen=True)
class PlotConfig:
    """Shared matplotlib / seaborn styling defaults."""

    figsize: tuple[int, int] = (7, 6)
    marker_size: int = 150
    marker_alpha: float = 0.9
    label_fontsize: int = 18
    tick_fontsize: int = 16
    annotation_fontsize: int = 14
    context: str = "talk"
    style: str = "whitegrid"


PATHS = DataPaths()
FILTER = FilterConfig()
GAIN = GainConfig()
PLOT = PlotConfig()
