"""
CLI entry point for batch inference.

Usage:
    python -m inference.run --provider grok
    python -m inference.run --provider pplx --strategies data/prompts_pplx.json
    python -m inference.run --provider gemini --strategies data/prompts.json
    python -m inference.run --provider gpt  --strategies data/prompts_gpt.json
    python -m inference.run --provider all
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.logging_config import setup_logging, get_logger
from inference.providers import PROVIDERS

log = get_logger("inference.cli")

DEFAULT_STRATEGIES: dict[str, str] = {
    "pplx": "data/prompts_pplx.json",
    "gemini": "data/prompts.json",
    "gpt": "data/prompts_gpt.json",
}

DEFAULT_OUTPUT_ROOTS: dict[str, str] = {
    "grok": "data/inference/grok/only_x",
    "gemini": "data/inference/gemini",
    "gpt": "data/inference/gpt5",
    "pplx": "data/inference/pplx",
}


def build_runner(name: str, csv_path: Path, strategies: Path | None):
    cls = PROVIDERS[name]
    output_root = Path(DEFAULT_OUTPUT_ROOTS.get(name, f"data/inference/{name}"))
    strat_path = strategies or (
        Path(DEFAULT_STRATEGIES[name]) if name in DEFAULT_STRATEGIES else None
    )

    kwargs: dict = {"csv_path": csv_path, "output_root": output_root}
    if strat_path:
        kwargs["strategies_path"] = strat_path
    return cls(**kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run batch LLM inference")
    parser.add_argument(
        "--provider",
        required=True,
        choices=[*PROVIDERS.keys(), "all"],
        help="Which provider to run (or 'all')",
    )
    parser.add_argument(
        "--csv",
        default="data/project_queries.csv",
        help="Path to the queries CSV",
    )
    parser.add_argument(
        "--strategies",
        default=None,
        help="Path to strategies JSON (uses provider default if omitted)",
    )
    args = parser.parse_args()

    setup_logging()
    csv_path = Path(args.csv)
    strat_path = Path(args.strategies) if args.strategies else None

    providers = list(PROVIDERS.keys()) if args.provider == "all" else [args.provider]

    for name in providers:
        log.info("Starting provider: %s", name)
        runner = build_runner(name, csv_path, strat_path)
        runner.run()
        log.info("Finished provider: %s", name)


if __name__ == "__main__":
    main()
