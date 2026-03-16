"""
Base inference runner.

Every provider-specific runner inherits from ``BaseInferenceRunner`` and only
overrides the three methods that actually vary between APIs:

    build_request    construct the HTTP payload / client call
    parse_response   pull answer text + raw dict from the response
    extract_sources  normalise citations
"""

from __future__ import annotations

import csv
import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tqdm import tqdm

from src.logging_config import get_logger

log = get_logger("inference")


# ── Shared helpers ───────────────────────────────────────────────────────────


def slugify(text: str) -> str:
    s = re.sub(r"[^\w\-]+", "_", text.strip().lower())
    return re.sub(r"_+", "_", s).strip("_") or "item"


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json(obj: Any, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# ── Data classes ─────────────────────────────────────────────────────────────


@dataclass
class Strategy:
    """A prompting strategy loaded from a JSON config file."""

    id: str
    system: str = ""
    instructions: str = ""
    user_prefix: str = ""
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> "Strategy":
        return cls(
            id=d["id"],
            system=d.get("system", ""),
            instructions=d.get("instructions", ""),
            user_prefix=d.get("user_prefix", ""),
            extra={
                k: v
                for k, v in d.items()
                if k not in ("id", "system", "instructions", "user_prefix")
            },
        )


@dataclass
class InferenceResult:
    """Normalised output written to disk for every (project, question) pair."""

    strategy: str
    project: str
    question_key: str
    question: str
    model: str
    answer: str
    sources: list[dict]
    num_sources_used: int
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        base = {
            "strategy": self.strategy,
            "project": self.project,
            "question_key": self.question_key,
            "question": self.question,
            "model": self.model,
            "answer": self.answer,
            "sources": self.sources,
            "num_sources_used": self.num_sources_used,
        }
        base.update(self.extra)
        return base


# ── Abstract base runner ─────────────────────────────────────────────────────


class BaseInferenceRunner(ABC):
    """
    Template for provider-specific inference runners.

    Subclasses must implement:
        setup()            one-time init (API client, auth, …)
        build_request()    return whatever ``call_api`` needs
        call_api()         actually hit the API; return raw response dict
        parse_response()   extract answer text from the raw dict
        extract_sources()  normalise sources into a list of dicts
    """

    name: str = "base"
    question_keys: tuple[str, ...] = ("q1", "q2")

    def __init__(
        self,
        csv_path: Path,
        output_root: Path,
        strategies_path: Path | None = None,
        default_strategy: Strategy | None = None,
    ):
        self.csv_path = csv_path
        self.output_root = output_root
        self.strategies_path = strategies_path
        self.default_strategy = default_strategy

    # ── Lifecycle hooks ─────────────────────────────

    @abstractmethod
    def setup(self) -> None:
        """Validate env vars, create API clients, etc."""

    @abstractmethod
    def build_request(self, strategy: Strategy, project: str, question: str) -> Any:
        """Return the payload / kwargs for ``call_api``."""

    @abstractmethod
    def call_api(self, request: Any) -> dict:
        """Execute the API call and return the raw JSON response dict."""

    @abstractmethod
    def parse_response(self, raw: dict) -> tuple[str, str, dict]:
        """
        Return ``(answer_text, model_name, extra_fields_dict)``
        from the raw API response.
        """

    @abstractmethod
    def extract_sources(self, raw: dict) -> list[dict]:
        """Return a deduplicated list of ``{url, …}``."""

    # ── Shared orchestration ─────────────────────────────────────────────

    def _load_strategies(self) -> list[Strategy]:
        if self.strategies_path and self.strategies_path.exists():
            raw = load_json(self.strategies_path)
            return [Strategy.from_dict(s) for s in raw]
        if self.default_strategy:
            return [self.default_strategy]
        raise FileNotFoundError(
            f"No strategies file at {self.strategies_path} and no default_strategy set"
        )

    def run(self) -> None:
        """Execute the full inference loop."""
        self.setup()

        rows = load_csv_rows(self.csv_path)
        strategies = self._load_strategies()
        total = len(rows) * len(self.question_keys)

        for strat in strategies:
            out_dir = self.output_root / strat.id if strat.id else self.output_root
            out_dir.mkdir(parents=True, exist_ok=True)

            log.info("[%s] Strategy '%s'  →  %s", self.name, strat.id, out_dir)

            with tqdm(total=total, unit="q", desc=f"{self.name}/{strat.id}") as pbar:
                for row in rows:
                    project = (row.get("project") or "").strip()
                    proj_slug = slugify(project) if project else "unknown"

                    for q_key in self.question_keys:
                        question = (row.get(q_key) or "").strip()
                        out_path = out_dir / f"{proj_slug}_{q_key}.json"

                        if not project or not question:
                            pbar.update(1)
                            continue

                        if out_path.exists():
                            pbar.set_postfix(status="skip", proj=proj_slug, q=q_key)
                            pbar.update(1)
                            continue

                        request = self.build_request(strat, project, question)
                        raw = self.call_api(request)

                        answer, model, extra = self.parse_response(raw)
                        sources = self.extract_sources(raw)

                        result = InferenceResult(
                            strategy=strat.id,
                            project=project,
                            question_key=q_key,
                            question=question,
                            model=model,
                            answer=answer,
                            sources=sources,
                            num_sources_used=len(sources),
                            extra=extra,
                        )

                        save_json(result.to_dict(), out_path)
                        pbar.set_postfix(status="ok", proj=proj_slug, q=q_key)
                        pbar.update(1)

            log.info("[%s] Done: %s", self.name, strat.id)
