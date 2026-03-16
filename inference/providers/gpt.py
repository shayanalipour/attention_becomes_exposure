"""
GPT-5 + web_search provider (OpenAI Responses API).
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from inference.base import BaseInferenceRunner, Strategy


class GPTRunner(BaseInferenceRunner):
    name = "gpt"

    def __init__(
        self,
        csv_path: Path,
        output_root: Path,
        strategies_path: Path | None = None,
        **kwargs,
    ):
        super().__init__(csv_path, output_root, strategies_path=strategies_path, **kwargs)
        self.model = "gpt-5-mini-2025-08-07"
        self.client: OpenAI | None = None

    def setup(self) -> None:
        load_dotenv()
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("Missing OPENAI_API_KEY")
        self.client = OpenAI()

    def build_request(self, strategy: Strategy, project: str, question: str) -> dict:
        user_text = strategy.user_prefix.format(project=project, question=question)
        return {
            "model": self.model,
            "instructions": strategy.instructions or strategy.system,
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": user_text}]},
            ],
            "tools": [{"type": "web_search"}],
            "include": ["web_search_call.action.sources"],
            "reasoning": {"effort": "low"},
            "store": False,
        }

    def call_api(self, request: dict) -> dict:
        assert self.client is not None
        resp = self.client.responses.create(**request)
        # Store answer_text on the dict so parse_response can use it
        raw = resp.model_dump()
        raw["_answer_text"] = resp.output_text or ""
        return raw

    def parse_response(self, raw: dict) -> tuple[str, str, dict]:
        answer = raw.pop("_answer_text", "")
        model = raw.get("model", self.model)
        extra = {"response_id": raw.get("id")}
        return answer, model, extra

    def extract_sources(self, raw: dict) -> list[dict]:
        out: list[dict] = []
        seen: set[str] = set()

        def _add(source: dict) -> None:
            url = (source.get("url") or "").strip()
            if not url or url in seen:
                return
            seen.add(url)
            entry: dict = {"url": url}
            if source.get("title"):
                entry["title"] = source["title"]
            if source.get("snippet"):
                entry["snippet"] = source["snippet"]
            label = source.get("source") or source.get("provider") or source.get("id")
            if label:
                entry["label"] = label
            out.append(entry)

        for s in raw.get("sources") or []:
            _add(s)

        for item in raw.get("output") or []:
            if item.get("type") == "web_search_call":
                for s in (item.get("action") or {}).get("sources") or []:
                    _add(s)

        return out
