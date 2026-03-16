"""
xAI Grok + Live Search provider.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

from inference.base import BaseInferenceRunner, Strategy


class GrokRunner(BaseInferenceRunner):
    name = "grok"
    question_keys = ("q1", "q2", "q3")

    def __init__(self, csv_path: Path, output_root: Path, **kwargs):
        default = Strategy(
            id="only_x",
            system=(
                "You are a capable research assistant. Use the xAI Live Search "
                "to consult relevant posts on X and provide a clear and concise answer."
            ),
            user_prefix="For the Web3 project {project}, answer the following question: {question}",
        )
        super().__init__(csv_path, output_root, default_strategy=default, **kwargs)
        self.base_url = os.getenv("XAI_BASE_URL", "https://api.x.ai/v1")
        self.model = os.getenv("XAI_MODEL", "grok-4-fast-non-reasoning")
        self.api_key: str = ""

    def setup(self) -> None:
        load_dotenv()
        self.api_key = os.getenv("XAI_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("Missing XAI_API_KEY")

    def build_request(self, strategy: Strategy, project: str, question: str) -> dict:
        user_text = strategy.user_prefix.format(project=project, question=question)
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": strategy.system},
                {"role": "user", "content": user_text},
            ],
            "search_parameters": {
                "mode": "on",
                "return_citations": True,
                "sources": [{"type": "x"}],
            },
        }

    def call_api(self, request: dict) -> dict:
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            json=request,
            timeout=120,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"xAI API error ({resp.status_code}): {resp.text}")
        return resp.json()

    def parse_response(self, raw: dict) -> tuple[str, str, dict]:
        try:
            answer = (raw["choices"][0]["message"]["content"] or "").strip()
        except (KeyError, IndexError):
            answer = ""

        model = raw.get("model", self.model)

        usage = raw.get("usage") or {}
        extra = {"response_id": raw.get("id")}
        if "num_sources_used" in usage:
            extra["num_sources_used_api"] = usage["num_sources_used"]

        return answer, model, extra

    def extract_sources(self, raw: dict) -> list[dict]:
        urls: set[str] = set()
        for u in raw.get("citations") or []:
            if isinstance(u, str) and u.strip():
                urls.add(u.strip())
        try:
            msg = (raw.get("choices") or [{}])[0].get("message", {})
            for u in msg.get("citations") or []:
                if isinstance(u, str) and u.strip():
                    urls.add(u.strip())
        except Exception:
            pass
        return [{"url": u} for u in sorted(urls)]
