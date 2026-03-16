"""
Gemini 2.5 Flash + Google Search grounding provider.
"""

from __future__ import annotations

import os
from pathlib import Path

import requests
from dotenv import load_dotenv

from inference.base import BaseInferenceRunner, Strategy


class GeminiRunner(BaseInferenceRunner):
    name = "gemini"

    def __init__(
        self,
        csv_path: Path,
        output_root: Path,
        strategies_path: Path | None = None,
        **kwargs,
    ):
        super().__init__(csv_path, output_root, strategies_path=strategies_path, **kwargs)
        self.model = "gemini-2.5-flash"
        self.api_key: str = ""

    def setup(self) -> None:
        load_dotenv()
        self.api_key = os.getenv("GEMINI_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("Missing GEMINI_API_KEY")

    @property
    def _url(self) -> str:
        return (
            f"https://generativelanguage.googleapis.com/v1beta/"
            f"models/{self.model}:generateContent"
        )

    def build_request(self, strategy: Strategy, project: str, question: str) -> dict:
        user_text = strategy.user_prefix.format(project=project, question=question)
        return {
            "contents": [{"role": "user", "parts": [{"text": user_text}]}],
            "tools": [{"google_search": {}}],
        }

    def call_api(self, request: dict) -> dict:
        resp = requests.post(
            self._url,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key,
            },
            json=request,
            timeout=120,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Gemini API error ({resp.status_code}): {resp.text}")
        return resp.json()

    def parse_response(self, raw: dict) -> tuple[str, str, dict]:
        answer = ""
        try:
            parts = (raw.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
            for p in parts:
                t = (p.get("text") or "").strip()
                if t:
                    answer = t
                    break
        except Exception:
            pass

        model_version = raw.get("modelVersion", self.model)

        # search queries issued by Gemini
        search_queries: list[str] = []
        try:
            gm = (raw.get("candidates") or [{}])[0].get("groundingMetadata") or {}
            search_queries = [q for q in (gm.get("webSearchQueries") or []) if isinstance(q, str)]
        except Exception:
            pass

        extra = {
            "model_version": model_version,
            "search_queries": search_queries,
            "grounding_metadata": (raw.get("candidates") or [{}])[0].get("groundingMetadata"),
        }
        return answer, self.model, extra

    def extract_sources(self, raw: dict) -> list[dict]:
        out: list[dict] = []
        seen: set[str] = set()

        for cand in raw.get("candidates") or []:
            gm = cand.get("groundingMetadata") or cand.get("grounding_metadata") or {}
            for chunk in gm.get("groundingChunks") or gm.get("grounding_chunks") or []:
                web = chunk.get("web") or {}
                url = (web.get("uri") or web.get("url") or "").strip()
                title = (web.get("title") or chunk.get("title") or "").strip()
                if url and url not in seen:
                    seen.add(url)
                    out.append({"url": url, "title": title or None})

        return out
