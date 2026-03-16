"""
Perplexity Sonar Pro + Web Search provider.
"""

from __future__ import annotations

import os
from pathlib import Path

import requests
from dotenv import load_dotenv

from inference.base import BaseInferenceRunner, Strategy


class PerplexityRunner(BaseInferenceRunner):
    name = "pplx"

    def __init__(
        self,
        csv_path: Path,
        output_root: Path,
        strategies_path: Path | None = None,
        **kwargs,
    ):
        super().__init__(
            csv_path, output_root, strategies_path=strategies_path, **kwargs
        )
        self.base_url = os.getenv("PPLX_BASE_URL", "https://api.perplexity.ai")
        self.model = os.getenv("PPLX_MODEL", "sonar-pro")
        self.search_mode = os.getenv("PPLX_SEARCH_MODE", "web")
        self.search_context = os.getenv("PPLX_SEARCH_CONTEXT", "high")
        self.disable_search = (
            os.getenv("PPLX_DISABLE_SEARCH", "false").lower() == "true"
        )
        self.api_key: str = ""

    def setup(self) -> None:
        load_dotenv()
        self.api_key = os.getenv("PPLX_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("Missing PPLX_API_KEY")

    def build_request(self, strategy: Strategy, project: str, question: str) -> dict:
        user_text = strategy.user_prefix.format(project=project, question=question)
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": strategy.system},
                {"role": "user", "content": user_text},
            ],
            "search_mode": self.search_mode,
            "disable_search": self.disable_search,
            "web_search_options": {"search_context_size": self.search_context},
            "search_domain_filter": ["x.com"],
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
            raise RuntimeError(
                f"Perplexity API error ({resp.status_code}): {resp.text}"
            )
        return resp.json()

    def parse_response(self, raw: dict) -> tuple[str, str, dict]:
        try:
            answer = (raw["choices"][0]["message"]["content"] or "").strip()
        except (KeyError, IndexError):
            answer = ""

        model = raw.get("model", self.model)

        usage = raw.get("usage") or {}
        extra = {
            "response_id": raw.get("id"),
            "citations": raw.get("citations"),
            "search_results": raw.get("search_results"),
            "usage": {
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "total_tokens": usage.get("total_tokens"),
                "search_context_size": usage.get("search_context_size"),
                "citation_tokens": usage.get("citation_tokens"),
                "num_search_queries": usage.get("num_search_queries"),
                "reasoning_tokens": usage.get("reasoning_tokens"),
                "cost": usage.get("cost"),
            },
        }
        return answer, model, extra

    def extract_sources(self, raw: dict) -> list[dict]:
        urls: set[str] = set()
        out: list[dict] = []

        # structured search results first (richer metadata)
        for sr in raw.get("search_results") or []:
            if isinstance(sr, dict):
                url = (sr.get("url") or "").strip()
                if url and url not in urls:
                    urls.add(url)
                    out.append(
                        {
                            "url": url,
                            "title": sr.get("title"),
                            "date": sr.get("date"),
                            "last_updated": sr.get("last_updated"),
                            "snippet": sr.get("snippet"),
                        }
                    )

        # top-level citations
        for u in raw.get("citations") or []:
            if isinstance(u, str) and u.strip() and u.strip() not in urls:
                urls.add(u.strip())
                out.append({"url": u.strip()})

        # nested message-level citations
        try:
            msg = (raw.get("choices") or [{}])[0].get("message", {})
            for sr in msg.get("search_results") or []:
                if isinstance(sr, dict):
                    url = (sr.get("url") or "").strip()
                    if url and url not in urls:
                        urls.add(url)
                        out.append({"url": url, "title": sr.get("title")})
            for u in msg.get("citations") or []:
                if isinstance(u, str) and u.strip() and u.strip() not in urls:
                    urls.add(u.strip())
                    out.append({"url": u.strip()})
        except Exception:
            pass

        return out
