"""
Provider registry - maps CLI names to runner classes.
"""

from inference.providers.grok import GrokRunner
from inference.providers.gemini import GeminiRunner
from inference.providers.gpt import GPTRunner
from inference.providers.perplexity import PerplexityRunner

PROVIDERS: dict[str, type] = {
    "grok": GrokRunner,
    "gemini": GeminiRunner,
    "gpt": GPTRunner,
    "pplx": PerplexityRunner,
}
