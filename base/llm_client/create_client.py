from .claude_client import ClaudeClient
from .gemini_client import GeminiClient
from .openai_client_reasoning import OpenAIClient
from .qwen_client import QwenClient


def create_llm_client(**kwargs):
    """Select the API adapter for the requested model."""
    model = kwargs.get("model", "").lower()
    if "gemini" in model:
        return GeminiClient(**kwargs)
    if "claude" in model:
        return ClaudeClient(**kwargs)
    if "gpt" in model:
        return OpenAIClient(**kwargs)
    return QwenClient(**kwargs)
