"""Provider-neutral LLM interface. The agent only talks to this, so swapping Gemini for
another provider is one new file.

Neutral message shapes (also what is stored in the `messages` table):
    {"role": "user", "text": str}
    {"role": "assistant", "text": str, "tool_calls": [{"id", "name", "args"}], "raw": str | None}
    {"role": "tool", "results": [{"id", "name", "response": dict}]}
`raw` is the provider's own serialized turn, replayed verbatim inside a single agent turn
(Gemini needs its thought signatures back to continue a tool-calling chain).
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMError(Exception):
    pass


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict  # JSON Schema (object)


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    raw: Any = None


class LLMProvider(ABC):
    model: str

    @abstractmethod
    def chat(
        self, system: str, messages: list[dict], tools: list[ToolSpec], allow_tools: bool = True
    ) -> LLMResponse:
        """allow_tools=False keeps the declarations (history may contain calls) but forbids new calls."""

    @abstractmethod
    def structured(self, system: str, prompt: str, schema: type[T]) -> T:
        """One call whose output is validated against `schema` (raises LLMError if it can't be)."""


def get_llm() -> LLMProvider:
    from app.config import get_settings
    from app.llm.gemini import GeminiProvider

    s = get_settings()
    if not s.gemini_api_key:
        raise LLMError("GEMINI_API_KEY is not set (free key: https://aistudio.google.com/apikey)")
    fallbacks = [m.strip() for m in s.llm_fallback_models.split(",") if m.strip()]
    return GeminiProvider(api_key=s.gemini_api_key, model=s.llm_model, fallbacks=fallbacks)
