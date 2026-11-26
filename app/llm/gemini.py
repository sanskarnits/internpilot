"""Gemini (Google AI Studio free tier) implementation of LLMProvider."""
import json
import logging
import time
import uuid

from google import genai
from google.genai import errors, types
from pydantic import ValidationError

from app.llm.base import LLMError, LLMProvider, LLMResponse, T, ToolCall, ToolSpec

log = logging.getLogger(__name__)
RETRYABLE = {429, 500, 502, 503, 504}


def inline_refs(schema: dict) -> dict:
    """Replace {"$ref": "#/$defs/X"} with the definition itself and drop $defs/titles,
    so nested Pydantic models work with any JSON-Schema subset the API supports."""
    defs = schema.get("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(defs[node["$ref"].split("/")[-1]])
            return {k: walk(v) for k, v in node.items() if k not in ("$defs", "title")}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(schema)


class GeminiProvider(LLMProvider):
    def __init__(self, api_key: str, model: str, fallbacks: list[str] | None = None,
                 retries_per_model: int = 1, timeout_s: int = 45):
        self.client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=timeout_s * 1000))
        self.models = [model] + [m for m in (fallbacks or []) if m != model]
        self.model = model  # the model that served the most recent request
        self.retries_per_model = retries_per_model

    # ---- plumbing -------------------------------------------------------------------
    def _generate(self, contents, config: types.GenerateContentConfig):
        """Try each model in order. Free-tier quotas and "high demand" 503s are per model,
        so moving to the next model is usually faster than waiting on the same one."""
        last: errors.APIError | None = None
        for model in self.models:
            for attempt in range(self.retries_per_model + 1):
                try:
                    resp = self.client.models.generate_content(model=model, contents=contents, config=config)
                    self.model = model
                    return resp
                except errors.APIError as e:
                    last = e
                    if e.code not in RETRYABLE:
                        raise LLMError(f"LLM request failed ({e.code}): {e.message}") from e
                    log.warning("gemini %s on %s (attempt %d)", e.code, model, attempt + 1)
                    if attempt < self.retries_per_model:
                        time.sleep(2.0 * (attempt + 1))
        if last is not None and last.code == 429:
            raise LLMError("The free LLM quota is used up for now. Try again in a minute.") from last
        raise LLMError("The LLM is overloaded right now. Please try again shortly.") from last

    @staticmethod
    def _to_contents(messages: list[dict]) -> list[types.Content]:
        out: list[types.Content] = []
        for m in messages:
            role = m["role"]
            if role == "user":
                out.append(types.Content(role="user", parts=[types.Part(text=m["text"])]))
            elif role == "assistant":
                if m.get("raw"):
                    out.append(types.Content.model_validate_json(m["raw"]))
                    continue
                parts = [types.Part(text=m["text"])] if m.get("text") else []
                parts += [
                    types.Part(function_call=types.FunctionCall(id=c["id"], name=c["name"], args=c["args"]))
                    for c in m.get("tool_calls") or []
                ]
                if parts:
                    out.append(types.Content(role="model", parts=parts))
            elif role == "tool":
                out.append(
                    types.Content(
                        role="user",
                        parts=[
                            types.Part(
                                function_response=types.FunctionResponse(
                                    id=r["id"], name=r["name"], response=r["response"]
                                )
                            )
                            for r in m["results"]
                        ],
                    )
                )
        return out

    @staticmethod
    def _usage(resp) -> tuple[int, int]:
        u = resp.usage_metadata
        if u is None:
            return 0, 0
        out = (u.candidates_token_count or 0) + (u.thoughts_token_count or 0)
        return u.prompt_token_count or 0, out

    # ---- API --------------------------------------------------------------------------
    def chat(
        self, system: str, messages: list[dict], tools: list[ToolSpec], allow_tools: bool = True
    ) -> LLMResponse:
        config = types.GenerateContentConfig(
            system_instruction=system,
            tools=[
                types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(
                            name=t.name, description=t.description, parameters_json_schema=t.parameters
                        )
                        for t in tools
                    ]
                )
            ]
            if tools
            else None,
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode="AUTO" if allow_tools else "NONE")
            )
            if tools
            else None,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        resp = self._generate(self._to_contents(messages), config)
        if not resp.candidates or resp.candidates[0].content is None:
            reason = resp.candidates[0].finish_reason if resp.candidates else "no candidates"
            raise LLMError(f"Empty response from the model ({reason})")
        content = resp.candidates[0].content
        parts = content.parts or []
        text = "".join(p.text for p in parts if p.text and not p.thought)
        calls = [
            ToolCall(
                id=p.function_call.id or f"call_{uuid.uuid4().hex[:8]}",
                name=p.function_call.name,
                args=dict(p.function_call.args or {}),
            )
            for p in parts
            if p.function_call
        ]
        tin, tout = self._usage(resp)
        if not text and not calls:
            raise LLMError(f"Empty response from the model ({resp.candidates[0].finish_reason})")
        return LLMResponse(
            text=text,
            tool_calls=calls,
            input_tokens=tin,
            output_tokens=tout,
            raw=content.model_dump_json(exclude_none=True),
        )

    def structured(self, system: str, prompt: str, schema: type[T]) -> T:
        config = types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_json_schema=inline_refs(schema.model_json_schema()),
        )
        resp = self._generate(prompt, config)
        raw = resp.text or ""
        try:
            return schema.model_validate_json(raw)
        except ValidationError:
            # One repair attempt: some outputs wrap JSON in prose or code fences.
            start, end = raw.find("{"), raw.rfind("}")
            try:
                return schema.model_validate(json.loads(raw[start : end + 1]))
            except (ValueError, ValidationError) as e:
                raise LLMError(f"Model output did not match {schema.__name__}") from e
