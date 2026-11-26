"""Check that GEMINI_API_KEY works, list the Flash models it can use, and run one tool call.

    uv run python -m scripts.check_llm
"""
from google import genai

from app.agent.tools import TOOL_SPECS
from app.config import get_settings
from app.llm.base import get_llm


def main() -> None:
    s = get_settings()
    if not s.gemini_api_key:
        raise SystemExit("GEMINI_API_KEY is empty. Create a free key at https://aistudio.google.com/apikey and put it in .env")
    client = genai.Client(api_key=s.gemini_api_key)
    flash = sorted(m.name.removeprefix("models/") for m in client.models.list() if "flash" in m.name)
    print("Flash models on this key:", ", ".join(flash))
    if s.llm_model not in flash:
        print(f"!! LLM_MODEL={s.llm_model} is not in that list; set LLM_MODEL in .env to one of them.")
    llm = get_llm()
    r = llm.chat(
        "You help students find jobs. Use tools.",
        [{"role": "user", "text": "Find remote backend internships"}],
        TOOL_SPECS,
    )
    print("tool calls:", [(c.name, c.args) for c in r.tool_calls], "| text:", r.text[:120])
    print(f"tokens in/out: {r.input_tokens}/{r.output_tokens}  ->  LLM OK, served by {llm.model}")


if __name__ == "__main__":
    main()
