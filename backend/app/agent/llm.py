"""LLM providers for the analysis agent. Each provider runs the same tool loop over the same Toolbox.

  anthropic  Claude via the official Anthropic SDK (default model claude-opus-5-5, adaptive thinking,
             server-side refusal fallback enabled).
  gemini     Google Gemini through its OpenAI-compatible endpoint (default model gemini-3.8-flash). A free
             Google AI Studio key is enough. Gemini 3 thought signatures are passed back on every tool turn.
  groq       Groq's OpenAI-compatible chat completions API (default model openai/gpt-oss-120b).
  offline    No LLM: a deterministic analyst that picks tools by keyword and writes a templated summary.
             Used automatically when no API key is configured, so the app is fully demonstrable offline.

API keys are read from the server environment only and never sent to the browser.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from ..config import get_settings
from .guardrails import SYSTEM_PROMPT
from .tools import Toolbox

log = logging.getLogger("metriclens.llm")

DEFAULT_MODELS = {"anthropic": "claude-opus-5-5", "gemini": "gemini-3.8-flash", "groq": "openai/gpt-oss-120b",
                  "offline": "rule-based analyst"}

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
# Gemini's documented placeholder for a tool call whose thought signature was not returned.
GEMINI_SKIP_SIGNATURE = "skip_thought_signature_validator"


class LLMError(RuntimeError):
    pass


@dataclass
class ProviderInfo:
    name: str
    model: str
    note: str | None = None

    def public(self) -> dict:
        return {"provider": self.name, "model": self.model, "note": self.note}


def resolve_provider() -> ProviderInfo:
    s = get_settings()
    wanted = s.llm_provider
    keys = {"anthropic": s.anthropic_api_key, "gemini": s.gemini_api_key, "groq": s.groq_api_key}
    if wanted == "offline":
        return ProviderInfo("offline", DEFAULT_MODELS["offline"])
    if wanted in keys:
        # Anthropic without a key: the SDK finds credentials itself (e.g. from `ant auth login`);
        # if it cannot, the call raises and the agent falls back to the offline analyst.
        if keys[wanted] or wanted == "anthropic":
            return ProviderInfo(wanted, s.llm_model or DEFAULT_MODELS[wanted])
        return ProviderInfo("offline", DEFAULT_MODELS["offline"],
                            note=f"LLM_PROVIDER={wanted} but no API key is set; using the offline analyst.")
    for name in ("anthropic", "gemini", "groq"):
        if keys[name]:
            return ProviderInfo(name, s.llm_model or DEFAULT_MODELS[name])
    return ProviderInfo("offline", DEFAULT_MODELS["offline"], note="No LLM API key configured; using the offline analyst.")


def run_llm(info: ProviderInfo, toolbox: Toolbox, history: list[dict], user_message: str, mode: str) -> str:
    if info.name == "anthropic":
        return _run_anthropic(info, toolbox, history, user_message)
    if info.name == "gemini":
        return _run_gemini(info, toolbox, history, user_message)
    if info.name == "groq":
        return _run_groq(info, toolbox, history, user_message)
    from .offline import run_offline

    return run_offline(toolbox, user_message, mode)


# ------------------------------------------------------------------------------------------ Anthropic
def _run_anthropic(info: ProviderInfo, toolbox: Toolbox, history: list[dict], user_message: str) -> str:
    import anthropic

    s = get_settings()
    try:
        client = (anthropic.Anthropic(api_key=s.anthropic_api_key, timeout=180.0) if s.anthropic_api_key
                  else anthropic.Anthropic(timeout=180.0))
    except Exception as exc:  # no key and no signed-in profile
        raise LLMError("No Anthropic credentials found (set ANTHROPIC_API_KEY or run `ant auth login`).") from exc
    tools = [{"name": t["name"], "description": t["description"], "input_schema": t["input_schema"]} for t in toolbox.specs]
    messages: list = [*history, {"role": "user", "content": user_message}]
    for step in range(s.agent_max_steps + 1):
        final_step = step == s.agent_max_steps
        try:
            resp = client.beta.messages.create(
                model=info.model,
                max_tokens=16000,
                system=SYSTEM_PROMPT,
                tools=tools,
                tool_choice={"type": "none"} if final_step else {"type": "auto"},
                messages=messages,
                output_config={"effort": s.llm_effort},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except anthropic.AuthenticationError as exc:
            raise LLMError("The Anthropic API key was rejected.") from exc
        except anthropic.RateLimitError as exc:
            raise LLMError("Anthropic rate limit reached; try again shortly.") from exc
        except anthropic.BadRequestError as exc:
            raise LLMError(f"Anthropic rejected the request: {exc.message}") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"Anthropic API error ({exc.status_code}).") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError("Could not reach the Anthropic API.") from exc

        if resp.stop_reason == "refusal":
            return "The model declined to answer this request."
        # Pass the full content back unchanged (thinking blocks must be preserved across tool turns).
        messages.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason == "tool_use":
            results = []
            for block in resp.content:
                if block.type == "tool_use":
                    out = toolbox.run(block.name, block.input)
                    results.append({"type": "tool_result", "tool_use_id": block.id,
                                    "content": json.dumps(out, ensure_ascii=False), "is_error": "error" in out})
            messages.append({"role": "user", "content": results})
            continue
        text = "".join(b.text for b in resp.content if b.type == "text").strip()
        if resp.stop_reason == "max_tokens":
            text += "\n\n_(Response truncated at the token limit.)_"
        return text or "The model returned no text."
    return "The analysis did not finish within the tool-call limit."


# ------------------------------------------------------------------------------------------ OpenAI-compatible
def _gemini_schema(schema):
    """Gemini's function declarations accept a subset of JSON Schema: drop the keywords it rejects."""
    if isinstance(schema, dict):
        return {k: _gemini_schema(v) for k, v in schema.items() if k not in ("additionalProperties", "$schema")}
    if isinstance(schema, list):
        return [_gemini_schema(v) for v in schema]
    return schema


def _run_gemini(info: ProviderInfo, toolbox: Toolbox, history: list[dict], user_message: str) -> str:
    s = get_settings()
    effort = s.llm_effort if s.llm_effort in ("minimal", "low", "medium", "high") else "medium"
    return _run_openai_compatible(
        info, toolbox, history, user_message, label="Gemini", api_key=s.gemini_api_key, base_url=GEMINI_BASE_URL,
        # Gemini 3 is tuned for its default temperature; thinking tokens count towards max_tokens.
        create_kwargs={"reasoning_effort": effort, "max_tokens": 16000},
        schema=_gemini_schema, keep_thought_signatures=True,
    )


def _run_groq(info: ProviderInfo, toolbox: Toolbox, history: list[dict], user_message: str) -> str:
    s = get_settings()
    return _run_openai_compatible(info, toolbox, history, user_message, label="Groq", api_key=s.groq_api_key,
                                  base_url=GROQ_BASE_URL, create_kwargs={"temperature": 0.2, "max_tokens": 4096})


def _run_openai_compatible(info: ProviderInfo, toolbox: Toolbox, history: list[dict], user_message: str, *,
                           label: str, api_key: str, base_url: str, create_kwargs: dict,
                           schema=lambda x: x, keep_thought_signatures: bool = False) -> str:
    import openai

    s = get_settings()
    client = openai.OpenAI(api_key=api_key, base_url=base_url, timeout=120.0)
    tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                               "parameters": schema(t["input_schema"])}} for t in toolbox.specs]
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}, *history, {"role": "user", "content": user_message}]
    for step in range(s.agent_max_steps + 1):
        final_step = step == s.agent_max_steps
        try:
            resp = client.chat.completions.create(
                model=info.model, messages=messages, tools=tools,
                tool_choice="none" if final_step else "auto", **create_kwargs,
            )
        except openai.AuthenticationError as exc:
            raise LLMError(f"The {label} API key was rejected.") from exc
        except openai.RateLimitError as exc:
            raise LLMError(f"{label} rate limit reached; try again shortly.") from exc
        except openai.APIStatusError as exc:
            raise LLMError(f"{label} API error ({exc.status_code}): {str(exc)[:200]}") from exc
        except openai.APIConnectionError as exc:
            raise LLMError(f"Could not reach the {label} API.") from exc
        if not resp.choices:
            raise LLMError(f"{label} returned no answer (the request may have been blocked).")
        msg = resp.choices[0].message
        if msg.tool_calls:
            calls = [tc.model_dump(exclude_none=True) for tc in msg.tool_calls]
            if keep_thought_signatures:
                # Gemini 3 rejects the next turn unless each tool call carries back the thought signature it
                # was sent with (extra_content.google.thought_signature). The SDK keeps that field; if the
                # first call has none, Gemini's documented placeholder keeps the history valid.
                first = calls[0].setdefault("extra_content", {}).setdefault("google", {})
                first.setdefault("thought_signature", GEMINI_SKIP_SIGNATURE)
            messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": calls})
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = None
                out = toolbox.run(tc.function.name, args) if isinstance(args, dict) else {"error": "Arguments were not valid JSON."}
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(out, ensure_ascii=False)})
            continue
        return (msg.content or "").strip() or "The model returned no text."
    return "The analysis did not finish within the tool-call limit."
