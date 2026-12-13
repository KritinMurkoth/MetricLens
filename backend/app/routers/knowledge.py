"""Research knowledge base: status, (re)build, passage search and grounded Q&A."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from ..agent.guardrails import SYSTEM_PROMPT, clean_user_message
from ..agent.llm import LLMError, resolve_provider
from ..config import get_settings
from ..rag import pipeline
from ..schemas import KnowledgeQuery

router = APIRouter(prefix="/api/knowledge", tags=["knowledge"])

RAG_INSTRUCTIONS = (
    "Answer the research question using only the passages provided below. Cite each claim with the passage's citation "
    "in square brackets, e.g. [Schaeffer et al. (2023), p. 4]. If the passages do not answer the question, say so. "
    "This answer is about the research literature, not about the user's own experiment."
)


@router.get("/status")
def kb_status():
    return pipeline.status()


@router.post("/build")
def kb_build(force: bool = False):
    return pipeline.build_index(force=force)


@router.post("/search")
def kb_search(body: KnowledgeQuery):
    try:
        return {"query": body.query, "results": pipeline.retrieve(clean_user_message(body.query), k=body.k)}
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@router.post("/ask")
def kb_ask(body: KnowledgeQuery):
    question = clean_user_message(body.query)
    try:
        hits = pipeline.retrieve(question, k=body.k)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    info = resolve_provider()
    answer, note = None, info.note
    if info.name != "offline" and hits:
        try:
            answer = _llm_answer(info, question, hits)
        except LLMError as exc:
            note = f"{info.name} unavailable ({exc}); showing retrieved passages only."
            info = info.__class__("offline", "extractive", note)
    if answer is None:
        answer = _extractive_answer(hits)
    return {"question": question, "answer": answer, "passages": hits, "provider": info.public(), "note": note}


def _extractive_answer(hits: list[dict]) -> str:
    if not hits:
        return "No relevant passages were found in the knowledge base."
    lines = ["_Extractive answer (no LLM configured): the most relevant passages from the paper._", ""]
    for h in hits[:3]:
        text = h["text"]
        snippet = text if len(text) < 420 else text[:420].rsplit(" ", 1)[0] + "…"
        lines.append(f"- {snippet} [{h['citation']}]")
    return "\n".join(lines)


def _llm_answer(info, question: str, hits: list[dict]) -> str:
    passages = pipeline.format_passages(hits)
    user = f"{RAG_INSTRUCTIONS}\n\n{passages}\n\nQuestion: {question}"
    s = get_settings()
    if info.name == "anthropic":
        import anthropic

        try:
            client = (anthropic.Anthropic(api_key=s.anthropic_api_key, timeout=120.0) if s.anthropic_api_key
                      else anthropic.Anthropic(timeout=120.0))  # falls back to `ant auth login` credentials
        except Exception as exc:
            raise LLMError("No Anthropic credentials found.") from exc
        try:
            resp = client.beta.messages.create(
                model=info.model, max_tokens=4000, system=SYSTEM_PROMPT, messages=[{"role": "user", "content": user}],
                output_config={"effort": "low"}, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            )
        except anthropic.APIError as exc:
            raise LLMError(str(exc)[:200]) from exc
        if resp.stop_reason == "refusal":
            return "The model declined to answer this question."
        return "".join(b.text for b in resp.content if b.type == "text").strip()
    import openai

    from ..agent.llm import GEMINI_BASE_URL, GROQ_BASE_URL

    if info.name == "gemini":
        client = openai.OpenAI(api_key=s.gemini_api_key, base_url=GEMINI_BASE_URL, timeout=60.0)
        extra = {"reasoning_effort": "low", "max_tokens": 4000}  # thinking tokens count towards max_tokens
    else:
        client = openai.OpenAI(api_key=s.groq_api_key, base_url=GROQ_BASE_URL, timeout=60.0)
        extra = {"temperature": 0.2, "max_tokens": 1500}
    try:
        resp = client.chat.completions.create(model=info.model, **extra,
                                              messages=[{"role": "system", "content": SYSTEM_PROMPT},
                                                        {"role": "user", "content": user}])
    except openai.APIError as exc:
        raise LLMError(str(exc)[:200]) from exc
    if not resp.choices:
        raise LLMError("The model returned no answer.")
    return (resp.choices[0].message.content or "").strip()
