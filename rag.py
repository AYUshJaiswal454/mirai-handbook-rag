"""RAG answer generation with strict PDF grounding and [not found] handling."""

from __future__ import annotations

import time

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel

import config
from retriever import retrieve

SYSTEM_PROMPT = """You are the Mirai School of Technology Handbook Advisor. Answer student questions using ONLY the CONTEXT excerpts from the official handbook PDF.
RULES:
1. Use only facts explicitly written in CONTEXT. Never use outside knowledge. Never guess, infer or invent numbers, fees, passwords, names or rules.
2. If CONTEXT does not explicitly contain the specific information the question asks for, return found=false and answer="[not found]". A related but different fact (a different fee, facility or policy) does NOT answer the question.
3. If found, answer directly and completely in 1–3 sentences: give the exact numbers, thresholds, deadlines, responsible authority and consequences as written, including any exception or condition attached to the same rule. If the student gives their own figures, apply the rule to those figures explicitly.
4. source_chunk_ids = only the chunk_ids you actually used.
Return JSON only."""

_RETRY_DELAYS = (5, 10, 20, 40)
_CLIENT: genai.Client | None = None


class RAGAnswer(BaseModel):
    """Structured JSON response schema returned by Gemini."""

    found: bool
    answer: str
    source_chunk_ids: list[str]


def _get_client() -> genai.Client:
    """Lazily initialize the Google GenAI client (standard or Vertex AI express mode)."""
    global _CLIENT
    if _CLIENT is None:
        if config.USE_VERTEXAI:
            _CLIENT = genai.Client(vertexai=True, api_key=config.GEMINI_API_KEY)
        else:
            _CLIENT = genai.Client(api_key=config.GEMINI_API_KEY)
    return _CLIENT


def _format_context(chunks: list[dict]) -> str:
    """Format retrieved chunks into the prompt CONTEXT block."""
    blocks = []
    for chunk in chunks:
        blocks.append(
            f"[chunk_id: {chunk['id']} | page: {chunk['page']} | section: {chunk['section']}]\n"
            f"{chunk['text']}"
        )
    return "\n\n".join(blocks)


def _call_gemini_with_retry(user_message: str) -> RAGAnswer:
    """Call Gemini with structured JSON output and retry on transient status codes."""
    client = _get_client()
    gen_config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        temperature=config.TEMPERATURE,
        response_mime_type="application/json",
        response_schema=RAGAnswer,
    )

    last_exc: Exception | None = None
    for attempt in range(len(_RETRY_DELAYS) + 1):
        try:
            response = client.models.generate_content(
                model=config.GEMINI_MODEL,
                contents=user_message,
                config=gen_config,
            )
            if response.parsed is not None and isinstance(response.parsed, RAGAnswer):
                return response.parsed
            return RAGAnswer.model_validate_json(response.text)
        except genai_errors.APIError as exc:
            code = getattr(exc, "code", None)
            if code == 404:
                raise RuntimeError(
                    f"Gemini model '{config.GEMINI_MODEL}' returned 404 NOT_FOUND. "
                    "Update GEMINI_MODEL in .env to a supported model."
                ) from exc
            if code in (429, 500, 503) and attempt < len(_RETRY_DELAYS):
                delay = _RETRY_DELAYS[attempt]
                time.sleep(delay)
                last_exc = exc
                continue
            raise
        except Exception as exc:
            msg = str(exc)
            if "404" in msg and "NOT_FOUND" in msg:
                raise RuntimeError(
                    f"Gemini model '{config.GEMINI_MODEL}' returned 404 NOT_FOUND. "
                    "Update GEMINI_MODEL in .env to a supported model."
                ) from exc
            if any(code in msg for code in ("429", "500", "503")) and attempt < len(_RETRY_DELAYS):
                time.sleep(_RETRY_DELAYS[attempt])
                last_exc = exc
                continue
            raise

    assert last_exc is not None
    raise last_exc


def answer_with_debug(question: str) -> tuple[dict, list[dict]]:
    """Run RAG for a question and return (two_key_result_dict, retrieved_chunks)."""
    if not question or not question.strip():
        return {"answer": "[not found]", "sources": []}, []

    chunks = retrieve(question, top_k=config.FINAL_K)
    if not chunks:
        return {"answer": "[not found]", "sources": []}, []

    context = _format_context(chunks)
    user_message = f"CONTEXT:\n{context}\n\nQUESTION: {question}"
    parsed = _call_gemini_with_retry(user_message)

    ans_text = (parsed.answer or "").strip()
    if not parsed.found or "not found" in ans_text.lower() or not ans_text:
        return {"answer": "[not found]", "sources": []}, chunks

    chunk_by_id = {c["id"]: c for c in chunks}
    valid_ids = [cid for cid in parsed.source_chunk_ids if cid in chunk_by_id]
    if not valid_ids:
        valid_ids = [chunks[0]["id"]]

    sources: list[str] = []
    for cid in valid_ids:
        label = f"Page {chunk_by_id[cid]['page']}"
        if label not in sources:
            sources.append(label)

    return {"answer": ans_text, "sources": sources}, chunks


def answer(question: str) -> dict:
    """Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}"""
    result, _ = answer_with_debug(question)
    return result
