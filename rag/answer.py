"""Feature 7: write the answer. Claude sees only the retrieved chunks and must cite them as [n].

Without an API key the app still works: it shows the best-matching manual passage with its citation.
"""
import re

from . import config
from .retrieve import best_score, passes_gate

IDK = "I don't know. The loaded manuals don't cover that."

SYSTEM = """You answer questions about cars using ONLY the owner's manual excerpts provided.
Rules:
- Use only facts stated in the excerpts. Never use outside knowledge.
- After each sentence that uses an excerpt, cite it as [n] with the excerpt's number.
- If the excerpts don't contain the answer, reply exactly: I don't know. The loaded manuals don't cover that.
- Be brief: 1 to 4 sentences, plain language, include exact values (oil grade, pressure, capacity) when given."""


def _sources_block(hits):
    return "\n\n".join(f"[{i}] ({h.citation}; section: {h.metadata.get('section') or 'n/a'})\n{h.text}"
                       for i, h in enumerate(hits, 1))


def _extractive(question, hits):
    """No LLM: pick the 3 sentences from the top passage that share the most words with the question."""
    qwords = {w for w in re.findall(r"[a-z0-9]+", question.lower()) if len(w) > 2}
    sents = list(dict.fromkeys(re.split(r"(?<=[.!?])\s+", hits[0].text)))  # unique, in order
    best = sorted(sents, key=lambda s: -len(qwords & set(re.findall(r"[a-z0-9]+", s.lower()))))[:3]
    keep = [s for s in sents if s in best]
    return " ".join(keep) + " [1]"


def _claude(question, hits):
    import anthropic
    client = anthropic.Anthropic()
    resp = client.beta.messages.create(
        model=config.CLAUDE_MODEL,
        max_tokens=2000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",                 # if the model declines, the API retries on a fallback model
        output_config={"effort": "low"},     # short grounded answers don't need deep thinking
        system=SYSTEM,
        messages=[{"role": "user", "content": f"Manual excerpts:\n\n{_sources_block(hits)}\n\nQuestion: {question}"}],
    )
    if resp.stop_reason == "refusal":
        return None
    return "".join(b.text for b in resp.content if b.type == "text").strip()


def not_in_library(make) -> dict:
    """The question names a car we have no manual for: refuse before searching other cars' manuals."""
    text = f"I don't know. There's no {make.title() if len(make) > 3 else make.upper()} manual in the library."
    return {"text": text, "mode": "refused-unlisted-car", "cited": [], "hits": [], "gate_score": 0.0}


def out_of_scope_answer(why) -> dict:
    """The question asks for something no owner's manual covers: refuse before searching."""
    text = f"I don't know. Owner's manuals don't cover {why} questions."
    return {"text": text, "mode": "refused-out-of-scope", "cited": [], "hits": [], "gate_score": 0.0}


def answer(question, hits, embedder_name, use_llm=True, query_text=None) -> dict:
    """Returns {text, mode, cited: [Hit], hits, gate_score}."""
    top = best_score(hits)
    if not passes_gate(hits, embedder_name):
        return {"text": IDK, "mode": "refused", "cited": [], "hits": hits, "gate_score": top}
    text, mode = None, "extractive"
    if use_llm:
        try:
            text = _claude(question, hits)
            mode = "claude"
        except Exception as e:  # no key, no network, rate limit: fall back rather than crash the demo
            print(f"[answer] Claude unavailable ({type(e).__name__}: {e}); using extractive mode")
    if not text:
        text, mode = _extractive(query_text or question, hits), "extractive"
    if text.startswith("I don't know"):
        return {"text": IDK, "mode": "refused-by-llm", "cited": [], "hits": hits, "gate_score": top}
    nums = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 0 < int(n) <= len(hits)})
    return {"text": text, "mode": mode, "cited": [(n, hits[n - 1]) for n in nums], "hits": hits, "gate_score": top}
