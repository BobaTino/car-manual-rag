"""One entry point for answering a question, shared by the app, the CLI and the evaluation.

question -> vehicle check -> scope check -> retrieve (filtered, re-ranked top-k) -> gate -> answer (Claude or extractive)
"""
from .answer import answer, not_in_library, out_of_scope_answer
from .retrieve import out_of_scope, retrieve, search_text, unlisted_vehicle


def ask(question, collection, embedder, catalog, vehicle_ids=None, use_llm=True, k=None) -> dict:
    """Returns the answer dict from answer.answer() plus 'detected' (manual ids found in the question)."""
    make = unlisted_vehicle(question, catalog)
    if make:
        out = not_in_library(make)
        out["detected"] = []
        return out
    why = out_of_scope(question)
    if why:
        out = out_of_scope_answer(why)
        out["detected"] = []
        return out
    hits, detected = retrieve(question, collection, embedder, catalog, vehicle_ids=vehicle_ids, k=k)
    out = answer(question, hits, embedder.name, use_llm=use_llm, query_text=search_text(question, catalog))
    out["detected"] = detected
    return out
