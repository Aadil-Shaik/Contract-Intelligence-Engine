"""
qa.py
=====
RAG question answering over a single contract.
- Hybrid retrieval (BM25 + semantic + RRF) to find relevant chunks
- Graph-guided retrieval: if question mentions a known clause, seed with that clause's char range
- Passes top-5 chunks to Qwen2.5-72B via OpenRouter
- Returns answer + source citation (chunk index + char range)
"""

from dataclasses import dataclass, field
from typing import Optional

from app.config import (
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    PRIMARY_MODEL,
    CLOUDRUN_QWEN_URL,
    CLOUDRUN_QWEN_KEY,
    CLAUSE_NAMES,
    RETRIEVAL_TOP_K,
)
from app.ingestion import hybrid_retrieve, get_chunks_for_contract, Chunk


# ──────────────────────────────────────────────────────────────────────────────
# Data classes
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class QASource:
    chunk_index: int
    char_start:  int
    char_end:    int
    text:        str          # the chunk text shown as source


@dataclass
class QAResult:
    question:    str
    answer:      str
    sources:     list[QASource] = field(default_factory=list)
    contract_id: str = ""


# ──────────────────────────────────────────────────────────────────────────────
# Graph-guided retrieval seed
# ──────────────────────────────────────────────────────────────────────────────

def _detect_clause_in_question(question: str) -> Optional[str]:
    """
    If the question mentions a known clause type, return it.
    Used to seed retrieval with the cached clause char range.
    """
    q_lower = question.lower()
    # Map keywords to clause names
    keyword_map = {
        "governing law":               "Governing Law",
        "jurisdiction":                "Governing Law",
        "termination":                 "Termination For Convenience",
        "terminate":                   "Termination For Convenience",
        "exit":                        "Termination For Convenience",
        "liability cap":               "Cap On Liability",
        "cap on liability":            "Cap On Liability",
        "liability limit":             "Cap On Liability",
        "uncapped":                    "Uncapped Liability",
        "unlimited liability":         "Uncapped Liability",
        "non-compete":                 "Non-Compete",
        "non compete":                 "Non-Compete",
        "compete":                     "Non-Compete",
        "ip ownership":                "Ip Ownership Assignment",
        "intellectual property":       "Ip Ownership Assignment",
        "audit":                       "Audit Rights",
        "renewal":                     "Renewal Term",
        "auto-renew":                  "Renewal Term",
        "revenue sharing":             "Revenue/Profit Sharing",
        "profit sharing":              "Revenue/Profit Sharing",
        "anti-assignment":             "Anti-Assignment",
        "assignment":                  "Anti-Assignment",
        "change of control":           "Change Of Control",
        "acquisition":                 "Change Of Control",
        "merger":                      "Change Of Control",
        "insurance":                   "Insurance",
    }
    for keyword, clause_name in keyword_map.items():
        if keyword in q_lower:
            return clause_name
    return None


def _graph_guided_chunks(
    question: str,
    contract_id: str,
    cached_clauses: Optional[list] = None,
) -> list[Chunk]:
    """
    If question mentions a known clause and we have cached extraction results,
    return the chunks that overlap with that clause's char range.
    """
    if not cached_clauses:
        return []

    clause_name = _detect_clause_in_question(question)
    if not clause_name:
        return []

    # Find the clause result
    clause_result = next(
        (c for c in cached_clauses if c.clause_type == clause_name and c.present),
        None,
    )
    if not clause_result or clause_result.char_start is None:
        return []

    # Get all chunks for this contract and find those overlapping the char range
    all_chunks = get_chunks_for_contract(contract_id)
    seeded = [
        c for c in all_chunks
        if c.char_start <= clause_result.char_end
        and c.char_end >= clause_result.char_start
    ]
    return seeded[:2]  # at most 2 seeded chunks


# ──────────────────────────────────────────────────────────────────────────────
# LLM client
# ──────────────────────────────────────────────────────────────────────────────

def _get_sync_client():
    from openai import OpenAI
    if OPENROUTER_API_KEY:
        return OpenAI(base_url=OPENROUTER_BASE_URL, api_key=OPENROUTER_API_KEY, timeout=60.0), PRIMARY_MODEL
    if CLOUDRUN_QWEN_URL:
        return OpenAI(base_url=CLOUDRUN_QWEN_URL, api_key=CLOUDRUN_QWEN_KEY or "dummy", timeout=60.0), "qwen2.5:13b"
    raise RuntimeError(
        "No LLM configured. Set OPENROUTER_API_KEY or CLOUDRUN_QWEN_URL in .env"
    )


# ──────────────────────────────────────────────────────────────────────────────
# QA
# ──────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are a senior contract attorney answering questions about a specific commercial contract. "
    "Answer based ONLY on the contract excerpts provided. "
    "If the answer is not in the excerpts, say so clearly — do not hallucinate. "
    "Be precise and cite the relevant contract language directly."
)


def ask_question_sync(
    question: str,
    contract_id: str,
    cached_clauses: Optional[list] = None,
    status_callback=None,
) -> tuple["QAResult", dict]:
    """
    Answer a natural language question about a contract using RAG.
    Fully synchronous — safe to call directly from Streamlit.

    Returns (QAResult, timing) where timing = {
        "retrieval_s": float,
        "graph_guided_s": float,
        "llm_s": float,
        "total_s": float,
        "chunks_retrieved": int,
    }
    """
    import time

    def _update(msg: str):
        if status_callback:
            status_callback(msg)

    t_start = time.perf_counter()

    # --- Hybrid retrieval ---
    _update("Hybrid BM25 + semantic retrieval...")
    t0 = time.perf_counter()
    retrieved = hybrid_retrieve(question, contract_id, top_k=RETRIEVAL_TOP_K)
    t_retrieval = time.perf_counter() - t0

    # --- Graph-guided seeding ---
    _update("Graph-guided clause seeding...")
    t0 = time.perf_counter()
    seeded = _graph_guided_chunks(question, contract_id, cached_clauses)
    t_graph = time.perf_counter() - t0

    seen_ids = {c.chunk_id for c in seeded}
    merged   = list(seeded)
    for c in retrieved:
        if c.chunk_id not in seen_ids:
            merged.append(c)
            seen_ids.add(c.chunk_id)
    top_chunks = merged[:RETRIEVAL_TOP_K]

    if not top_chunks:
        timing = {"retrieval_s": t_retrieval, "graph_guided_s": t_graph,
                  "llm_s": 0.0, "total_s": time.perf_counter() - t_start, "chunks_retrieved": 0}
        return QAResult(
            question=question,
            answer="Could not retrieve relevant contract sections. The contract may not be indexed.",
            contract_id=contract_id,
        ), timing

    # --- Build prompt ---
    context = "\n\n---\n\n".join(
        f"[Chunk {c.chunk_index} | chars {c.char_start}-{c.char_end}]\n{c.text}"
        for c in top_chunks
    )
    user_prompt = (
        f"Contract excerpts:\n\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Answer based only on the excerpts above. "
        f"Quote the relevant contract language in your answer."
    )

    # --- LLM call (sync) ---
    _update(f"Sending {len(top_chunks)} chunks to Qwen2.5-72B...")
    t0 = time.perf_counter()
    client, model = _get_sync_client()
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_prompt},
        ],
        temperature=0.0,
        max_tokens=500,
    )
    t_llm = time.perf_counter() - t0

    answer = response.choices[0].message.content.strip()

    sources = [
        QASource(
            chunk_index=c.chunk_index,
            char_start=c.char_start,
            char_end=c.char_end,
            text=c.text,
        )
        for c in top_chunks
    ]

    timing = {
        "retrieval_s":    round(t_retrieval, 2),
        "graph_guided_s": round(t_graph, 2),
        "llm_s":          round(t_llm, 2),
        "total_s":        round(time.perf_counter() - t_start, 2),
        "chunks_retrieved": len(top_chunks),
    }

    return QAResult(
        question=question,
        answer=answer,
        sources=sources,
        contract_id=contract_id,
    ), timing


# Keep async version for any future non-Streamlit use
async def answer_question(
    question: str,
    contract_id: str,
    cached_clauses: Optional[list] = None,
) -> QAResult:
    """Async wrapper — delegates to sync implementation."""
    result, _ = ask_question_sync(question, contract_id, cached_clauses)
    return result


# ──────────────────────────────────────────────────────────────────────────────
# Suggested questions (shown in UI as one-click starters)
# ──────────────────────────────────────────────────────────────────────────────

SUGGESTED_QUESTIONS = [
    "What jurisdiction governs this contract?",
    "Can either party terminate this agreement without cause?",
    "What is the maximum liability either party can face?",
    "Who owns the intellectual property created under this contract?",
    "Does this contract automatically renew? What is the notice period?",
    "What are the indemnification obligations?",
    "Are there any restrictions on competing business activities?",
    "What happens to this contract if one party is acquired?",
]
