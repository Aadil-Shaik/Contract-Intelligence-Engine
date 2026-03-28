"""
extraction.py
=============
Async clause extraction using Qwen2.5-72B via OpenRouter.
- ClauseResult Pydantic model (with explanation field)
- Few-shot prompts with verbatim-copy instruction
- Caches results to cache/{contract_id}_clauses.json
- Fallback: CloudRun Qwen 13B if OpenRouter unavailable
"""

import asyncio
import json
import re
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from app.config import (
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    PRIMARY_MODEL,
    CLOUDRUN_QWEN_URL,
    CLOUDRUN_QWEN_KEY,
    CLAUSE_CATEGORIES,
    CLAUSE_NAMES,
    CACHE_DIR,
    RETRIEVAL_TOP_K,
)
from app.ingestion import hybrid_retrieve


# ──────────────────────────────────────────────────────────────────────────────
# Pydantic schema
# ──────────────────────────────────────────────────────────────────────────────

class ClauseResult(BaseModel):
    clause_type:    str
    present:        bool
    extracted_text: Optional[str] = Field(
        None,
        description="Verbatim quote from the contract. Null if clause is absent.",
    )
    char_start:     Optional[int] = Field(
        None,
        description="Approximate character offset of the extracted text in the contract.",
    )
    char_end:       Optional[int] = Field(
        None,
        description="Approximate end character offset.",
    )
    confidence:     str = Field(
        "medium",
        description="Extraction confidence: high | medium | low",
    )
    explanation:    str = Field(
        "",
        description=(
            "One sentence: what this clause does and what it means for the signing party. "
            "Example: 'The non-compete restricts the licensee from any competing business "
            "in the same market for 2 years post-termination, creating significant post-contract risk.'"
        ),
    )
    source_chunk_index: Optional[int] = None


# ──────────────────────────────────────────────────────────────────────────────
# LLM client helpers
# ──────────────────────────────────────────────────────────────────────────────

def _get_openai_client(base_url: str, api_key: str):
    """Return an openai.AsyncOpenAI client pointed at the given base URL."""
    from openai import AsyncOpenAI
    return AsyncOpenAI(base_url=base_url, api_key=api_key or "dummy", timeout=60.0)


def _primary_client():
    if not OPENROUTER_API_KEY:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. "
            "Add it to your .env file to use clause extraction."
        )
    return _get_openai_client(OPENROUTER_BASE_URL, OPENROUTER_API_KEY)


def _fallback_client():
    if not CLOUDRUN_QWEN_URL:
        raise RuntimeError(
            "CLOUDRUN_QWEN_URL is not set. "
            "Add it to .env to use the CloudRun fallback model."
        )
    return _get_openai_client(CLOUDRUN_QWEN_URL, CLOUDRUN_QWEN_KEY or "dummy")


# ──────────────────────────────────────────────────────────────────────────────
# Prompt construction
# ──────────────────────────────────────────────────────────────────────────────

FEW_SHOT_EXAMPLES = """
EXAMPLE 1 — Clause present:
Contract excerpt: "This Agreement shall be governed by and construed in accordance with the laws of the State of California, without regard to its conflict of law provisions."

Output:
{
  "present": true,
  "extracted_text": "This Agreement shall be governed by and construed in accordance with the laws of the State of California, without regard to its conflict of law provisions.",
  "confidence": "high",
  "explanation": "The governing law clause establishes California as the legal jurisdiction, meaning any disputes will be interpreted under California law — important for predicting litigation outcomes and enforceability."
}

EXAMPLE 2 — Clause absent:
Contract excerpt: "The parties agree to maintain confidentiality of all proprietary information. Either party may terminate this Agreement with thirty days notice."

Output:
{
  "present": false,
  "extracted_text": null,
  "confidence": "high",
  "explanation": "No cap on liability clause was found in the reviewed portions of this contract, leaving both parties exposed to unlimited financial damages."
}
""".strip()


def _build_extraction_prompt(
    clause_name: str,
    clause_def: str,
    context_chunks: list,
) -> tuple[str, str]:
    """Return (system_prompt, user_prompt) for a single clause extraction."""

    context_text = "\n\n---\n\n".join(
        f"[Chunk {c.chunk_index} | chars {c.char_start}-{c.char_end}]\n{c.text}"
        for c in context_chunks
    )

    system = (
        "You are a senior contract attorney specializing in commercial contract review. "
        "Your job is to identify specific clause types in contract text and extract the exact verbatim language.\n\n"
        "CRITICAL RULES:\n"
        "1. Extract the EXACT verbatim text from the contract — do NOT paraphrase, summarize, or rephrase.\n"
        "2. If the clause is present, extracted_text must be a direct quote from the contract.\n"
        "3. If you are not certain the clause is present, set present=false.\n"
        "4. Confidence: 'high' = clause clearly present/absent, 'medium' = likely, 'low' = uncertain.\n"
        "5. Explanation: one sentence describing what this specific clause does and its risk implication for the signing party."
    )

    user = (
        f"## Clause to find: {clause_name}\n"
        f"## Definition: {clause_def}\n\n"
        f"## Contract excerpts (top-5 most relevant):\n\n{context_text}\n\n"
        f"## Few-shot examples:\n{FEW_SHOT_EXAMPLES}\n\n"
        f"## Task:\n"
        f"Based on the contract excerpts above, determine if a '{clause_name}' clause is present.\n"
        f"Return a JSON object with keys: present (bool), extracted_text (str or null), "
        f"confidence (high/medium/low), explanation (one sentence).\n"
        f"Return ONLY valid JSON, no markdown fences, no extra text."
    )

    return system, user


# ──────────────────────────────────────────────────────────────────────────────
# Single clause extraction
# ──────────────────────────────────────────────────────────────────────────────

async def _extract_single_clause(
    clause_name: str,
    contract_id: str,
    client,
    model: str,
) -> ClauseResult:
    """Extract one clause for one contract. Returns ClauseResult."""
    clause_info = CLAUSE_CATEGORIES[clause_name]
    chunks = hybrid_retrieve(clause_name + ": " + clause_info["definition"], contract_id, top_k=RETRIEVAL_TOP_K)

    if not chunks:
        return ClauseResult(
            clause_type=clause_name,
            present=False,
            confidence="low",
            explanation=f"No relevant text found for {clause_name} in the indexed chunks.",
        )

    system, user = _build_extraction_prompt(clause_name, clause_info["definition"], chunks)

    try:
        response = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            temperature=0.0,
            max_tokens=400,
        )
        raw = response.choices[0].message.content.strip()

        # Strip markdown fences if model adds them
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)

        parsed = json.loads(raw)

        # Find source chunk index for the best matching chunk
        source_chunk_index = None
        if parsed.get("extracted_text") and chunks:
            ext = parsed["extracted_text"].lower()[:50]
            for c in chunks:
                if ext in c.text.lower():
                    source_chunk_index = c.chunk_index
                    break

        # Estimate char positions from best matching chunk
        char_start = char_end = None
        if source_chunk_index is not None:
            for c in chunks:
                if c.chunk_index == source_chunk_index:
                    char_start = c.char_start
                    char_end = c.char_end
                    break

        return ClauseResult(
            clause_type=clause_name,
            present=bool(parsed.get("present", False)),
            extracted_text=parsed.get("extracted_text"),
            char_start=char_start,
            char_end=char_end,
            confidence=parsed.get("confidence", "medium"),
            explanation=parsed.get("explanation", ""),
            source_chunk_index=source_chunk_index,
        )

    except json.JSONDecodeError:
        return ClauseResult(
            clause_type=clause_name,
            present=False,
            confidence="low",
            explanation=f"Extraction failed (JSON parse error). Marked as absent.",
        )
    except Exception as e:
        return ClauseResult(
            clause_type=clause_name,
            present=False,
            confidence="low",
            explanation=f"Extraction error: {type(e).__name__}.",
        )


# ──────────────────────────────────────────────────────────────────────────────
# Extract all 12 clauses for a contract
# ──────────────────────────────────────────────────────────────────────────────

def _cache_path(contract_id: str) -> Path:
    return CACHE_DIR / f"{contract_id}_clauses.json"


def load_cached_clauses(contract_id: str) -> Optional[list[ClauseResult]]:
    """Load cached ClauseResult list. Returns None if not cached."""
    p = _cache_path(contract_id)
    if not p.exists():
        return None
    try:
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        return [ClauseResult(**item) for item in data]
    except Exception:
        return None


def save_cached_clauses(contract_id: str, clauses: list[ClauseResult]) -> None:
    """Save ClauseResult list to cache."""
    p = _cache_path(contract_id)
    with open(p, "w", encoding="utf-8") as f:
        json.dump([c.model_dump() for c in clauses], f, indent=2)


async def extract_all_clauses(
    contract_id: str,
    use_cache: bool = True,
    use_fallback: bool = True,
) -> list[ClauseResult]:
    """
    Extract all 12 clauses for a contract asynchronously.
    Returns from cache if available. Falls back to CloudRun if OpenRouter fails.
    """
    if use_cache:
        cached = load_cached_clauses(contract_id)
        if cached:
            return cached

    # Try primary model (OpenRouter Qwen2.5-72B)
    try:
        client = _primary_client()
        model = PRIMARY_MODEL
    except RuntimeError:
        if not use_fallback:
            raise
        if not CLOUDRUN_QWEN_URL:
            raise RuntimeError(
                "Neither OPENROUTER_API_KEY nor CLOUDRUN_QWEN_URL is set. "
                "Set at least one in .env to enable extraction."
            )
        client = _fallback_client()
        model = "qwen2.5:13b"  # CloudRun model name

    tasks = [
        _extract_single_clause(clause_name, contract_id, client, model)
        for clause_name in CLAUSE_NAMES
    ]

    results = await asyncio.gather(*tasks, return_exceptions=True)

    clauses: list[ClauseResult] = []
    for clause_name, result in zip(CLAUSE_NAMES, results):
        if isinstance(result, Exception):
            clauses.append(
                ClauseResult(
                    clause_type=clause_name,
                    present=False,
                    confidence="low",
                    explanation=f"Extraction failed: {type(result).__name__}",
                )
            )
        else:
            clauses.append(result)

    save_cached_clauses(contract_id, clauses)
    return clauses


def get_clauses_sync(contract_id: str, use_cache: bool = True) -> list[ClauseResult]:
    """Synchronous wrapper for Streamlit compatibility."""
    return asyncio.run(extract_all_clauses(contract_id, use_cache=use_cache))
