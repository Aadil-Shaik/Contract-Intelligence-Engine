"""
config.py
=========
Single source of truth for all constants, model routing, clause definitions,
and risk rules. Every other module imports from here.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ──────────────────────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
CONTRACTS_DIR    = ROOT / "Contracts"
ANNOTATIONS_FILE = CONTRACTS_DIR / "cuad_annotations.json"
METADATA_FILE    = ROOT / "metadata" / "contracts.json"
CACHE_DIR        = ROOT / "cache"
CHROMA_DIR       = ROOT / "chroma_db"

CACHE_DIR.mkdir(exist_ok=True)
CHROMA_DIR.mkdir(exist_ok=True)

# ──────────────────────────────────────────────────────────────────────────────
# Model routing
# ──────────────────────────────────────────────────────────────────────────────
OPENROUTER_API_KEY  = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Primary extraction model
PRIMARY_MODEL = os.getenv("LLM_MODEL", "qwen/qwen-2.5-72b-instruct")

# CloudRun Llama 3.1 8B — entity/graph extraction (free)
CLOUDRUN_LLAMA_URL = os.getenv("CLOUDRUN_LLAMA_URL", "")
CLOUDRUN_LLAMA_KEY = os.getenv("CLOUDRUN_LLAMA_KEY", "")

# CloudRun Qwen 13B — fallback if OpenRouter down (free)
CLOUDRUN_QWEN_URL = os.getenv("CLOUDRUN_QWEN_URL", "")
CLOUDRUN_QWEN_KEY = os.getenv("CLOUDRUN_QWEN_KEY", "")

# Community summaries — Claude Haiku via Anthropic SDK
ANTHROPIC_API_KEY   = os.getenv("ANTHROPIC_API_KEY", "")
COMMUNITY_MODEL     = "claude-haiku-4-5-20251001"

# ──────────────────────────────────────────────────────────────────────────────
# Embedding model (local, free)
# ──────────────────────────────────────────────────────────────────────────────
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIM   = 384

# ──────────────────────────────────────────────────────────────────────────────
# Chunking
# ──────────────────────────────────────────────────────────────────────────────
CHUNK_TARGET_TOKENS  = 512
CHUNK_OVERLAP_TOKENS = 50
CHARS_PER_TOKEN      = 4   # approximate
CHUNK_TARGET_CHARS   = CHUNK_TARGET_TOKENS * CHARS_PER_TOKEN   # ~2048
CHUNK_OVERLAP_CHARS  = CHUNK_OVERLAP_TOKENS * CHARS_PER_TOKEN  # ~200

# ──────────────────────────────────────────────────────────────────────────────
# ChromaDB
# ──────────────────────────────────────────────────────────────────────────────
CHROMA_COLLECTION = "cuad_contracts"

# ──────────────────────────────────────────────────────────────────────────────
# The 12 Clause Categories
# Maps our display name → substring present in the CUAD question key
# ──────────────────────────────────────────────────────────────────────────────
CLAUSE_CATEGORIES: dict[str, dict] = {
    "Governing Law": {
        "question_substr": '"Governing Law"',
        "definition": (
            "The choice of law clause specifying which jurisdiction's laws govern "
            "the interpretation and enforcement of the contract."
        ),
        "risk_if_absent": "CRITICAL",
        "risk_if_present": None,
    },
    "Termination For Convenience": {
        "question_substr": '"Termination For Convenience"',
        "definition": (
            "A clause allowing one or both parties to terminate the agreement "
            "without cause, typically with advance written notice."
        ),
        "risk_if_absent": "HIGH",
        "risk_if_present": None,
    },
    "Cap On Liability": {
        "question_substr": '"Cap On Liability"',
        "definition": (
            "A clause setting a maximum ceiling on the total financial liability "
            "either party can face under the contract."
        ),
        "risk_if_absent": "CRITICAL",
        "risk_if_present": None,
    },
    "Uncapped Liability": {
        "question_substr": '"Uncapped Liability"',
        "definition": (
            "A clause explicitly stating that liability is NOT limited — "
            "the breaching party can face unlimited damages."
        ),
        "risk_if_absent": None,
        "risk_if_present": "CRITICAL",
    },
    "Non-Compete": {
        "question_substr": '"Non-Compete"',
        "definition": (
            "A restriction prohibiting a party from engaging in competitive "
            "business activities, typically for a defined period and geography."
        ),
        "risk_if_absent": None,
        "risk_if_present": "MEDIUM",
    },
    "Ip Ownership Assignment": {
        "question_substr": '"Ip Ownership Assignment"',
        "definition": (
            "A clause assigning ownership of intellectual property (inventions, "
            "work product, software) created under the contract to one party."
        ),
        "risk_if_absent": None,
        "risk_if_present": "HIGH",
    },
    "Audit Rights": {
        "question_substr": '"Audit Rights"',
        "definition": (
            "A right allowing one party to inspect and audit the other party's "
            "books, records, or systems to verify compliance with the contract."
        ),
        "risk_if_absent": "LOW",
        "risk_if_present": None,
    },
    "Renewal Term": {
        "question_substr": '"Renewal Term"',
        "definition": (
            "Terms governing how and when the contract renews — including "
            "auto-renewal provisions and the notice period required to prevent renewal."
        ),
        "risk_if_absent": None,
        "risk_if_present": "MEDIUM",
    },
    "Revenue/Profit Sharing": {
        "question_substr": '"Revenue/Profit Sharing"',
        "definition": (
            "A provision defining how revenues, profits, or fees are split "
            "between the parties."
        ),
        "risk_if_absent": None,
        "risk_if_present": "LOW",
    },
    "Anti-Assignment": {
        "question_substr": '"Anti-Assignment"',
        "definition": (
            "A clause restricting a party from assigning or transferring "
            "its rights and obligations under the contract without consent."
        ),
        "risk_if_absent": "HIGH",
        "risk_if_present": None,
    },
    "Change Of Control": {
        "question_substr": '"Change Of Control"',
        "definition": (
            "A clause addressing what happens to the contract if one party "
            "undergoes a merger, acquisition, or change in controlling ownership."
        ),
        "risk_if_absent": "HIGH",
        "risk_if_present": None,
    },
    "Insurance": {
        "question_substr": '"Insurance"',
        "definition": (
            "A requirement that one or both parties maintain specific insurance "
            "coverage (e.g., general liability, E&O) during the contract term."
        ),
        "risk_if_absent": "MEDIUM",
        "risk_if_present": None,
    },
}

CLAUSE_NAMES = list(CLAUSE_CATEGORIES.keys())

# ──────────────────────────────────────────────────────────────────────────────
# Risk Engine
# ──────────────────────────────────────────────────────────────────────────────
SEVERITY_WEIGHTS = {
    "CRITICAL": -15,
    "HIGH":     -10,
    "MEDIUM":   -5,
    "LOW":      -2,
}

PROTECTIVE_CLAUSE_BONUS = 3  # +3 per protective clause present

PROTECTIVE_CLAUSES = {
    "Cap On Liability",
    "Governing Law",
    "Audit Rights",
    "Anti-Assignment",
    "Change Of Control",
    "Insurance",
}

RISK_SCORE_BANDS = [
    (0, 30,  "RED",    "🔴"),
    (31, 60, "ORANGE", "🟠"),
    (61, 85, "YELLOW", "🟡"),
    (86, 100,"GREEN",  "🟢"),
]

# Compound risks — dangerous clause combinations
COMPOUND_RISKS = [
    {
        "name":      "Maximum Vendor Exposure",
        "condition": {"present": ["Ip Ownership Assignment"], "absent": ["Cap On Liability"]},
        "severity":  "CRITICAL",
        "flag":      "IP assignment with no liability cap — vendor has unlimited downside exposure.",
        "remediation": (
            "Negotiate: 'Notwithstanding any other provision, each party's aggregate liability "
            "shall not exceed the total fees paid in the preceding 12 months.'"
        ),
    },
    {
        "name":      "Lock-In Trap",
        "condition": {"present": ["Renewal Term"], "absent": ["Termination For Convenience"]},
        "severity":  "HIGH",
        "flag":      "Auto-renewal with no exit right — cannot leave without cause.",
        "remediation": (
            "Negotiate: 'Either party may terminate this Agreement for any reason upon "
            "30 days written notice prior to any renewal date.'"
        ),
    },
    {
        "name":      "Unverifiable Revenue Share",
        "condition": {"present": ["Revenue/Profit Sharing"], "absent": ["Audit Rights"]},
        "severity":  "HIGH",
        "flag":      "Revenue sharing with no audit rights — cannot verify reported figures.",
        "remediation": (
            "Negotiate: 'The receiving party shall have the right to audit the paying party's "
            "records related to revenue calculations upon 30 days notice, not more than once per year.'"
        ),
    },
    {
        "name":      "Fully Unprotected",
        "condition": {
            "present": [],
            "absent":  ["Cap On Liability", "Governing Law", "Termination For Convenience"],
        },
        "severity":  "CRITICAL",
        "flag":      "No liability cap, no jurisdiction, no exit right — maximum legal exposure.",
        "remediation": (
            "This contract requires full renegotiation. At minimum: add governing law, "
            "liability cap, and termination for convenience clauses before signing."
        ),
    },
]

# Per-clause remediation text for CRITICAL/HIGH absent clauses
REMEDIATION_TEXT = {
    "Cap On Liability": (
        "Suggested clause: 'In no event shall either party's aggregate liability exceed "
        "the total fees paid in the twelve (12) months preceding the claim, regardless of "
        "the cause of action or theory of liability.'"
    ),
    "Governing Law": (
        "Suggested clause: 'This Agreement shall be governed by and construed in accordance "
        "with the laws of [State/Country], without regard to conflicts of law principles. "
        "Disputes shall be resolved in the courts of [City, State].'"
    ),
    "Termination For Convenience": (
        "Suggested clause: 'Either party may terminate this Agreement at any time, with or "
        "without cause, upon thirty (30) days prior written notice to the other party.'"
    ),
    "Anti-Assignment": (
        "Suggested clause: 'Neither party may assign or transfer this Agreement or any rights "
        "hereunder without the prior written consent of the other party. Any attempted "
        "assignment without such consent shall be null and void.'"
    ),
    "Change Of Control": (
        "Suggested clause: 'Either party may terminate this Agreement upon written notice if "
        "the other party undergoes a Change of Control. Change of Control means any transaction "
        "resulting in a new entity acquiring more than 50% of the voting securities.'"
    ),
}

# ──────────────────────────────────────────────────────────────────────────────
# Retrieval
# ──────────────────────────────────────────────────────────────────────────────
RETRIEVAL_TOP_K   = 5
RETRIEVAL_STAGE1  = 20   # candidates before reranking
BM25_TOP_K        = 10
RRF_K             = 60   # Cormack et al. 2009

# ──────────────────────────────────────────────────────────────────────────────
# Pre-extraction settings
# ──────────────────────────────────────────────────────────────────────────────
PRE_EXTRACT_COUNT = 100
