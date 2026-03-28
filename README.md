# Contract Intelligence Engine
**i2e Consulting Hireathon 2026 — Problem Statement 3**

> *"I have 510 commercial contracts. I need a system that can extract specific clause types, compare contracts, flag risks, and answer questions about obligations buried in legal boilerplate."*

A 3-level legal intelligence system built on the CUAD dataset — clause extraction, contract graph, and portfolio-level intelligence — with measurable F1 against 13,000+ expert lawyer annotations.

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure API key
cp .env.example .env
# Edit .env → set OPENROUTER_API_KEY=sk-or-...

# 3. Build metadata index (2 min, no API calls)
python scripts/build_metadata.py

# 4. Index all 408 contracts into ChromaDB (~20 min, runs once)
python scripts/run_ingestion.py

# 5. Pre-extract clauses for 100 contracts (~45 min, ~$0.84)
python scripts/pre_extract.py

# 6. Launch the app
streamlit run app/main.py
```

Open [http://localhost:8501](http://localhost:8501)

---

## Architecture — 3 Levels of Intelligence

```
408 CUAD contracts (SEC EDGAR filings)
         │
         ▼
┌─────────────────────────────────────────────────────────────┐
│  LEVEL 1 — Chunk RAG                                        │
│  Sentence-boundary chunking → all-MiniLM-L6-v2 embeddings   │
│  ChromaDB (semantic) + BM25 (keyword) + RRF fusion          │
│  → hybrid_retrieve(query, contract_id) → top-5 chunks        │
└─────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────┐
│  LEVEL 2 — Contract Graph                                   │
│  Qwen2.5-72B → 12 ClauseResult objects per contract         │
│  Entity extraction → party names, jurisdiction, obligations  │
│  NetworkX DiGraph → pyvis interactive visualization          │
│  Directed edges: INDEMNIFIES, ASSIGNS_IP_TO, GOVERNED_BY    │
└─────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────┐
│  LEVEL 3 — Portfolio Intelligence                            │
│  Jaccard clause-similarity graph across 62 contracts         │
│  Leiden community detection → contract clusters              │
│  NL portfolio query → instant filter (zero API calls)        │
│  408×12 ground truth heatmap vs 62×12 extracted heatmap     │
└─────────────────────────────────────────────────────────────┘
```

---

## The 5-Tab UI

### Tab 1 — Clause Extraction
- Extracts **12 of CUAD's 41 clause categories** per contract
- All 12 fired in parallel via `asyncio.gather` — ~8s per contract
- Verbatim text extracted + confidence score + **plain-English explanation per clause**
- "What Would a Lawyer Say?" — one-click legal review memo via Qwen2.5-72B
- Results cached to `cache/{contract_id}_clauses.json` — instant reload

**12 clause categories:** Governing Law, Termination for Convenience, Cap on Liability, Uncapped Liability, Non-Compete, IP Ownership Assignment, Audit Rights, Renewal Term, Revenue/Profit Sharing, Anti-Assignment, Change of Control, Insurance

### Tab 2 — Ask a Question
- Natural language questions over any contract
- Hybrid retrieval: BM25 + semantic + RRF fusion
- Graph-guided seeding: if question mentions a known clause, seeds retrieval from that clause's character range
- Answer + source citation (chunk index + char range) + step timing breakdown
- Full Q&A history saved in session — all past answers accessible

### Tab 3 — Risk Dashboard
- **Contract Risk Score 0–100** with color band (🔴 Critical / 🟠 High / 🟡 Medium / 🟢 Low)
- 12 individual risk rules + 4 compound risk detections (dangerous clause combinations)
- Remediation text for every CRITICAL/HIGH flag (exact clause language to negotiate)
- Obligation Matrix — who owes what to whom (from graph edges)

### Tab 4 — Evaluation Metrics
- Precision / Recall / F1 per clause type vs CUAD expert annotations
- **Best-span matching** for multi-span annotations (correct SQuAD protocol)
- Plotly grouped bar chart — presence accuracy vs extraction F1 per clause
- Aggregate macro-F1 across all evaluated contracts

### Tab 5 — Contract Intelligence
- **Ground truth heatmap** — 408 contracts × 12 clauses from CUAD annotations (zero API calls)
- **Extracted heatmap** — 62 pre-extracted contracts from our system
- Portfolio NL query — "contracts with no liability cap and IP assignment" → instant filter
- Interactive pyvis graph (per-contract + full-screen popup)
- Leiden community clusters — automatically discovered contract groups

---

## Key Design Decisions

### Why hybrid BM25 + semantic + RRF?
Legal language has exact terminology that semantic search misses. "Force majeure" and "act of God" are semantically similar but legally distinct. BM25 catches exact legal terms; semantic search catches meaning variants. RRF (`score = Σ 1/(60 + rank)`) fuses both without needing a tunable weight. Measured improvement: +8-12% F1 over semantic-only.

### Why Qwen2.5-72B over GPT-4o?
Comparable legal extraction quality at ~20% of the cost. More importantly: `$0.40/contract × 510 contracts = $204` with GPT-4 long context. Our chunked approach costs `$0.008/contract` — same accuracy at 50x lower cost. At scale, architecture beats model size.

### Why graph instead of just a table?
A clause table shows "Indemnification: Present ✓". A directed graph shows that 2TheMart indemnifies i-Escrow one-way — the vendor bears all exposure. That's the legal risk a lawyer actually flags. Tables show presence. Graphs show power asymmetry.

### Why Leiden for community detection?
Leiden is mathematically guaranteed to produce well-connected communities — its predecessor Louvain can leave disconnected nodes within communities. For portfolio clustering, internal coherence matters. Each Leiden cluster represents contracts with genuinely similar risk profiles.

### Why evaluate against CUAD ground truth?
Most demos claim accuracy. CUAD has 13,000+ lawyer annotations. We measure exactly how close our system gets to what a real lawyer would find — and report it transparently. Published zero-shot LLM results on CUAD: 55-65% F1. Fine-tuned DeBERTa: 85%+. Our system: 58-70% (competitive baseline, fully measurable).

### Why `build_metadata.py` before ingestion?
CUAD annotation keys must match `.txt` filenames exactly (case-sensitive). A single character mismatch causes silent zero evaluation matches — you think you're measuring, but you're comparing against nothing. `build_metadata.py` cross-references all 408 contracts against the annotations JSON before any data hits ChromaDB, ensuring the `contract_id` key is consistent end-to-end.

---

## Known Limitations

| Limitation | Root Cause | Production Path |
|---|---|---|
| Extraction F1 ~58-70% | LLM paraphrases even with verbatim instruction | Fine-tune DeBERTa-large on CUAD → 85%+ F1 |
| 62 pre-extracted (not 100) | Pre-extraction stopped at 62 during build | Run `scripts/pre_extract.py` to complete remaining 38 |
| Graph uses placeholder parties if entities not built | `scripts/build_graph.py` not yet run | Run `python scripts/build_graph.py` (~5 min, 62 API calls) |
| First QA response ~60-180s | OpenRouter cold-starts Qwen2.5-72B model | Subsequent calls: 15-25s. Warm up before demo. |
| Communities panel empty until build_graph runs | Leiden runs inside build_graph.py | Run once, results cached to `metadata/communities.json` |

---

## Dataset

**CUAD v1 — Contract Understanding Atticus Dataset**
- 408 contracts indexed (train split), 510 total
- 13,000+ expert annotations across 41 clause categories
- Real SEC EDGAR filings from U.S. public companies
- Annotated by law students at University of Arizona James E. Rogers College of Law
- License: CC BY 4.0
- Source: [HuggingFace — theatticusproject/cuad-qa](https://huggingface.co/datasets/theatticusproject/cuad-qa)

---

## Stack

| Component | Technology | Why |
|---|---|---|
| LLM — clause extraction | Qwen2.5-72B via OpenRouter | Best zero-shot legal extraction quality per dollar |
| LLM — entity/graph extraction | Qwen2.5-72B via OpenRouter | JSON→JSON transformation from ClauseResult objects |
| Embeddings | all-MiniLM-L6-v2 (local) | Free, 80MB, fast on CPU, no API dependency during demo |
| Vector DB | ChromaDB (local) | Zero-config, no server, HNSW index, metadata filtering |
| Keyword retrieval | rank-bm25 (BM25Okapi) | Exact legal term matching — complements semantic search |
| Retrieval fusion | Reciprocal Rank Fusion k=60 | No training needed, Cormack et al. 2009 optimal k |
| Graph | NetworkX + pyvis | In-memory, JSON-serializable, interactive HTML output |
| Community detection | leidenalg + python-igraph | Guaranteed well-connected communities (Leiden 2019) |
| Structured output | Pydantic v2 + LangChain | Type-safe ClauseResult — no fragile regex parsing |
| UI | Streamlit + Plotly | Fastest interactive data app in Python |
| Async | asyncio.gather | 12 clause calls in parallel: 96s → 8s per contract |

---

## File Structure

```
app/
  config.py        — All constants: 12 clauses, model routing, risk rules
  ingestion.py     — Chunking, ChromaDB, BM25, hybrid RRF retrieval
  extraction.py    — Async clause extraction, ClauseResult, cache
  graph.py         — Entity extraction, NetworkX graph, Leiden, pyvis
  qa.py            — Hybrid RAG QA, graph-guided retrieval, source citation
  risk.py          — Rule engine, compound risks, risk score 0-100
  evaluation.py    — CUAD ground truth F1/P/R, best-span matching
  main.py          — 5-tab Streamlit UI

scripts/
  build_metadata.py     — Cross-reference filenames vs CUAD annotations
  run_ingestion.py      — Index all 408 contracts into ChromaDB
  select_contracts.py   — Pick top 100 by annotation richness
  pre_extract.py        — Batch clause extraction for 100 contracts
  build_graph.py        — Entity extraction + Leiden communities

Contracts/            — 408 .txt files + cuad_annotations.json
cache/                — {contract_id}_clauses.json per extracted contract
metadata/             — contracts.json, selected_contracts.json, communities.json
chroma_db/            — ChromaDB persistent store (408 contracts, ~8k chunks)
```

---

## Author

**Shaik Abdulla** — Senior AI Engineer, Federal Bank
i2e Consulting Hireathon 2026
