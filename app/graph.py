"""
graph.py
========
Contract graph layer — three responsibilities:

1. Entity extraction (Qwen2.5-72B via OpenRouter)
   - Extracts parties, jurisdiction, key obligations from a contract
   - Caches to cache/{contract_id}_entities.json

2. Per-contract obligation graph (NetworkX + pyvis)
   - Nodes: contract, parties, jurisdiction, clause types
   - Edges: HAS_PARTY, GOVERNED_BY, HAS_CLAUSE, obligation arrows
   - Renders to HTML for Streamlit embed

3. Cross-contract similarity graph + Leiden communities
   - Clause presence vector (12 booleans) → Jaccard similarity
   - Edges between contracts with similarity >= threshold
   - Leiden community detection (falls back to greedy modularity)
   - Saves communities to metadata/communities.json
"""

import json
import re
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR    = ROOT / "cache"
METADATA_DIR = ROOT / "metadata"


# ──────────────────────────────────────────────────────────────────────────────
# Entity extraction
# ──────────────────────────────────────────────────────────────────────────────

ENTITY_PROMPT = """You are extracting structured information from a commercial contract.

Contract ID: {contract_id}
Contract text (first 3000 chars):
{text}

Clause presence summary:
{clause_summary}

Extract the following and return ONLY valid JSON (no markdown, no explanation):

{{
  "party_a": "<first party name, short>",
  "party_b": "<second party name, short>",
  "jurisdiction": "<governing law state/country, or 'Unknown'>",
  "contract_type": "<e.g. Services Agreement, License Agreement>",
  "obligations": [
    {{"from": "<party_a or party_b>", "to": "<party_a or party_b>", "type": "<obligation verb>", "clause": "<clause name>"}}
  ]
}}

Keep party names under 25 characters. Use 2-5 obligation entries max.
Only include obligations for clauses that ARE present.
"""


def _load_contract_text(contract_id: str) -> str:
    """Load first 3000 chars of contract text."""
    contracts_dir = ROOT / "contracts"
    # Try exact match first, then prefix match
    for f in contracts_dir.glob("*.txt"):
        if f.stem == contract_id or f.stem.startswith(contract_id[:20]):
            try:
                return f.read_text(encoding="utf-8", errors="ignore")[:3000]
            except Exception:
                return ""
    return ""


def extract_entities(contract_id: str, clauses: list[dict]) -> dict:
    """
    Extract parties, jurisdiction, obligations from a contract via LLM.
    Caches result to cache/{contract_id}_entities.json.
    Returns entity dict.
    """
    cache_path = CACHE_DIR / f"{contract_id}_entities.json"
    if cache_path.exists():
        with open(cache_path, encoding="utf-8") as f:
            return json.load(f)

    text = _load_contract_text(contract_id)

    # Build clause summary
    clause_lines = [
        f"  {c['clause_type']}: {'PRESENT' if c['present'] else 'absent'}"
        for c in clauses
    ]
    clause_summary = "\n".join(clause_lines)

    prompt = ENTITY_PROMPT.format(
        contract_id=contract_id,
        text=text or "(text not available)",
        clause_summary=clause_summary,
    )

    from app.config import OPENROUTER_API_KEY, OPENROUTER_BASE_URL, PRIMARY_MODEL
    from openai import OpenAI

    client = OpenAI(base_url=OPENROUTER_BASE_URL, api_key=OPENROUTER_API_KEY)
    response = client.chat.completions.create(
        model=PRIMARY_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=400,
    )

    raw = response.choices[0].message.content.strip()

    # Parse JSON — strip markdown fences if present
    raw = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`").strip()
    try:
        entities = json.loads(raw)
    except json.JSONDecodeError:
        # Fallback: minimal entity dict
        entities = {
            "party_a":      contract_id.split("_")[0][:25],
            "party_b":      "Counterparty",
            "jurisdiction": "Unknown",
            "contract_type": "Agreement",
            "obligations":  [],
        }

    # Cache
    CACHE_DIR.mkdir(exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(entities, f, indent=2)

    return entities


def load_cached_entities(contract_id: str) -> Optional[dict]:
    """Load cached entities if available."""
    p = CACHE_DIR / f"{contract_id}_entities.json"
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


# ──────────────────────────────────────────────────────────────────────────────
# Per-contract obligation graph
# ──────────────────────────────────────────────────────────────────────────────

def build_contract_graph(contract_id: str, entities: dict, clauses: list[dict]):
    """
    Build a NetworkX DiGraph for one contract.
    Nodes: contract, parties, jurisdiction, present clause types.
    Edges: HAS_PARTY, GOVERNED_BY, HAS_CLAUSE, obligation arrows.
    """
    import networkx as nx

    G = nx.DiGraph()

    # Central contract node
    G.add_node(
        contract_id,
        label=contract_id.split("_")[0][:20],
        node_type="contract",
        color="#4B9EFF",
        size=30,
        title=f"Contract: {contract_id}",
    )

    party_a = entities.get("party_a", "Party A")
    party_b = entities.get("party_b", "Party B")
    jurisdiction = entities.get("jurisdiction", "Unknown")

    # Party nodes
    for party in [party_a, party_b]:
        G.add_node(
            party,
            label=party[:20],
            node_type="party",
            color="#00C851",
            size=20,
            title=f"Party: {party}",
        )
        G.add_edge(contract_id, party, label="HAS_PARTY", color="#00C85166")

    # Jurisdiction node
    if jurisdiction and jurisdiction != "Unknown":
        G.add_node(
            jurisdiction,
            label=jurisdiction,
            node_type="jurisdiction",
            color="#FFD700",
            size=15,
            title=f"Governing law: {jurisdiction}",
        )
        G.add_edge(contract_id, jurisdiction, label="GOVERNED_BY", color="#FFD70066")

    # Present clause nodes
    present_clauses = [c for c in clauses if c.get("present")]
    clause_colors = {
        "CRITICAL": "#FF4B4B",
        "HIGH":     "#FFA500",
        "MEDIUM":   "#FFD700",
        "LOW":      "#4B9EFF",
    }
    from app.config import CLAUSE_CATEGORIES
    for c in present_clauses:
        cname = c["clause_type"]
        info  = CLAUSE_CATEGORIES.get(cname, {})
        risk  = info.get("risk_if_present") or info.get("risk_if_absent") or "LOW"
        color = clause_colors.get(risk, "#888")
        G.add_node(
            cname,
            label=cname[:18],
            node_type="clause",
            color=color,
            size=12,
            title=f"Clause: {cname}\nPresent: Yes",
        )
        G.add_edge(contract_id, cname, label="HAS_CLAUSE", color=f"{color}88")

    # Obligation edges (party → party)
    for obl in entities.get("obligations", []):
        frm = obl.get("from", "")
        to  = obl.get("to", "")
        typ = obl.get("type", "OBLIGATION")
        # Map party_a/party_b labels to actual names
        frm = party_a if "party_a" in frm.lower() else (party_b if "party_b" in frm.lower() else frm)
        to  = party_a if "party_a" in to.lower()  else (party_b if "party_b" in to.lower()  else to)
        if frm in G.nodes and to in G.nodes:
            G.add_edge(frm, to, label=typ, color="#FF4B4B88")

    return G


def _build_pyvis_html(G, height: str) -> str:
    """Core pyvis HTML generation with Align Center button and clean dark styling."""
    from pyvis.network import Network

    net = Network(
        height=height,
        width="100%",
        directed=True,
        bgcolor="#0e1117",
        font_color="#ffffff",
    )
    net.set_options("""
    {
      "nodes": {"font": {"size": 12}},
      "edges": {
        "arrows": {"to": {"enabled": true, "scaleFactor": 0.7}},
        "font":   {"size": 10, "color": "#aaaaaa"},
        "smooth": {"type": "dynamic"}
      },
      "physics": {
        "barnesHut": {"gravitationalConstant": -8000, "springLength": 120},
        "stabilization": {"iterations": 150}
      }
    }
    """)

    for node_id, attrs in G.nodes(data=True):
        net.add_node(
            str(node_id),
            label=attrs.get("label", str(node_id)[:18]),
            color=attrs.get("color", "#888888"),
            size=attrs.get("size", 15),
            title=attrs.get("title", str(node_id)),
        )

    for src, dst, attrs in G.edges(data=True):
        net.add_edge(
            str(src),
            str(dst),
            label=attrs.get("label", ""),
            color=attrs.get("color", "#88888866"),
        )

    html = net.generate_html()

    # Kill any white background pyvis adds
    html = html.replace(
        "background-color: #ffffff;", "background-color: #0e1117;"
    ).replace(
        "background-color:white;", "background-color:#0e1117;"
    ).replace(
        'background-color: white;', 'background-color: #0e1117;'
    )

    # Inject "Align Center" button that calls vis.js network.fit()
    inject = """
    <style>
      body, html { margin:0; padding:0; background:#0e1117 !important; overflow:hidden; }
      #config { display:none !important; }
      #align-btn {
        position: fixed; top: 10px; right: 14px; z-index: 999;
        background: #4B9EFF; color: #fff; border: none;
        padding: 6px 14px; border-radius: 6px; cursor: pointer;
        font-size: 13px; font-weight: bold;
      }
      #align-btn:hover { background: #2277dd; }
    </style>
    <button id="align-btn" onclick="network.fit({animation:{duration:500,easingFunction:'easeInOutQuad'}})">
      Align Center
    </button>
    """

    if "</body>" in html:
        return html.replace("</body>", inject + "</body>")
    return html + inject


def render_pyvis(G, height: str = "480px") -> str:
    """Returns pyvis HTML for normal (small) canvas embed."""
    return _build_pyvis_html(G, height)


def render_pyvis_fullscreen(G) -> str:
    """Returns pyvis HTML sized for full-screen dialog (100vh)."""
    return _build_pyvis_html(G, "82vh")


# ──────────────────────────────────────────────────────────────────────────────
# Cross-contract similarity graph
# ──────────────────────────────────────────────────────────────────────────────

def _clause_vector(contract_id: str) -> Optional[list[bool]]:
    """Load clause presence vector (12 booleans) from cache."""
    p = CACHE_DIR / f"{contract_id}_clauses.json"
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        clauses = json.load(f)
    from app.config import CLAUSE_NAMES
    clause_map = {c["clause_type"]: c["present"] for c in clauses}
    return [clause_map.get(name, False) for name in CLAUSE_NAMES]


def _jaccard(a: list[bool], b: list[bool]) -> float:
    """Jaccard similarity between two boolean vectors."""
    intersection = sum(x and y for x, y in zip(a, b))
    union        = sum(bool(x or y) for x, y in zip(a, b))
    return intersection / union if union else 0.0


def build_similarity_graph(
    contract_ids: Optional[list[str]] = None,
    threshold: float = 0.5,
):
    """
    Build a cross-contract similarity graph.
    Nodes = contracts. Edges = Jaccard similarity >= threshold.
    Returns NetworkX Graph.
    """
    import networkx as nx

    if contract_ids is None:
        contract_ids = [
            f.stem.replace("_clauses", "")
            for f in CACHE_DIR.glob("*_clauses.json")
        ]

    # Load vectors
    vectors = {}
    for cid in contract_ids:
        v = _clause_vector(cid)
        if v is not None:
            vectors[cid] = v

    G = nx.Graph()

    for cid, vec in vectors.items():
        G.add_node(cid, label=cid.split("_")[0][:15])

    ids = list(vectors.keys())
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            sim = _jaccard(vectors[ids[i]], vectors[ids[j]])
            if sim >= threshold:
                G.add_edge(ids[i], ids[j], weight=sim)

    return G


# ──────────────────────────────────────────────────────────────────────────────
# Leiden community detection
# ──────────────────────────────────────────────────────────────────────────────

def detect_communities(G) -> dict[str, int]:
    """
    Run Leiden community detection on the similarity graph.
    Falls back to greedy modularity if leidenalg unavailable.
    Returns dict: contract_id → community_id.
    """
    try:
        import igraph as ig
        import leidenalg

        # Convert NetworkX → igraph
        nodes = list(G.nodes())
        node_idx = {n: i for i, n in enumerate(nodes)}
        edges    = [(node_idx[u], node_idx[v]) for u, v in G.edges()]
        weights  = [G[u][v].get("weight", 1.0) for u, v in G.edges()]

        ig_graph = ig.Graph(n=len(nodes), edges=edges, directed=False)
        ig_graph.es["weight"] = weights

        partition = leidenalg.find_partition(
            ig_graph,
            leidenalg.ModularityVertexPartition,
            weights="weight",
            seed=42,
        )

        return {nodes[i]: comm_id for comm_id, comm in enumerate(partition) for i in comm}

    except Exception:
        # Fallback: greedy modularity (NetworkX built-in)
        import networkx.algorithms.community as nx_comm
        communities = nx_comm.greedy_modularity_communities(G)
        result = {}
        for comm_id, comm in enumerate(communities):
            for node in comm:
                result[node] = comm_id
        return result


def summarize_communities(
    community_map: dict[str, int],
) -> list[dict]:
    """
    Build community summary cards from community assignments.
    Returns list of {id, contracts, risk_avg, dominant_type, members}.
    """
    from app.config import CLAUSE_NAMES
    from app.risk import get_risk_report
    from app.extraction import ClauseResult

    # Group contracts by community
    groups: dict[int, list[str]] = {}
    for cid, comm_id in community_map.items():
        groups.setdefault(comm_id, []).append(cid)

    summaries = []
    for comm_id, members in sorted(groups.items(), key=lambda x: -len(x[1])):
        # Compute average risk score
        scores = []
        clause_counts = {name: 0 for name in CLAUSE_NAMES}

        for cid in members:
            p = CACHE_DIR / f"{cid}_clauses.json"
            if not p.exists():
                continue
            with open(p, encoding="utf-8") as f:
                clauses_d = json.load(f)
            try:
                objs  = [ClauseResult(**c) for c in clauses_d]
                rpt   = get_risk_report(cid, objs)
                scores.append(rpt.score)
                for c in clauses_d:
                    if c["present"]:
                        clause_counts[c["clause_type"]] = clause_counts.get(c["clause_type"], 0) + 1
            except Exception:
                pass

        avg_score   = int(sum(scores) / len(scores)) if scores else 50
        top_clauses = sorted(clause_counts, key=clause_counts.get, reverse=True)[:3]

        # Risk band
        if avg_score <= 30:
            band, emoji = "HIGH",   "🟠"
        elif avg_score <= 60:
            band, emoji = "MEDIUM", "🟡"
        else:
            band, emoji = "LOW",    "🟢"

        # Contract types in community
        types = []
        for cid in members[:5]:
            p = METADATA_DIR / "contracts.json"
            if p.exists():
                try:
                    with open(p, encoding="utf-8") as f:
                        meta = json.load(f)
                    t = meta.get(cid, {}).get("contract_type", "")
                    if t and t not in types:
                        types.append(t)
                except Exception:
                    pass

        summaries.append({
            "id":           comm_id,
            "count":        len(members),
            "members":      members,
            "avg_score":    avg_score,
            "risk_band":    band,
            "risk_emoji":   emoji,
            "top_clauses":  top_clauses,
            "contract_types": types[:3],
            "name":         f"Cluster {comm_id + 1} — {', '.join(types[:2]) or 'Mixed'}",
        })

    return summaries


def save_communities(summaries: list[dict]) -> None:
    """Save community summaries to metadata/communities.json."""
    out = []
    for s in summaries:
        out.append({k: v for k, v in s.items() if k != "members"})
        out[-1]["members"] = s["members"]
    p = METADATA_DIR / "communities.json"
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)


def load_communities() -> Optional[list[dict]]:
    """Load pre-computed community summaries."""
    p = METADATA_DIR / "communities.json"
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)
