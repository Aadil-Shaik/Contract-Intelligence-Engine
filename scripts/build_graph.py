"""
build_graph.py
==============
Runs entity extraction on all 62 pre-cached contracts via OpenRouter,
then builds and saves the cross-contract similarity graph + communities.

Usage:
    python scripts/build_graph.py           # extract entities + detect communities
    python scripts/build_graph.py --skip-extraction  # skip LLM calls, use cached only
"""

import sys
import json
import time
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.graph import (
    extract_entities,
    load_cached_entities,
    build_similarity_graph,
    detect_communities,
    summarize_communities,
    save_communities,
)

CACHE_DIR = ROOT / "cache"


def get_cached_ids() -> list[str]:
    return [f.stem.replace("_clauses", "") for f in CACHE_DIR.glob("*_clauses.json")]


def load_clauses(contract_id: str) -> list[dict]:
    p = CACHE_DIR / f"{contract_id}_clauses.json"
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-extraction", action="store_true",
                        help="Skip LLM entity extraction, use cached entities only")
    args = parser.parse_args()

    contract_ids = get_cached_ids()
    print(f"Found {len(contract_ids)} pre-extracted contracts.")

    # -- Step 1: Entity extraction ----------------------------------------------
    if not args.skip_extraction:
        print("\n-- Entity Extraction (Qwen2.5-72B via OpenRouter) --")
        print("1 API call per contract. ~2-3s each.\n")

        done = 0
        skipped = 0
        for i, cid in enumerate(contract_ids):
            if load_cached_entities(cid) is not None:
                skipped += 1
                continue

            clauses = load_clauses(cid)
            try:
                entities = extract_entities(cid, clauses)
                done += 1
                print(f"  [{i+1:2d}/{len(contract_ids)}] {cid[:40]:<40} "
                      f"→ {entities.get('party_a','?')[:15]} | {entities.get('jurisdiction','?')}")
            except Exception as e:
                print(f"  [{i+1:2d}] FAILED {cid[:40]}: {e}")

            time.sleep(0.5)  # gentle rate limiting

        print(f"\nExtracted: {done} new | Skipped (cached): {skipped}")
    else:
        print("Skipping entity extraction (--skip-extraction).")

    # -- Step 2: Cross-contract similarity graph --------------------------------
    print("\n-- Building similarity graph --")
    G = build_similarity_graph(contract_ids, threshold=0.45)
    print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    # -- Step 3: Leiden community detection ------------------------------------
    print("\n-- Detecting communities (Leiden) --")
    community_map = detect_communities(G)
    n_communities = len(set(community_map.values()))
    print(f"Found {n_communities} communities")

    # -- Step 4: Summarize + save ----------------------------------------------─
    print("\n-- Building community summaries --")
    summaries = summarize_communities(community_map)
    save_communities(summaries)

    print(f"\nSaved to metadata/communities.json")
    print("\nCommunities:")
    for s in summaries:
        print(f"  Cluster {s['id']+1}: {s['count']} contracts | "
              f"Risk: {s['risk_band']} (avg score {s['avg_score']}) | "
              f"Types: {', '.join(s['contract_types'][:2]) or 'Mixed'}")

    print("\nDone. Refresh the app to see the graph layer in Tab 5.")


if __name__ == "__main__":
    main()
