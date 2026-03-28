"""
run_ingestion.py
================
Index all contracts into ChromaDB. Run this FIRST (20 min background task).

Usage:
    python scripts/run_ingestion.py           # index only new contracts
    python scripts/run_ingestion.py --all     # re-index all (wipe + rebuild)
    python scripts/run_ingestion.py --n 50    # index first N contracts

Requires: metadata/contracts.json (run build_metadata.py first)
"""

import sys
import json
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import CONTRACTS_DIR, METADATA_FILE, CHROMA_DIR
from app.ingestion import chunk_contract, upsert_chunks, contract_is_indexed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="Wipe and re-index all contracts")
    parser.add_argument("--n", type=int, default=None, help="Index first N contracts only")
    args = parser.parse_args()

    if not METADATA_FILE.exists():
        print("ERROR: metadata/contracts.json not found. Run scripts/build_metadata.py first.")
        sys.exit(1)

    with open(METADATA_FILE, encoding="utf-8") as f:
        metadata = json.load(f)

    if args.all:
        print("Wiping existing ChromaDB...")
        import chromadb
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        try:
            client.delete_collection("cuad_contracts")
            print("Collection deleted.")
        except Exception:
            pass

    contract_ids = list(metadata.keys())
    if args.n:
        contract_ids = contract_ids[:args.n]

    print(f"Indexing {len(contract_ids)} contracts...")

    indexed = 0
    skipped = 0
    errors = 0

    for i, contract_id in enumerate(contract_ids, 1):
        meta = metadata[contract_id]
        txt_path = CONTRACTS_DIR / meta["filename"]

        if not txt_path.exists():
            print(f"  [{i}/{len(contract_ids)}] MISSING: {txt_path.name}")
            errors += 1
            continue

        if not args.all and contract_is_indexed(contract_id):
            skipped += 1
            if i % 50 == 0:
                print(f"  [{i}/{len(contract_ids)}] {skipped} skipped (already indexed)...")
            continue

        try:
            text = txt_path.read_text(encoding="utf-8", errors="replace")
            chunks = chunk_contract(
                text=text,
                contract_id=contract_id,
                contract_type=meta.get("contract_type", "OTHER"),
                company_name=meta.get("company_name", ""),
                word_count=meta.get("word_count", 0),
            )
            upsert_chunks(chunks)
            indexed += 1

            if i % 10 == 0 or i == len(contract_ids):
                print(f"  [{i}/{len(contract_ids)}] Indexed {meta['filename'][:60]} → {len(chunks)} chunks")

        except Exception as e:
            print(f"  [{i}/{len(contract_ids)}] ERROR {contract_id[:50]}: {e}")
            errors += 1

    print(f"\nDone. Indexed: {indexed} | Skipped: {skipped} | Errors: {errors}")


if __name__ == "__main__":
    main()
