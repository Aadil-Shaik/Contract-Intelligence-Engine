"""
pre_extract.py
==============
Run clause extraction on all selected contracts and cache results.
- Processes contracts sequentially (one at a time) to avoid rate limits
- Fires all 12 clause extractions in parallel within each contract
- Skips contracts that are already cached
- 1-second sleep between contracts

Usage:
    python scripts/pre_extract.py
    python scripts/pre_extract.py --force   # re-extract even if cached
    python scripts/pre_extract.py --n 10    # only extract first N contracts
"""

import asyncio
import sys
import json
import time
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import CONTRACTS_DIR, CACHE_DIR
from app.extraction import extract_all_clauses, load_cached_clauses
from app.ingestion import contract_is_indexed


SELECTED_FILE = ROOT / "metadata" / "selected_contracts.json"


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Re-extract even if already cached")
    parser.add_argument("--n", type=int, default=None, help="Only extract first N contracts")
    args = parser.parse_args()

    if not SELECTED_FILE.exists():
        print("ERROR: metadata/selected_contracts.json not found.")
        print("Run: python scripts/select_contracts.py")
        sys.exit(1)

    with open(SELECTED_FILE, encoding="utf-8") as f:
        selected = json.load(f)

    if args.n:
        selected = selected[: args.n]

    print(f"Pre-extracting {len(selected)} contracts...")
    print(f"Cached results go to: {CACHE_DIR}/")
    print()

    done = 0
    skipped = 0
    failed = 0
    start_time = time.time()

    for i, contract_id in enumerate(selected, 1):
        # Skip if cached and not forcing
        if not args.force and load_cached_clauses(contract_id) is not None:
            skipped += 1
            if i % 20 == 0:
                print(f"  [{i}/{len(selected)}] {skipped} already cached, skipping...")
            continue

        # Skip if not indexed in ChromaDB
        if not contract_is_indexed(contract_id):
            print(f"  [{i}/{len(selected)}] SKIP (not indexed): {contract_id[:60]}")
            failed += 1
            continue

        contract_short = contract_id[:55]
        print(f"  [{i}/{len(selected)}] Extracting: {contract_short}...", end="", flush=True)

        t0 = time.time()
        try:
            clauses = await extract_all_clauses(
                contract_id,
                use_cache=not args.force,
            )
            elapsed = time.time() - t0
            present_count = sum(1 for c in clauses if c.present)
            print(f" {elapsed:.1f}s | {present_count}/12 clauses present")
            done += 1

        except Exception as e:
            elapsed = time.time() - t0
            print(f" FAILED ({elapsed:.1f}s): {type(e).__name__}: {e}")
            failed += 1

        # Rate limit buffer between contracts
        await asyncio.sleep(1)

    total_elapsed = time.time() - start_time
    print()
    print(f"Done in {total_elapsed/60:.1f} min")
    print(f"  Extracted: {done}")
    print(f"  Skipped (cached): {skipped}")
    print(f"  Failed: {failed}")


if __name__ == "__main__":
    asyncio.run(main())
