"""
select_contracts.py
===================
Read metadata/contracts.json, sort by annotation_richness descending,
take top 100. Write list to metadata/selected_contracts.json.

Usage:
    python scripts/select_contracts.py
    python scripts/select_contracts.py --n 50
"""

import json
import sys
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METADATA_FILE  = ROOT / "metadata" / "contracts.json"
SELECTED_FILE  = ROOT / "metadata" / "selected_contracts.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=100, help="Number of contracts to select")
    args = parser.parse_args()

    with open(METADATA_FILE, encoding="utf-8") as f:
        metadata = json.load(f)

    sorted_contracts = sorted(
        metadata.values(),
        key=lambda c: c["annotation_richness"],
        reverse=True,
    )

    selected = [c["contract_id"] for c in sorted_contracts[: args.n]]

    with open(SELECTED_FILE, "w", encoding="utf-8") as f:
        json.dump(selected, f, indent=2)

    print(f"Selected {len(selected)} contracts -> {SELECTED_FILE}")
    print(f"All have annotation_richness = {sorted_contracts[0]['annotation_richness']}/12")

    # Show type distribution of selected
    type_counts: dict[str, int] = {}
    for cid in selected:
        ct = metadata[cid]["contract_type"]
        type_counts[ct] = type_counts.get(ct, 0) + 1
    print("\nType distribution in selected 100:")
    for ct, count in sorted(type_counts.items(), key=lambda x: -x[1]):
        print(f"  {ct:20s}: {count}")


if __name__ == "__main__":
    main()
