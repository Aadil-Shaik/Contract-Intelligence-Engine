"""
Download CUAD contracts using HuggingFace datasets v2 (trust_remote_code=True).
Saves each contract as {title}.txt and ground truth as cuad_annotations.json.

Requires: pip install "datasets==2.21.0"
"""

import json
import re
from pathlib import Path


def sanitize_filename(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*]', '_', name).strip()[:150]


def main():
    import warnings
    warnings.filterwarnings("ignore")

    from datasets import load_dataset

    output_dir = Path(__file__).parent / "Contracts"
    output_dir.mkdir(exist_ok=True)

    # Check if already done
    existing_txt = list(output_dir.glob("*.txt"))
    annotations_path = output_dir / "cuad_annotations.json"
    if len(existing_txt) >= 500 and annotations_path.exists():
        print(f"Already downloaded: {len(existing_txt)} contracts found in {output_dir}")
        print("Delete the Contracts/ folder to re-download.")
        return

    print("Loading CUAD dataset from HuggingFace (datasets v2)...")
    print("(~18 MB download on first run)\n")

    ds = load_dataset(
        "theatticusproject/cuad-qa",
        split="train",
        trust_remote_code=True
    )
    print(f"Loaded {len(ds)} rows (one per contract × clause type)")

    # Group rows by contract title
    contracts: dict = {}
    for row in ds:
        title = row["title"]
        if title not in contracts:
            contracts[title] = {
                "title": title,
                "context": row["context"],
                "clauses": {}
            }
        question = row["question"]
        answers = row["answers"]
        texts = answers.get("text", []) or []
        starts = answers.get("answer_start", []) or []
        contracts[title]["clauses"][question] = {
            "answers": list(texts),
            "answer_starts": list(starts),
            "is_impossible": len(texts) == 0
        }

    print(f"Unique contracts: {len(contracts)}")

    # Save individual .txt files
    saved = 0
    for title, cdata in contracts.items():
        safe_title = sanitize_filename(title)
        txt_path = output_dir / f"{safe_title}.txt"
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(cdata["context"])
        saved += 1
        if saved % 50 == 0:
            print(f"  Saved {saved}/{len(contracts)} contracts...")

    # Save ground truth annotations
    annotations = {
        title: {"title": cdata["title"], "clauses": cdata["clauses"]}
        for title, cdata in contracts.items()
    }
    with open(annotations_path, "w", encoding="utf-8") as f:
        json.dump(annotations, f, indent=2, ensure_ascii=False)

    print(f"\nDone!")
    print(f"  Contract .txt files : {saved}")
    print(f"  Annotations file    : cuad_annotations.json")
    print(f"  Output directory    : {output_dir}")


if __name__ == "__main__":
    main()
