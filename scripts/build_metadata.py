"""
build_metadata.py
=================
Run BEFORE run_ingestion.py. Zero API calls, no embeddings.
Reads all .txt filenames + cuad_annotations.json, cross-references them,
extracts dates/parties/word_count from first 2000 chars via regex.
Outputs: metadata/contracts.json

Usage:
    python scripts/build_metadata.py
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONTRACTS_DIR = ROOT / "Contracts"
ANNOTATIONS_FILE = CONTRACTS_DIR / "cuad_annotations.json"
METADATA_DIR = ROOT / "metadata"
OUTPUT_FILE = METADATA_DIR / "contracts.json"

# The 12 clause categories we extract — maps our name → substring to find in CUAD question key
CLAUSE_QUESTION_SUBSTRINGS = {
    "Governing Law":               '"Governing Law"',
    "Termination For Convenience": '"Termination For Convenience"',
    "Cap On Liability":            '"Cap On Liability"',
    "Uncapped Liability":          '"Uncapped Liability"',
    "Non-Compete":                 '"Non-Compete"',
    "Ip Ownership Assignment":     '"Ip Ownership Assignment"',
    "Audit Rights":                '"Audit Rights"',
    "Renewal Term":                '"Renewal Term"',
    "Revenue/Profit Sharing":      '"Revenue/Profit Sharing"',
    "Anti-Assignment":             '"Anti-Assignment"',
    "Change Of Control":           '"Change Of Control"',
    "Insurance":                   '"Insurance"',
}

CONTRACT_TYPE_KEYWORDS = {
    "LICENSE":       ["LICENSE", "LICENS"],
    "DISTRIBUTION":  ["DISTRIBUT"],
    "DEVELOPMENT":   ["DEVELOPM"],
    "SERVICES":      ["SERVICE", "CONSULTING", "PROFESSIO"],
    "SUPPLY":        ["SUPPLY", "SUPPLIER"],
    "MARKETING":     ["MARKETING"],
    "ENDORSEMENT":   ["ENDORSEM"],
    "CO-BRANDING":   ["CO-BRAND", "COBRAND"],
    "MANUFACTURING": ["MANUFACTUR"],
    "FRANCHISE":     ["FRANCHISE"],
    "JOINT_VENTURE": ["JOINT VENTURE", "JOINT-VENTURE"],
    "RESELLER":      ["RESELL"],
    "AGENCY":        ["AGENCY"],
    "COLLABORATION": ["COLLABORAT"],
    "PARTNERSHIP":   ["PARTNER"],
}


def detect_contract_type(stem: str) -> str:
    upper = stem.upper()
    for ctype, keywords in CONTRACT_TYPE_KEYWORDS.items():
        for kw in keywords:
            if kw in upper:
                return ctype
    return "OTHER"


def extract_text_metadata(text: str) -> dict:
    """Extract date, parties, word count from first 2000 chars of contract text."""
    snippet = text[:2000]

    # Effective date
    date_match = re.search(
        r"(?:dated|effective|as of|entered into)\s+(?:as of\s+)?([A-Z][a-z]+ \d{1,2},?\s+\d{4})",
        snippet,
        re.IGNORECASE,
    )
    effective_date = date_match.group(1).strip() if date_match else None

    # Parties — "between X and Y"
    parties_match = re.search(
        r"between\s+([A-Z][^\n,]{3,60}?)\s+(?:\([^)]+\)\s*)?(?:,\s*)?(?:\"[^\"]+\"\s*,\s*)?and\s+([A-Z][^\n,]{3,60}?)[\s,\.]",
        snippet,
        re.IGNORECASE,
    )
    if parties_match:
        parties = [parties_match.group(1).strip(), parties_match.group(2).strip()]
    else:
        parties = []

    word_count = len(text.split())
    return {
        "effective_date": effective_date,
        "parties": parties,
        "word_count": word_count,
    }


def build_annotation_index(annotations: dict) -> dict:
    """Map annotation key → clauses dict. Also build prefix index for fuzzy match."""
    return annotations  # already keyed by contract_id


def find_annotation_key(stem: str, ann_keys: set, ann_prefix_map: dict) -> str | None:
    """Find annotation key for a given txt stem. Exact first, then prefix fallback."""
    if stem in ann_keys:
        return stem
    # Prefix fallback: annotation key starts with stem (truncated filename case)
    for key in ann_prefix_map.get(stem[:50], []):
        if key.startswith(stem) or stem.startswith(key[:len(stem)]):
            return key
    return None


def main():
    METADATA_DIR.mkdir(exist_ok=True)

    print(f"Loading annotations from {ANNOTATIONS_FILE}...")
    with open(ANNOTATIONS_FILE, encoding="utf-8") as f:
        annotations = json.load(f)

    ann_keys = set(annotations.keys())

    # Build prefix index for fuzzy matching (first 50 chars → list of full keys)
    ann_prefix_map: dict[str, list] = {}
    for key in ann_keys:
        prefix = key[:50]
        ann_prefix_map.setdefault(prefix, []).append(key)

    txt_files = sorted(CONTRACTS_DIR.glob("*.txt"))
    print(f"Found {len(txt_files)} .txt files")

    contracts = {}
    matched = 0
    unmatched = []

    for txt_path in txt_files:
        stem = txt_path.stem
        ann_key = find_annotation_key(stem, ann_keys, ann_prefix_map)

        # Text metadata
        try:
            text = txt_path.read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            print(f"  WARNING: Could not read {txt_path.name}: {e}")
            text = ""

        text_meta = extract_text_metadata(text)
        contract_type = detect_contract_type(stem)

        record: dict = {
            "contract_id":         stem,
            "filename":            txt_path.name,
            "company_name":        stem.split("_")[0] if "_" in stem else stem[:20],
            "contract_type":       contract_type,
            "word_count":          text_meta["word_count"],
            "effective_date":      text_meta["effective_date"],
            "parties":             text_meta["parties"],
            "in_annotations":      ann_key is not None,
            "annotation_key":      ann_key,
            "annotation_richness": 0,
            "clause_map":          {},
        }

        if ann_key:
            matched += 1
            ann_clauses = annotations[ann_key]["clauses"]

            # Build clause_map: our clause name → ground truth
            richness = 0
            for clause_name, question_substr in CLAUSE_QUESTION_SUBSTRINGS.items():
                # Find the full question key that contains our substring
                full_key = next(
                    (k for k in ann_clauses if question_substr.lower() in k.lower()),
                    None,
                )
                if full_key:
                    qa = ann_clauses[full_key]
                    is_present = not qa.get("is_impossible", True)
                    record["clause_map"][clause_name] = {
                        "has_ground_truth": True,
                        "is_present":       is_present,
                        "answer_count":     len(qa.get("answers", [])),
                        "answers":          qa.get("answers", []),
                        "answer_starts":    qa.get("answer_starts", []),
                        "question_key":     full_key,
                    }
                    richness += 1
                else:
                    record["clause_map"][clause_name] = {
                        "has_ground_truth": False,
                        "is_present":       None,
                        "answer_count":     0,
                        "answers":          [],
                        "answer_starts":    [],
                        "question_key":     None,
                    }

            record["annotation_richness"] = richness
        else:
            unmatched.append(stem)
            for clause_name in CLAUSE_QUESTION_SUBSTRINGS:
                record["clause_map"][clause_name] = {
                    "has_ground_truth": False,
                    "is_present":       None,
                    "answer_count":     0,
                    "answers":          [],
                    "answer_starts":    [],
                    "question_key":     None,
                }

        contracts[stem] = record

    print(f"\nResults:")
    print(f"  Matched to annotations:   {matched}/{len(txt_files)}")
    print(f"  Unmatched (no ground truth): {len(unmatched)}")
    if unmatched:
        for u in unmatched:
            print(f"    - {u[:80]}")

    # Stats
    richness_vals = [v["annotation_richness"] for v in contracts.values()]
    avg_richness = sum(richness_vals) / len(richness_vals) if richness_vals else 0
    print(f"\n  Avg annotation richness:  {avg_richness:.1f} / {len(CLAUSE_QUESTION_SUBSTRINGS)}")

    # Contract type distribution
    type_counts: dict[str, int] = {}
    for v in contracts.values():
        ct = v["contract_type"]
        type_counts[ct] = type_counts.get(ct, 0) + 1
    print("\n  Contract type distribution:")
    for ct, count in sorted(type_counts.items(), key=lambda x: -x[1]):
        print(f"    {ct:20s}: {count}")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(contracts, f, indent=2, ensure_ascii=False)

    print(f"\nWrote {len(contracts)} records to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
