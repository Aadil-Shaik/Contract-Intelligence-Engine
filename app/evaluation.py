"""
evaluation.py
=============
Computes Precision, Recall, F1 against CUAD expert ground truth.
- Reads ground truth from metadata/contracts.json (clause_map per contract)
- Reads extracted results from cache/{contract_id}_clauses.json
- Presence accuracy: correct present/absent calls
- Token F1: SQuAD-style token overlap, best-span matching for multi-span annotations
- Aggregates macro-average F1 across all 12 clause types
Pure Python — zero API calls.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from app.config import CLAUSE_NAMES, METADATA_FILE, CACHE_DIR
from app.extraction import load_cached_clauses


# ──────────────────────────────────────────────────────────────────────────────
# Data classes
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class ClauseMetrics:
    clause_type:       str
    true_positives:    int = 0   # predicted present, actually present
    false_positives:   int = 0   # predicted present, actually absent
    true_negatives:    int = 0   # predicted absent, actually absent
    false_negatives:   int = 0   # predicted absent, actually present
    token_f1_scores:   list[float] = field(default_factory=list)  # one per TP contract

    @property
    def precision(self) -> float:
        denom = self.true_positives + self.false_positives
        return self.true_positives / denom if denom else 0.0

    @property
    def recall(self) -> float:
        denom = self.true_positives + self.false_negatives
        return self.true_positives / denom if denom else 0.0

    @property
    def presence_f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    @property
    def extraction_f1(self) -> float:
        """Average token F1 across all contracts where clause was present."""
        return sum(self.token_f1_scores) / len(self.token_f1_scores) if self.token_f1_scores else 0.0

    @property
    def presence_accuracy(self) -> float:
        total = self.true_positives + self.false_positives + self.true_negatives + self.false_negatives
        correct = self.true_positives + self.true_negatives
        return correct / total if total else 0.0


@dataclass
class EvaluationReport:
    contracts_evaluated: int
    clause_metrics:      dict[str, ClauseMetrics]  # clause_name → metrics

    @property
    def macro_presence_accuracy(self) -> float:
        vals = [m.presence_accuracy for m in self.clause_metrics.values()]
        return sum(vals) / len(vals) if vals else 0.0

    @property
    def macro_extraction_f1(self) -> float:
        vals = [m.extraction_f1 for m in self.clause_metrics.values()]
        return sum(vals) / len(vals) if vals else 0.0

    @property
    def macro_presence_f1(self) -> float:
        vals = [m.presence_f1 for m in self.clause_metrics.values()]
        return sum(vals) / len(vals) if vals else 0.0


# ──────────────────────────────────────────────────────────────────────────────
# Token F1 (SQuAD metric)
# ──────────────────────────────────────────────────────────────────────────────

def _tokenize(text: str) -> list[str]:
    """Lowercase and split on whitespace + punctuation."""
    import re
    return re.findall(r"\b\w+\b", text.lower())


def _token_f1(prediction: str, ground_truth: str) -> float:
    """
    Compute token-level F1 between prediction and ground truth.
    Standard SQuAD evaluation metric.
    """
    if not prediction or not ground_truth:
        return 0.0

    pred_tokens = _tokenize(prediction)
    gt_tokens   = _tokenize(ground_truth)

    if not pred_tokens or not gt_tokens:
        return 0.0

    pred_set = {}
    for t in pred_tokens:
        pred_set[t] = pred_set.get(t, 0) + 1

    gt_set = {}
    for t in gt_tokens:
        gt_set[t] = gt_set.get(t, 0) + 1

    # Count overlapping tokens (respect duplicates)
    common = sum(min(pred_set.get(t, 0), gt_set.get(t, 0)) for t in gt_set)

    if common == 0:
        return 0.0

    precision = common / len(pred_tokens)
    recall    = common / len(gt_tokens)
    return 2 * precision * recall / (precision + recall)


def _best_span_f1(prediction: str, ground_truth_spans: list[str]) -> float:
    """
    For multi-span CUAD annotations, take the best matching span.
    This is the correct SQuAD evaluation protocol — not average.
    """
    if not ground_truth_spans:
        return 0.0
    return max(_token_f1(prediction, span) for span in ground_truth_spans)


# ──────────────────────────────────────────────────────────────────────────────
# Per-contract evaluation
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_contract(
    contract_id: str,
    metadata: dict,
    metrics: dict[str, ClauseMetrics],
) -> bool:
    """
    Evaluate one contract. Updates metrics in-place.
    Returns True if evaluation was possible (cache + ground truth both present).
    """
    contract_meta = metadata.get(contract_id)
    if not contract_meta or not contract_meta.get("in_annotations"):
        return False

    clauses = load_cached_clauses(contract_id)
    if not clauses:
        return False

    clause_map_gt   = contract_meta["clause_map"]
    clause_map_pred = {c.clause_type: c for c in clauses}

    for clause_name in CLAUSE_NAMES:
        gt_info = clause_map_gt.get(clause_name, {})
        pred    = clause_map_pred.get(clause_name)

        if not gt_info.get("has_ground_truth"):
            continue  # skip — no ground truth for this clause in this contract

        gt_present   = gt_info.get("is_present", False)
        gt_answers   = gt_info.get("answers", [])
        pred_present = pred.present if pred else False

        m = metrics[clause_name]

        # Presence classification
        if pred_present and gt_present:
            m.true_positives += 1
        elif pred_present and not gt_present:
            m.false_positives += 1
        elif not pred_present and not gt_present:
            m.true_negatives += 1
        else:
            m.false_negatives += 1

        # Token F1 — only when both sides say it's present
        if pred_present and gt_present and pred and pred.extracted_text and gt_answers:
            f1 = _best_span_f1(pred.extracted_text, gt_answers)
            m.token_f1_scores.append(f1)

    return True


# ──────────────────────────────────────────────────────────────────────────────
# Batch evaluation
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_batch(
    contract_ids: Optional[list[str]] = None,
    max_contracts: Optional[int] = None,
) -> EvaluationReport:
    """
    Evaluate all cached contracts against CUAD ground truth.
    If contract_ids is None, evaluates all contracts with cached extractions.
    """
    with open(METADATA_FILE, encoding="utf-8") as f:
        metadata = json.load(f)

    if contract_ids is None:
        # All contracts that have a cache file
        cached_files = list(CACHE_DIR.glob("*_clauses.json"))
        contract_ids = [f.stem.replace("_clauses", "") for f in cached_files]

    if max_contracts:
        contract_ids = contract_ids[:max_contracts]

    # Initialize metrics for all 12 clauses
    metrics = {name: ClauseMetrics(clause_type=name) for name in CLAUSE_NAMES}

    evaluated = 0
    for contract_id in contract_ids:
        if evaluate_contract(contract_id, metadata, metrics):
            evaluated += 1

    return EvaluationReport(
        contracts_evaluated=evaluated,
        clause_metrics=metrics,
    )


def evaluate_single(contract_id: str) -> EvaluationReport:
    """Evaluate a single contract. Used in Tab 4 for per-contract metrics."""
    return evaluate_batch(contract_ids=[contract_id])


# ──────────────────────────────────────────────────────────────────────────────
# Ground truth heatmap data (zero LLM calls — from contracts.json directly)
# ──────────────────────────────────────────────────────────────────────────────

def get_ground_truth_heatmap(
    contract_ids: Optional[list[str]] = None,
) -> tuple[list[str], list[str], list[list[Optional[bool]]]]:
    """
    Returns (contract_ids, clause_names, matrix) where matrix[i][j] is:
      True  = clause j is present in contract i (ground truth)
      False = clause j is absent
      None  = no ground truth available

    Used to render the 408×12 ground truth heatmap in Tab 5 with zero API calls.
    """
    with open(METADATA_FILE, encoding="utf-8") as f:
        metadata = json.load(f)

    if contract_ids is None:
        contract_ids = list(metadata.keys())

    matrix = []
    for cid in contract_ids:
        row = []
        clause_map = metadata.get(cid, {}).get("clause_map", {})
        for clause_name in CLAUSE_NAMES:
            gt = clause_map.get(clause_name, {})
            if gt.get("has_ground_truth"):
                row.append(gt.get("is_present"))
            else:
                row.append(None)
        matrix.append(row)

    return contract_ids, CLAUSE_NAMES, matrix


def get_extracted_heatmap(
    contract_ids: Optional[list[str]] = None,
) -> tuple[list[str], list[str], list[list[Optional[bool]]]]:
    """
    Same shape as ground truth heatmap but sourced from cached extraction results.
    Only covers contracts that have been pre-extracted.
    None = not yet extracted.
    """
    if contract_ids is None:
        cached_files = list(CACHE_DIR.glob("*_clauses.json"))
        contract_ids = [f.stem.replace("_clauses", "") for f in cached_files]

    matrix = []
    valid_ids = []
    for cid in contract_ids:
        clauses = load_cached_clauses(cid)
        if clauses is None:
            continue
        clause_map = {c.clause_type: c.present for c in clauses}
        row = [clause_map.get(name) for name in CLAUSE_NAMES]
        matrix.append(row)
        valid_ids.append(cid)

    return valid_ids, CLAUSE_NAMES, matrix
