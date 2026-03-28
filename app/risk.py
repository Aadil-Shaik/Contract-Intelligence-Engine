"""
risk.py
=======
Pure Python, zero API calls.
- 12 individual clause risk rules
- 4 compound risk detections
- Remediation text for CRITICAL/HIGH
- Contract risk score 0-100 with color band
"""

from dataclasses import dataclass, field
from typing import Optional

from app.config import (
    CLAUSE_NAMES,
    SEVERITY_WEIGHTS,
    PROTECTIVE_CLAUSES,
    PROTECTIVE_CLAUSE_BONUS,
    RISK_SCORE_BANDS,
    COMPOUND_RISKS,
    REMEDIATION_TEXT,
    CLAUSE_CATEGORIES,
)
from app.extraction import ClauseResult


# ──────────────────────────────────────────────────────────────────────────────
# Data classes
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class RiskFlag:
    rule_name:    str
    clause:       str
    severity:     str          # CRITICAL | HIGH | MEDIUM | LOW
    flag:         str          # short description shown in UI
    remediation:  Optional[str] = None
    is_compound:  bool = False


@dataclass
class RiskReport:
    contract_id:    str
    score:          int                    # 0-100
    color:          str                    # RED | ORANGE | YELLOW | GREEN
    emoji:          str                    # 🔴 🟠 🟡 🟢
    flags:          list[RiskFlag] = field(default_factory=list)
    clause_summary: dict[str, bool] = field(default_factory=dict)  # clause → present

    @property
    def critical_flags(self) -> list[RiskFlag]:
        return [f for f in self.flags if f.severity == "CRITICAL"]

    @property
    def high_flags(self) -> list[RiskFlag]:
        return [f for f in self.flags if f.severity == "HIGH"]

    @property
    def medium_flags(self) -> list[RiskFlag]:
        return [f for f in self.flags if f.severity == "MEDIUM"]

    @property
    def low_flags(self) -> list[RiskFlag]:
        return [f for f in self.flags if f.severity == "LOW"]


# ──────────────────────────────────────────────────────────────────────────────
# Individual clause rules
# ──────────────────────────────────────────────────────────────────────────────

def _individual_flags(clause_map: dict[str, bool]) -> list[RiskFlag]:
    """Apply the 12 individual clause rules. Returns triggered RiskFlags."""
    flags = []

    for clause_name, info in CLAUSE_CATEGORIES.items():
        present = clause_map.get(clause_name, False)

        # Risk if absent
        if info["risk_if_absent"] and not present:
            remediation = REMEDIATION_TEXT.get(clause_name)
            flags.append(RiskFlag(
                rule_name=f"{clause_name} absent",
                clause=clause_name,
                severity=info["risk_if_absent"],
                flag=_absent_flag_text(clause_name, info["risk_if_absent"]),
                remediation=remediation,
            ))

        # Risk if present
        if info["risk_if_present"] and present:
            flags.append(RiskFlag(
                rule_name=f"{clause_name} present",
                clause=clause_name,
                severity=info["risk_if_present"],
                flag=_present_flag_text(clause_name, info["risk_if_present"]),
                remediation=None,
            ))

    return flags


def _absent_flag_text(clause_name: str, severity: str) -> str:
    texts = {
        "Governing Law":               "No governing law clause — jurisdiction for disputes is undefined.",
        "Termination For Convenience": "No termination for convenience — cannot exit without cause.",
        "Cap On Liability":            "No cap on liability — unlimited financial exposure.",
        "Audit Rights":                "No audit rights — cannot verify counterparty's compliance.",
        "Anti-Assignment":             "No anti-assignment clause — contract can be transferred to a stranger without consent.",
        "Change Of Control":           "No change of control clause — no protection if counterparty is acquired.",
        "Insurance":                   "No insurance requirement — counterparty may be uninsured.",
    }
    return texts.get(clause_name, f"{clause_name} is absent — {severity} risk.")


def _present_flag_text(clause_name: str, severity: str) -> str:
    texts = {
        "Uncapped Liability":      "Explicitly uncapped liability — unlimited damages stated in contract text.",
        "Non-Compete":             "Non-compete present — review scope, geography, and post-term duration.",
        "Ip Ownership Assignment": "IP ownership assignment present — verify direction: who assigns IP to whom?",
        "Renewal Term":            "Auto-renewal present — verify notice period to prevent silent lock-in.",
        "Revenue/Profit Sharing":  "Revenue sharing present — verify audit rights to validate reported figures.",
    }
    return texts.get(clause_name, f"{clause_name} is present — {severity} risk.")


# ──────────────────────────────────────────────────────────────────────────────
# Compound risk detection
# ──────────────────────────────────────────────────────────────────────────────

def _compound_flags(clause_map: dict[str, bool]) -> list[RiskFlag]:
    """Detect dangerous clause combinations."""
    flags = []

    for rule in COMPOUND_RISKS:
        condition = rule["condition"]

        present_ok = all(clause_map.get(c, False) for c in condition.get("present", []))
        absent_ok  = all(not clause_map.get(c, False) for c in condition.get("absent", []))

        if present_ok and absent_ok:
            flags.append(RiskFlag(
                rule_name=rule["name"],
                clause="compound",
                severity=rule["severity"],
                flag=rule["flag"],
                remediation=rule.get("remediation"),
                is_compound=True,
            ))

    return flags


# ──────────────────────────────────────────────────────────────────────────────
# Risk score
# ──────────────────────────────────────────────────────────────────────────────

def _calculate_score(flags: list[RiskFlag], clause_map: dict[str, bool]) -> int:
    score = 50  # neutral baseline

    for flag in flags:
        if not flag.is_compound:  # compound flags don't double-count
            score += SEVERITY_WEIGHTS.get(flag.severity, 0)

    # Bonus for protective clauses present
    for clause in PROTECTIVE_CLAUSES:
        if clause_map.get(clause, False):
            score += PROTECTIVE_CLAUSE_BONUS

    return max(0, min(100, score))


def _score_to_band(score: int) -> tuple[str, str]:
    """Return (color, emoji) for a score."""
    for low, high, color, emoji in RISK_SCORE_BANDS:
        if low <= score <= high:
            return color, emoji
    return "RED", "🔴"


# ──────────────────────────────────────────────────────────────────────────────
# Main entry point
# ──────────────────────────────────────────────────────────────────────────────

def get_risk_report(contract_id: str, clauses: list[ClauseResult]) -> RiskReport:
    """
    Build a full RiskReport from a list of ClauseResults.
    Pure Python — no API calls.
    """
    clause_map = {c.clause_type: c.present for c in clauses}

    individual = _individual_flags(clause_map)
    compound   = _compound_flags(clause_map)
    all_flags  = individual + compound

    score = _calculate_score(individual, clause_map)  # compound don't affect score
    color, emoji = _score_to_band(score)

    return RiskReport(
        contract_id=contract_id,
        score=score,
        color=color,
        emoji=emoji,
        flags=all_flags,
        clause_summary=clause_map,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Obligation matrix helper (for Tab 3 UI)
# ──────────────────────────────────────────────────────────────────────────────

def build_obligation_matrix(clauses: list[ClauseResult]) -> list[dict]:
    """
    Build rows for the obligation matrix table.
    Returns list of {obligation, party_a, party_b, note} dicts.
    """
    rows = []

    clause_map = {c.clause_type: c for c in clauses}

    def _get(name: str) -> Optional[ClauseResult]:
        return clause_map.get(name)

    # IP Assignment — direction matters
    ip = _get("Ip Ownership Assignment")
    if ip and ip.present:
        rows.append({
            "Obligation": "IP Ownership",
            "Status": "ASSIGNED",
            "Note": "IP created under contract is assigned — check direction in extracted text.",
            "Severity": "HIGH",
        })
    else:
        rows.append({
            "Obligation": "IP Ownership",
            "Status": "retained",
            "Note": "No IP assignment — each party retains their own IP.",
            "Severity": "OK",
        })

    # Indemnification — note: not in our 12 clauses directly, skip
    # Cap on Liability
    cap = _get("Cap On Liability")
    rows.append({
        "Obligation": "Liability Cap",
        "Status": "capped" if (cap and cap.present) else "UNCAPPED",
        "Note": cap.extracted_text[:120] if (cap and cap.present and cap.extracted_text) else "No cap — unlimited exposure.",
        "Severity": "OK" if (cap and cap.present) else "CRITICAL",
    })

    # Termination
    term = _get("Termination For Convenience")
    rows.append({
        "Obligation": "Exit Right",
        "Status": "can exit" if (term and term.present) else "LOCKED IN",
        "Note": "Either party can terminate with notice." if (term and term.present) else "Cannot exit without cause.",
        "Severity": "OK" if (term and term.present) else "HIGH",
    })

    # Insurance
    ins = _get("Insurance")
    rows.append({
        "Obligation": "Insurance",
        "Status": "required" if (ins and ins.present) else "NOT REQUIRED",
        "Note": "Counterparty must maintain coverage." if (ins and ins.present) else "No insurance requirement.",
        "Severity": "OK" if (ins and ins.present) else "MEDIUM",
    })

    # Audit
    audit = _get("Audit Rights")
    rows.append({
        "Obligation": "Audit Rights",
        "Status": "can audit" if (audit and audit.present) else "NO AUDIT",
        "Note": "Right to inspect counterparty records." if (audit and audit.present) else "Cannot verify compliance.",
        "Severity": "OK" if (audit and audit.present) else "LOW",
    })

    # Non-compete
    nc = _get("Non-Compete")
    rows.append({
        "Obligation": "Non-Compete",
        "Status": "RESTRICTED" if (nc and nc.present) else "none",
        "Note": nc.extracted_text[:120] if (nc and nc.present and nc.extracted_text) else "No non-compete restrictions.",
        "Severity": "MEDIUM" if (nc and nc.present) else "OK",
    })

    return rows
