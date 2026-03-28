"""
main.py
=======
5-tab Streamlit UI for the Contract Intelligence Engine.

Tabs:
  1. Clause Extraction   — table + source viewer + explanation + legal memo
  2. Ask a Question      — RAG QA with source citation
  3. Risk Dashboard      — risk score + flags + obligation matrix
  4. Evaluation Metrics  — P/R/F1 vs CUAD ground truth
  5. Contract Intelligence — heatmap + portfolio query + graph + communities

Run:
    streamlit run app/main.py
"""

import sys
import json
from pathlib import Path
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Contract Intelligence Engine",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Load metadata (always available — no API needed) ─────────────────────────
@st.cache_data
def load_metadata() -> dict:
    p = ROOT / "metadata" / "contracts.json"
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        return json.load(f)

@st.cache_data
def load_selected_ids() -> list[str]:
    p = ROOT / "metadata" / "selected_contracts.json"
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return json.load(f)

metadata     = load_metadata()
selected_ids = load_selected_ids()

# Which contracts have cached extractions?
def get_cached_ids() -> list[str]:
    cache_dir = ROOT / "cache"
    if not cache_dir.exists():
        return []
    return [f.stem.replace("_clauses", "") for f in cache_dir.glob("*_clauses.json")]

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("⚖️ Contract Intelligence")
st.sidebar.markdown("---")

cached_ids = get_cached_ids()
available  = cached_ids if cached_ids else selected_ids[:5]

if not available:
    st.sidebar.warning("No contracts available yet. Run pre_extract.py first.")
    st.stop()

# Friendly display names
def short_name(cid: str) -> str:
    parts = cid.split("_")
    company = parts[0][:20]
    for kw in ["AGREEMENT", "CONTRACT", "LICENSE", "DISTRIBUTION", "SERVICE"]:
        if kw in cid.upper():
            return f"{company} — {kw.title()}"
    return company

display_names = {cid: short_name(cid) for cid in available}

selected_contract = st.sidebar.selectbox(
    "Select Contract",
    options=available,
    format_func=lambda x: display_names.get(x, x[:40]),
)

contract_meta = metadata.get(selected_contract, {})

# Contract info card in sidebar
if contract_meta:
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Contract Details**")
    st.sidebar.markdown(f"**Type:** {contract_meta.get('contract_type', 'Unknown')}")
    st.sidebar.markdown(f"**Words:** {contract_meta.get('word_count', 0):,}")
    if contract_meta.get("effective_date"):
        st.sidebar.markdown(f"**Date:** {contract_meta['effective_date']}")
    if contract_meta.get("parties"):
        parties = contract_meta["parties"]
        if parties:
            st.sidebar.markdown(f"**Party:** {parties[0][:30]}")

# File upload
st.sidebar.markdown("---")
uploaded = st.sidebar.file_uploader(
    "Upload a contract (TXT)",
    type=["txt"],
    help="Upload your own contract to analyze",
)
if uploaded:
    st.sidebar.success(f"Uploaded: {uploaded.name}")

# ── Helper: load clauses as dicts ────────────────────────────────────────────

def load_clauses_dict(contract_id: str) -> list[dict] | None:
    """Load cached ClauseResult list as dicts. Returns None if not cached."""
    p = ROOT / "cache" / f"{contract_id}_clauses.json"
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)

def dicts_to_clause_results(clauses_raw: list[dict]):
    """Convert list of dicts to list of ClauseResult objects."""
    from app.extraction import ClauseResult
    results = []
    for c in clauses_raw:
        try:
            results.append(ClauseResult(**c))
        except Exception:
            pass
    return results

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📋 Clause Extraction",
    "💬 Ask a Question",
    "⚠️ Risk Dashboard",
    "📊 Evaluation Metrics",
    "🔗 Contract Intelligence",
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — CLAUSE EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.header("Clause Extraction")
    col_title, col_btn = st.columns([4, 1])
    with col_title:
        st.markdown(f"**Contract:** `{selected_contract[:70]}`")
    with col_btn:
        extract_btn = st.button("⚡ Extract Clauses", type="primary", use_container_width=True)

    if extract_btn:
        with st.spinner("Extracting 12 clauses in parallel (~8s)..."):
            from app.extraction import get_clauses_sync
            try:
                clause_objs = get_clauses_sync(selected_contract)
                clauses_raw = [c.model_dump() for c in clause_objs]
                st.session_state[f"clauses_{selected_contract}"] = clauses_raw
                st.success("Extraction complete.")
            except Exception as e:
                st.error(f"Extraction failed: {e}")
                clauses_raw = None

    clauses_raw = (
        st.session_state.get(f"clauses_{selected_contract}")
        or load_clauses_dict(selected_contract)
    )

    if clauses_raw is None:
        st.info("This contract has not been extracted yet. Click **Extract Clauses** to run (~8s).")
        st.stop()

    # ── Extraction table ──────────────────────────────────────────────────
    st.subheader("Extracted Clauses")

    severity_colors = {"CRITICAL": "🔴", "HIGH": "🟠", "MEDIUM": "🟡", "LOW": "🔵", "OK": "🟢"}

    from app.config import CLAUSE_CATEGORIES
    rows = []
    for c in clauses_raw:
        info    = CLAUSE_CATEGORIES.get(c["clause_type"], {})
        risk_if = info.get("risk_if_present") if c["present"] else info.get("risk_if_absent")
        risk_emoji = severity_colors.get(risk_if, "🟢") if risk_if else "🟢"
        rows.append({
            "Clause":         c["clause_type"],
            "Present":        "✅ Yes" if c["present"] else "❌ No",
            "Confidence":     c.get("confidence", "—"),
            "Risk":           f"{risk_emoji} {risk_if}" if risk_if else "🟢 OK",
            "Extracted Text": (c.get("extracted_text") or "—")[:120],
        })

    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, height=420)

    # ── Clause detail viewer ──────────────────────────────────────────────
    st.subheader("Clause Detail")
    clause_options = [c["clause_type"] for c in clauses_raw]
    selected_clause_name = st.selectbox("Select a clause to inspect", clause_options)
    selected_clause = next((c for c in clauses_raw if c["clause_type"] == selected_clause_name), None)

    if selected_clause:
        col_left, col_right = st.columns([1, 1])
        with col_left:
            st.markdown(f"**Present:** {'✅ Yes' if selected_clause['present'] else '❌ No'}")
            st.markdown(f"**Confidence:** {selected_clause.get('confidence', '—')}")
            st.markdown("**Definition:**")
            defn = CLAUSE_CATEGORIES.get(selected_clause_name, {}).get("definition", "—")
            st.caption(defn)

        with col_right:
            if selected_clause.get("extracted_text"):
                st.markdown("**Extracted Text (verbatim):**")
                st.success(selected_clause["extracted_text"])
                if selected_clause.get("char_start") is not None:
                    st.caption(f"Source: chars {selected_clause['char_start']}–{selected_clause['char_end']}")
            else:
                st.markdown("**Extracted Text:**")
                st.warning("Clause not found in this contract.")

        if selected_clause.get("explanation"):
            st.markdown("**What this means for the signing party:**")
            st.info(f"💡 {selected_clause['explanation']}")

    # ── "What Would a Lawyer Say?" memo ──────────────────────────────────
    st.markdown("---")
    memo_col, _ = st.columns([2, 1])
    with memo_col:
        lawyer_btn = st.button("🧑‍⚖️ What Would a Lawyer Say?", use_container_width=True)

    if lawyer_btn:
        with st.spinner("Generating legal review memo..."):
            from app.config import OPENROUTER_API_KEY, OPENROUTER_BASE_URL, PRIMARY_MODEL
            from openai import OpenAI

            # Build a clause summary for the prompt
            present_clauses = [c["clause_type"] for c in clauses_raw if c["present"]]
            absent_clauses  = [c["clause_type"] for c in clauses_raw if not c["present"]]
            extracts = [
                f"- {c['clause_type']}: {c['extracted_text'][:200]}"
                for c in clauses_raw if c["present"] and c.get("extracted_text")
            ]

            memo_prompt = f"""You are a senior commercial attorney reviewing a contract.

Contract: {selected_contract}

PRESENT CLAUSES ({len(present_clauses)}):
{chr(10).join(present_clauses)}

ABSENT CLAUSES ({len(absent_clauses)}):
{chr(10).join(absent_clauses)}

KEY EXTRACTED TEXT:
{chr(10).join(extracts[:6])}

Write a short privileged attorney review memo covering:
1. Nature of the agreement (1 sentence)
2. Top 3 legal risks (bullet points, cite absent/present clauses)
3. Top 3 negotiation points before signing (bullet points)

End with: "This memo is generated by an AI system and does not constitute legal advice."
Keep it under 300 words."""

            try:
                client = OpenAI(base_url=OPENROUTER_BASE_URL, api_key=OPENROUTER_API_KEY)
                response = client.chat.completions.create(
                    model=PRIMARY_MODEL,
                    messages=[{"role": "user", "content": memo_prompt}],
                    temperature=0.3,
                    max_tokens=600,
                )
                memo_text = response.choices[0].message.content.strip()
            except Exception as e:
                memo_text = f"Memo generation failed: {e}"

        with st.expander("📄 Legal Review Memo", expanded=True):
            st.markdown("**PRIVILEGED AND CONFIDENTIAL — ATTORNEY REVIEW MEMO**")
            st.markdown("---")
            st.markdown(memo_text)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — ASK A QUESTION
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.header("Ask a Question")
    st.markdown(f"*Asking about:* `{selected_contract[:60]}`")

    from app.qa import SUGGESTED_QUESTIONS
    st.markdown("**Suggested questions:**")
    cols = st.columns(2)
    for i, q in enumerate(SUGGESTED_QUESTIONS[:6]):
        with cols[i % 2]:
            if st.button(q, key=f"sq_{i}", use_container_width=True):
                st.session_state["qa_question"] = q

    question = st.text_input(
        "Or type your own question:",
        value=st.session_state.get("qa_question", ""),
        placeholder="What jurisdiction governs this contract?",
    )

    ask_btn = st.button("🔍 Ask", type="primary")

    if ask_btn and question:
        clauses_for_qa     = load_clauses_dict(selected_contract)
        cached_clause_objs = dicts_to_clause_results(clauses_for_qa) if clauses_for_qa else None

        from app.qa import ask_question_sync
        from app.ingestion import is_embedder_loaded

        result = None
        timing = None

        embedder_was_loaded = is_embedder_loaded()
        embed_slot = st.empty()
        if not embedder_was_loaded:
            embed_slot.markdown(
                '<p style="color:#FF4B4B; font-weight:bold;">⏳ Loading embedding model (MiniLM-L6-v2) — first call only, ~15-20s...</p>',
                unsafe_allow_html=True,
            )

        with st.status("Processing question...", expanded=True) as status:
            status_placeholder = st.empty()

            def update_status(msg: str):
                status_placeholder.markdown(f"⏳ {msg}")

            try:
                update_status("Hybrid BM25 + semantic retrieval...")
                result, timing = ask_question_sync(
                    question, selected_contract, cached_clause_objs,
                    status_callback=update_status,
                )
                status.update(label=f"Done in {timing['total_s']}s", state="complete", expanded=False)
                # Update embedding slot: red → green after first load completes
                if not embedder_was_loaded:
                    embed_slot.markdown(
                        '<p style="color:#00C851; font-weight:bold;">✅ Embedding model loaded</p>',
                        unsafe_allow_html=True,
                    )
            except Exception as e:
                status.update(label="Failed", state="error", expanded=True)
                st.error(f"QA failed: {e}")

        if result and timing:
            # Timing breakdown
            t1, t2, t3, t4 = st.columns(4)
            t1.metric("🔍 Retrieval",     f"{timing['retrieval_s']}s",    help="BM25 + semantic + RRF fusion")
            t2.metric("🔗 Graph-guided",  f"{timing['graph_guided_s']}s", help="Clause char-range seeding")
            llm_note = " (model cold-start)" if timing['llm_s'] > 60 else ""
            t3.metric("🤖 LLM",           f"{timing['llm_s']}s{llm_note}", help="Qwen2.5-72B via OpenRouter — first call warms up the model endpoint (~60-180s). Subsequent calls: 15-25s.")
            t4.metric("📄 Chunks used",   str(timing["chunks_retrieved"]), help="Top-k contract sections sent to LLM")

            st.markdown("### Answer")
            st.success(result.answer)

            if result.sources:
                st.markdown("### Sources")
                with st.expander("📄 View retrieved contract sections", expanded=False):
                    for src in result.sources[:3]:
                        st.markdown(f"**Chunk {src.chunk_index}** | chars {src.char_start:,}–{src.char_end:,}")
                        st.text(src.text[:500])
                        st.markdown("---")

        if "qa_history" not in st.session_state:
            st.session_state["qa_history"] = []
        if result:
            # Save full Q&A — not just the question
            st.session_state["qa_history"].append({
                "q":       question,
                "answer":  result.answer,
                "sources": result.sources,
                "timing":  timing,
                "contract": selected_contract[:50],
            })

    # ── Q&A History — full answers in expandable dropdowns ────────────────────
    if st.session_state.get("qa_history"):
        st.markdown("---")
        st.markdown("**Previous Questions**")
        for item in reversed(st.session_state["qa_history"][-10:]):
            with st.expander(f"❓ {item['q']}", expanded=False):
                st.caption(f"Contract: `{item['contract']}`")
                if item.get("timing"):
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Retrieval", f"{item['timing']['retrieval_s']}s")
                    c2.metric("LLM",       f"{item['timing']['llm_s']}s")
                    c3.metric("Total",     f"{item['timing']['total_s']}s")
                st.success(item["answer"])
                if item.get("sources"):
                    with st.expander("📄 Sources", expanded=False):
                        for src in item["sources"][:3]:
                            st.markdown(f"**Chunk {src.chunk_index}** | chars {src.char_start:,}–{src.char_end:,}")
                            st.text(src.text[:400])
                            st.markdown("---")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — RISK DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.header("Risk Dashboard")

    clauses_for_risk = load_clauses_dict(selected_contract)

    if not clauses_for_risk:
        st.info("Extract this contract first (Tab 1) to see the risk dashboard.")
    else:
        from app.risk import get_risk_report, build_obligation_matrix
        clause_objs  = dicts_to_clause_results(clauses_for_risk)
        report       = get_risk_report(selected_contract, clause_objs)
        score        = report.score
        flags        = report.flags

        # ── Risk Score widget ─────────────────────────────────────────────────
        score_col, summary_col = st.columns([1, 3])

        with score_col:
            color_map = {"RED": "#FF4B4B", "ORANGE": "#FFA500", "YELLOW": "#FFD700", "GREEN": "#00C851"}
            hex_color = color_map.get(report.color, "#FF4B4B")
            st.markdown(
                f"""
                <div style="text-align:center; padding:20px; border-radius:12px;
                            background:{hex_color}22; border:2px solid {hex_color};">
                    <div style="font-size:56px; font-weight:bold; color:{hex_color};">{score}</div>
                    <div style="font-size:16px; color:{hex_color};">{report.emoji} {report.color} RISK</div>
                    <div style="font-size:12px; color:#888; margin-top:4px;">out of 100</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with summary_col:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("🔴 Critical", len(report.critical_flags))
            c2.metric("🟠 High",     len(report.high_flags))
            c3.metric("🟡 Medium",   len(report.medium_flags))
            c4.metric("🔵 Low",      len(report.low_flags))
            st.caption(
                "Score = 50 (baseline) − 15 per CRITICAL − 10 per HIGH − 5 per MEDIUM − 2 per LOW "
                "+ 3 per protective clause present. Clamped to [0, 100]."
            )

        st.markdown("---")

        # ── Risk flags ────────────────────────────────────────────────────────
        st.subheader("Risk Flags")

        severity_style = {
            "CRITICAL": ("🔴", "#FF4B4B"),
            "HIGH":     ("🟠", "#FFA500"),
            "MEDIUM":   ("🟡", "#FFD700"),
            "LOW":      ("🔵", "#4B9EFF"),
        }

        for flag in flags:
            emoji_s, color_s = severity_style.get(flag.severity, ("⚪", "#888"))
            compound_badge = " *(compound risk)*" if flag.is_compound else ""
            remediation_html = (
                f'<br/><span style="color:#aaa; font-size:11px;">💊 {flag.remediation}</span>'
                if flag.remediation else ""
            )
            st.markdown(
                f"""
                <div style="padding:12px; margin:6px 0; border-left:4px solid {color_s};
                            background:{color_s}11; border-radius:4px;">
                    <strong>{emoji_s} {flag.severity}</strong> — {flag.clause}{compound_badge}<br/>
                    <span style="color:#ccc;">{flag.flag}</span>
                    {remediation_html}
                </div>
                """,
                unsafe_allow_html=True,
            )

        # ── Obligation Matrix ─────────────────────────────────────────────────
        st.markdown("---")
        st.subheader("Obligation Matrix")

        obligation_rows = build_obligation_matrix(clause_objs)
        df_obl = pd.DataFrame(obligation_rows)

        status_colors = {
            "ASSIGNED":    "🔴",
            "UNCAPPED":    "🔴",
            "LOCKED IN":   "🟠",
            "RESTRICTED":  "🟡",
            "NOT REQUIRED":"🟡",
            "NO AUDIT":    "🔵",
            "capped":      "🟢",
            "retained":    "🟢",
            "can exit":    "🟢",
            "required":    "🟢",
            "can audit":   "🟢",
            "none":        "🟢",
        }
        df_obl["Status"] = df_obl["Status"].apply(lambda s: f"{status_colors.get(s, '⚪')} {s}")
        st.dataframe(df_obl[["Obligation", "Status", "Note"]], use_container_width=True, hide_index=True)

        # ── Clause quick reference ────────────────────────────────────────────
        st.markdown("---")
        st.subheader("Clause Status Quick Reference")
        ref_rows = [{"Clause": c["clause_type"], "Present": "✅" if c["present"] else "❌"} for c in clauses_for_risk]
        st.dataframe(pd.DataFrame(ref_rows), use_container_width=True, hide_index=True, height=200)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — EVALUATION METRICS
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.header("Evaluation Metrics")
    st.markdown("Comparing extractions against **CUAD expert annotations** (13,000+ human labels).")
    st.markdown(
        "> *'Most demos claim accuracy. I measured mine — against 13,000 lawyer annotations.'*"
    )

    eval_btn = st.button("▶ Run Evaluation", type="primary")

    if eval_btn or st.session_state.get("eval_report"):
        if eval_btn:
            with st.spinner("Evaluating extracted clauses vs CUAD ground truth..."):
                from app.evaluation import evaluate_batch
                try:
                    report_eval = evaluate_batch(max_contracts=62)
                    st.session_state["eval_report"] = report_eval
                except Exception as e:
                    st.error(f"Evaluation failed: {e}")
                    report_eval = None
        else:
            report_eval = st.session_state.get("eval_report")

        if report_eval:
            rows_eval = []
            for name, m in report_eval.clause_metrics.items():
                rows_eval.append({
                    "Clause":        name,
                    "Precision":     round(m.precision, 2),
                    "Recall":        round(m.recall, 2),
                    "F1":            round(m.presence_f1, 2),
                    "Presence Acc":  round(m.presence_accuracy, 2),
                    "Extract F1":    round(m.extraction_f1, 2),
                })

            df_eval = pd.DataFrame(rows_eval)
            macro_f1  = round(report_eval.macro_presence_f1, 2)
            macro_acc = round(report_eval.macro_presence_accuracy, 2)
            macro_ext = round(report_eval.macro_extraction_f1, 2)
            n_eval    = report_eval.contracts_evaluated

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Macro Presence F1",  f"{macro_f1:.2f}",  help="Average F1 across 12 clause types (presence)")
            m2.metric("Presence Accuracy",  f"{macro_acc:.2f}", help="Correct present/absent calls")
            m3.metric("Extraction F1",      f"{macro_ext:.2f}", help="SQuAD-style token F1 on extracted text")
            m4.metric("Contracts Evaluated",str(n_eval),         help="Contracts with CUAD ground truth + cached extraction")

            st.caption("Published zero-shot LLM baseline on CUAD: ~55–65% F1. Fine-tuned DeBERTa: ~85% F1.")
            st.markdown("---")

            fig = go.Figure()
            fig.add_trace(go.Bar(name="Precision",    x=df_eval["Clause"], y=df_eval["Precision"],    marker_color="#4B9EFF"))
            fig.add_trace(go.Bar(name="Recall",       x=df_eval["Clause"], y=df_eval["Recall"],       marker_color="#00C851"))
            fig.add_trace(go.Bar(name="Presence F1",  x=df_eval["Clause"], y=df_eval["F1"],           marker_color="#FFA500"))
            fig.add_trace(go.Bar(name="Extract F1",   x=df_eval["Clause"], y=df_eval["Extract F1"],   marker_color="#FF4B4B"))
            fig.update_layout(
                barmode="group",
                title="Precision / Recall / F1 by Clause Type",
                xaxis_tickangle=-35,
                yaxis=dict(range=[0, 1], title="Score"),
                height=420,
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
                plot_bgcolor="#0e1117",
                paper_bgcolor="#0e1117",
                font_color="#fafafa",
            )
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("Per-Clause Metrics")
            st.dataframe(df_eval, use_container_width=True, hide_index=True)
    else:
        st.info("Click **Run Evaluation** to compute real P/R/F1 scores against CUAD ground truth.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — CONTRACT INTELLIGENCE
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.header("Contract Intelligence")
    st.markdown("Portfolio-level analysis across all pre-extracted contracts.")

    intel_tab1, intel_tab2, intel_tab3 = st.tabs([
        "🗺️ Heatmap", "🔍 Portfolio Query", "🔗 Graph & Communities"
    ])

    # ── Heatmap ───────────────────────────────────────────────────────────
    with intel_tab1:
        st.subheader("Contract × Clause Presence Heatmap")

        heatmap_mode = st.radio(
            "Data source",
            ["Ground Truth (408 contracts, instant)", "Extracted (pre-cached only)"],
            horizontal=True,
        )

        from app.evaluation import get_ground_truth_heatmap, get_extracted_heatmap
        from app.config import CLAUSE_NAMES

        if "Ground Truth" in heatmap_mode:
            ids, clauses_h, matrix = get_ground_truth_heatmap()
            title = f"Ground Truth Clause Presence — {len(ids)} contracts (CUAD expert annotations)"
        else:
            ids, clauses_h, matrix = get_extracted_heatmap()
            title = f"Extracted Clause Presence — {len(ids)} pre-cached contracts"

        if ids and matrix:
            # Encode: True=1, False=0, None=0.5
            def encode(v):
                if v is True:
                    return 1
                if v is False:
                    return 0
                return 0.5

            z_vals       = [[encode(v) for v in row] for row in matrix]
            short_labels = [cid.split("_")[0][:15] for cid in ids]

            # Limit to first 50 for readability
            if len(short_labels) > 50:
                z_vals       = z_vals[:50]
                short_labels = short_labels[:50]

            fig_heat = go.Figure(data=go.Heatmap(
                z=z_vals,
                x=clauses_h,
                y=short_labels,
                colorscale=[[0, "#FF4B4B"], [0.5, "#888888"], [1, "#00C851"]],
                showscale=False,
                hoverongaps=False,
            ))
            fig_heat.update_layout(
                title=title,
                xaxis_tickangle=-40,
                height=520,
                plot_bgcolor="#0e1117",
                paper_bgcolor="#0e1117",
                font_color="#fafafa",
            )
            st.plotly_chart(fig_heat, use_container_width=True)
            st.caption("Green = Present | Red = Absent | Gray = No ground truth data")
        else:
            st.warning("No data available for this heatmap view.")

    # ── Portfolio Query ───────────────────────────────────────────────────
    with intel_tab2:
        st.subheader("Portfolio Natural Language Query")
        st.markdown(
            "Filter all pre-extracted contracts by clause conditions. "
            "**No LLM needed** — instant, pure Python."
        )

        st.markdown("**Example queries:**")
        example_queries = [
            "contracts with no liability cap and IP assignment",
            "contracts with auto-renewal but no termination for convenience",
            "contracts with revenue sharing",
            "contracts with governing law present",
            "contracts with no audit rights",
        ]
        for eq in example_queries:
            if st.button(f'"{eq}"', key=f"pq_{eq}"):
                st.session_state["portfolio_query"] = eq

        pq = st.text_input(
            "Enter query:",
            value=st.session_state.get("portfolio_query", ""),
            placeholder="contracts with no liability cap and IP assignment",
        )

        if st.button("🔍 Search Portfolio", type="primary") and pq:
            # Pure Python NL query parser — no LLM
            from app.config import CLAUSE_NAMES

            # Map query keywords to clause names
            CLAUSE_KEYWORDS = {
                "liability cap":               "Cap On Liability",
                "cap on liability":            "Cap On Liability",
                "uncapped":                    "Uncapped Liability",
                "termination for convenience": "Termination For Convenience",
                "termination":                 "Termination For Convenience",
                "auto-renewal":                "Renewal Term",
                "auto renewal":                "Renewal Term",
                "renewal":                     "Renewal Term",
                "ip assignment":               "Ip Ownership Assignment",
                "intellectual property":       "Ip Ownership Assignment",
                "ip ownership":                "Ip Ownership Assignment",
                "governing law":               "Governing Law",
                "jurisdiction":                "Governing Law",
                "audit rights":                "Audit Rights",
                "audit":                       "Audit Rights",
                "non-compete":                 "Non-Compete",
                "non compete":                 "Non-Compete",
                "revenue sharing":             "Revenue/Profit Sharing",
                "profit sharing":              "Revenue/Profit Sharing",
                "anti-assignment":             "Anti-Assignment",
                "change of control":           "Change Of Control",
                "insurance":                   "Insurance",
            }

            pq_lower = pq.lower()

            # Detect must-be-present and must-be-absent clauses
            must_present = []
            must_absent  = []

            for keyword, clause_name in CLAUSE_KEYWORDS.items():
                if keyword not in pq_lower:
                    continue
                # Check if "no" or "without" or "absent" precedes this keyword
                idx = pq_lower.find(keyword)
                context_before = pq_lower[max(0, idx-15):idx]
                if any(neg in context_before for neg in ["no ", "without ", "absent ", "missing ", "lack"]):
                    if clause_name not in must_absent:
                        must_absent.append(clause_name)
                else:
                    if clause_name not in must_present:
                        must_present.append(clause_name)

            if not must_present and not must_absent:
                st.warning("Could not parse query. Try: 'contracts with no liability cap'")
            else:
                # Load all cached contracts and filter
                all_cached = get_cached_ids()
                matches = []

                from app.risk import get_risk_report

                for cid in all_cached:
                    clauses_d = load_clauses_dict(cid)
                    if not clauses_d:
                        continue
                    clause_presence = {c["clause_type"]: c["present"] for c in clauses_d}

                    present_ok = all(clause_presence.get(c, False) for c in must_present)
                    absent_ok  = all(not clause_presence.get(c, False) for c in must_absent)

                    if present_ok and absent_ok:
                        objs    = dicts_to_clause_results(clauses_d)
                        rpt     = get_risk_report(cid, objs)
                        matches.append({
                            "Contract":   cid.split("_")[0][:30],
                            "Risk Score": rpt.score,
                            "Risk Band":  f"{rpt.emoji} {rpt.color}",
                            "Matching":   ", ".join(
                                [f"{c} ✅" for c in must_present] +
                                [f"{c} ❌" for c in must_absent]
                            ),
                        })

                if matches:
                    st.markdown(f"### {len(matches)} Matching Contracts")
                    df_matches = pd.DataFrame(matches).sort_values("Risk Score")
                    st.dataframe(df_matches, use_container_width=True, hide_index=True)
                    if must_present:
                        st.caption(f"Must have: {', '.join(must_present)}")
                    if must_absent:
                        st.caption(f"Must NOT have: {', '.join(must_absent)}")
                else:
                    st.info("No contracts match this query across the pre-cached set.")

    # ── Graph & Communities ───────────────────────────────────────────────
    with intel_tab3:
        st.subheader("Contract Graph & Community Detection")

        col_graph, col_communities = st.columns([3, 2])

        with col_graph:
            st.markdown("**Per-Contract Obligation Graph**")
            st.markdown(
                "*Nodes:* parties, jurisdictions, clause types  \n"
                "*Edges:* obligations (who owes what to whom)"
            )

            from app.graph import load_cached_entities, extract_entities, build_contract_graph, render_pyvis, render_pyvis_fullscreen

            entities = load_cached_entities(selected_contract)

            if entities is None:
                build_graph_btn = st.button("🔗 Build Graph for This Contract", type="primary")
                if build_graph_btn:
                    clauses_for_graph = load_clauses_dict(selected_contract)
                    if clauses_for_graph:
                        with st.spinner("Extracting entities via Qwen2.5-72B (~3s)..."):
                            try:
                                entities = extract_entities(selected_contract, clauses_for_graph)
                                st.success("Entities extracted.")
                            except Exception as e:
                                st.error(f"Entity extraction failed: {e}")
                    else:
                        st.warning("Extract clauses first (Tab 1).")
                else:
                    st.info("Click **Build Graph** to extract parties, jurisdiction, and obligations from this contract.")

            if entities:
                clauses_for_graph = load_clauses_dict(selected_contract) or []
                G = build_contract_graph(selected_contract, entities, clauses_for_graph)

                st.caption(
                    f"**{entities.get('party_a','?')}** ↔ **{entities.get('party_b','?')}** | "
                    f"Jurisdiction: {entities.get('jurisdiction','Unknown')} | "
                    f"{G.number_of_nodes()} nodes, {G.number_of_edges()} edges"
                )
                st.components.v1.html(render_pyvis(G, height="400px"), height=420, scrolling=False)

                if st.button("🔲 Open Full-Screen Graph", key="graph_fullscreen_btn"):
                    st.session_state["_fs_graph_contract"] = selected_contract

        # ── Full-screen graph dialog (outside columns) ─────────────────────────
        if st.session_state.get("_fs_graph_contract") == selected_contract:
            from app.graph import load_cached_entities, build_contract_graph, render_pyvis_fullscreen

            @st.dialog("Contract Obligation Graph", width="large")
            def _graph_dialog():
                ents = load_cached_entities(selected_contract)
                if ents:
                    clz  = load_clauses_dict(selected_contract) or []
                    G2   = build_contract_graph(selected_contract, ents, clz)
                    st.components.v1.html(render_pyvis_fullscreen(G2), height=680, scrolling=False)
                else:
                    st.warning("No entity data — build the graph first.")
                # Streamlit's dialog already has an X button — no close button needed

            _graph_dialog()
            del st.session_state["_fs_graph_contract"]

        with col_communities:
            st.markdown("**Discovered Contract Clusters**")
            st.markdown("Leiden algorithm — clause presence similarity.")

            from app.graph import load_communities

            communities = load_communities()

            if communities:
                for c in communities[:5]:
                    risk_color = {"LOW": "#00C851", "MEDIUM": "#FFD700", "HIGH": "#FFA500"}.get(c["risk_band"], "#888")
                    st.markdown(
                        f"""
                        <div style="padding:10px; margin:6px 0; border-left:3px solid {risk_color};
                                    background:{risk_color}11; border-radius:4px;">
                            <strong>{c['risk_emoji']} {c['name']}</strong>
                            <span style="font-size:11px; color:#aaa;"> ({c['count']} contracts)</span><br/>
                            <span style="font-size:11px; color:#aaa;">
                                Avg risk score: {c['avg_score']} |
                                Top clauses: {', '.join(c.get('top_clauses', [])[:2])}
                            </span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                st.info("Run `python scripts/build_graph.py` to detect communities across all 62 contracts.")
                st.caption("Uses Leiden algorithm on Jaccard clause-similarity graph.")
