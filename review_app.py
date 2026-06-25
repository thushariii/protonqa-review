"""
review_app.py
-------------
Expert review UI for ProtonQA generated questions.
Standalone — no dependency on Elasticsearch or Ollama.
Works with local files (data/qa_output/) OR via direct upload,
so it can be deployed anywhere (Streamlit Cloud, ngrok, etc.)
and shared with reviewers who don't have access to your local data folder.

Run locally:    streamlit run review_app.py --server.port 8081
Deploy free:     push to GitHub -> share.streamlit.io -> New app
"""

import csv
import glob
import io
import json
import os

import pandas as pd
import streamlit as st

QA_OUTPUT_DIR = "data/qa_output"
REVIEW_DIR    = "data/review"
os.makedirs(REVIEW_DIR, exist_ok=True)

ANSWER_TYPES = [
    "numeric_measurement", "uncertainty_value", "numeric_range",
    "concentration", "physical_property", "temporal_duration",
    "count", "boolean_condition", "named_entity", "enumerated_list",
    "unit_conversion", "comparative", "procedural_step",
    "conditional_behaviour", "trend_based", "mechanism_description",
    "rationale", "location", "custom_other",
]


def save_state(session_file, decisions):
    with open(session_file, "w") as f:
        json.dump(decisions, f, indent=2)


def load_state(session_file):
    if os.path.exists(session_file):
        with open(session_file) as f:
            return json.load(f)
    return {}


def get_session_file(csv_name):
    stem = os.path.splitext(os.path.basename(csv_name))[0]
    return os.path.join(REVIEW_DIR, f"{stem}_session.json")


def export_approved(rows, decisions):
    approved = []
    for row in rows:
        qid = row["question_id"]
        if qid in decisions and decisions[qid]["status"] == "approved":
            d = decisions[qid]
            approved.append({
                "question_id":       qid,
                "question":          d.get("question",        row["question"]),
                "expected_answer":   d.get("expected_answer", str(row.get("expected_answer",""))),
                "answer_type":       d.get("answer_type",     row.get("answer_type","")),
                "expert_score":      d.get("score", ""),
                "original_question": row["question"],
                "tier":              row.get("tier",""),
                "doc_id":            row.get("doc_id",""),
                "page_number":       row.get("page_number",""),
                "exact_sentence":    row.get("exact_sentence",""),
                "verification_status": row.get("verification_status",""),
            })
    buf = io.StringIO()
    if approved:
        writer = csv.DictWriter(buf, fieldnames=list(approved[0].keys()))
        writer.writeheader()
        writer.writerows(approved)
    return buf.getvalue()


# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ProtonQA — Expert Review",
    page_icon="📋",
    layout="wide",
)

st.title("ProtonQA — Expert Question Review")
st.caption("Review auto-generated questions. Edit wording, score relevance, approve or reject.")

# ── Data source: upload OR local folder ───────────────────────────────────────
st.markdown("### 1. Load questions")

source_mode = st.radio(
    "Source",
    ["Upload a CSV", "Use a local file (only works when run on your own machine)"],
    horizontal=True,
)

rows = None
selected_name = None

if source_mode == "Upload a CSV":
    uploaded = st.file_uploader(
        "Upload the generated QA CSV (from qa_generator.py)",
        type=["csv"],
    )
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        rows = df.to_dict("records")
        selected_name = uploaded.name

    # Optional: resume a previous review session
    with st.expander("Resume a previous session (optional)"):
        session_upload = st.file_uploader(
            "Upload a previously saved session (.json)", type=["json"],
            key="session_upload",
        )
        if session_upload is not None:
            st.session_state["_resumed_decisions"] = json.load(session_upload)
            st.success("Session loaded — your previous edits and scores are restored.")

else:
    csv_files = sorted(glob.glob(os.path.join(QA_OUTPUT_DIR, "*.csv")))
    if not csv_files:
        st.warning(f"No CSV files found in `{QA_OUTPUT_DIR}/` on this machine.")
        st.stop()
    selected_file = st.selectbox(
        "Select generated QA file:",
        options=csv_files,
        format_func=lambda x: os.path.basename(x),
    )
    rows = pd.read_csv(selected_file).to_dict("records")
    selected_name = selected_file

if rows is None:
    st.info("Upload a CSV above to begin reviewing.")
    st.stop()

st.divider()

# ── Session state — decisions live entirely in memory + optional download ────
file_key = f"decisions_{selected_name}"
if file_key not in st.session_state:
    # Resume from uploaded session if provided, else start fresh
    st.session_state[file_key] = st.session_state.pop("_resumed_decisions", {})

decisions = st.session_state[file_key]

# Also persist to local disk when running locally (harmless no-op in the cloud
# since each cloud session has its own ephemeral filesystem)
session_file = get_session_file(selected_name)

# ── Filters ───────────────────────────────────────────────────────────────────
if "filter_tier" not in st.session_state:
    st.session_state.filter_tier = ["GOLD", "SILVER"]
if "filter_status" not in st.session_state:
    st.session_state.filter_status = "All"

st.markdown("### 2. Review")
col1, col2, col3 = st.columns([2, 2, 2])
with col1:
    filter_tier = st.multiselect(
        "Filter by tier",
        ["GOLD", "SILVER", "REVIEW"],
        default=st.session_state.filter_tier,
        key="filter_tier_widget",
    )
    st.session_state.filter_tier = filter_tier

with col2:
    filter_status = st.selectbox(
        "Show",
        ["All", "Pending only", "Approved only", "Rejected only"],
        index=["All","Pending only","Approved only","Rejected only"].index(
            st.session_state.filter_status),
        key="filter_status_widget",
    )
    st.session_state.filter_status = filter_status

filtered = []
for r in rows:
    if r.get("tier") not in filter_tier:
        continue
    status = decisions.get(str(r["question_id"]), {}).get("status", "pending")
    if filter_status == "Pending only"  and status != "pending":  continue
    if filter_status == "Approved only" and status != "approved": continue
    if filter_status == "Rejected only" and status != "rejected": continue
    filtered.append(r)

with col3:
    st.metric("Showing", f"{len(filtered)} questions")

total    = len(rows)
reviewed = sum(1 for r in rows if str(r["question_id"]) in decisions)
approved = sum(1 for d in decisions.values() if d.get("status") == "approved")
rejected = sum(1 for d in decisions.values() if d.get("status") == "rejected")

st.divider()
pc = st.columns(4)
pc[0].metric("Reviewed",  f"{reviewed}/{total}")
pc[1].metric("Approved",  approved)
pc[2].metric("Rejected",  rejected)
pc[3].metric("Pending",   total - reviewed)
st.progress(reviewed / total if total > 0 else 0)
st.divider()

if not filtered:
    st.info("No questions match the current filter.")
    st.stop()

if "card_idx" not in st.session_state:
    st.session_state.card_idx = 0
st.session_state.card_idx = min(st.session_state.card_idx, len(filtered) - 1)
idx = st.session_state.card_idx
row = filtered[idx]
qid = str(row["question_id"])

existing  = decisions.get(qid, {})
ex_status = existing.get("status", "pending")

tier_icon   = {"GOLD": "🥇", "SILVER": "🥈", "REVIEW": "🔍"}.get(row.get("tier",""), "")
status_icon = {"approved": "✅", "rejected": "❌", "pending": "⏳"}.get(ex_status, "⏳")

st.subheader(
    f"{status_icon}  Question {idx+1} of {len(filtered)}  "
    f"{tier_icon} {row.get('tier','')}  —  "
    f"{row.get('doc_id','')}  p.{row.get('page_number','')}"
)

with st.expander("📄 Source sentence (read only — context for the question)", expanded=True):
    st.info(str(row.get("exact_sentence", "No source sentence available")))
    st.caption(
        f"Verification: **{row.get('verification_status','')}**  |  "
        f"Auto usefulness: **{row.get('usefulness_score','')}**  |  "
        f"Auto tier: **{row.get('tier','')}**"
    )

q_key    = f"edit_q_{qid}"
a_key    = f"edit_a_{qid}"
type_key = f"edit_t_{qid}"
score_key= f"edit_score_{qid}"

if q_key not in st.session_state:
    st.session_state[q_key] = existing.get("question", row.get("question",""))
if a_key not in st.session_state:
    st.session_state[a_key] = existing.get("expected_answer", str(row.get("expected_answer","")))
if type_key not in st.session_state:
    st.session_state[type_key] = existing.get("answer_type", row.get("answer_type",""))
if score_key not in st.session_state:
    st.session_state[score_key] = existing.get("score", 3)

st.markdown("**✏️ Edit question:**")
edited_q = st.text_area(
    "Question", value=st.session_state[q_key],
    height=100, label_visibility="collapsed", key=q_key,
)

col_a, col_t = st.columns([2, 1])
with col_a:
    st.markdown("**✏️ Edit expected answer:**")
    edited_a = st.text_area(
        "Answer", value=st.session_state[a_key],
        height=68, label_visibility="collapsed", key=a_key,
    )
with col_t:
    st.markdown("**Answer type:**")
    type_options = ANSWER_TYPES
    cur_type = st.session_state[type_key]
    if cur_type not in type_options:
        type_options = [cur_type] + ANSWER_TYPES if cur_type else ANSWER_TYPES
    edited_type = st.selectbox(
        "Type", options=type_options,
        index=type_options.index(cur_type) if cur_type in type_options else 0,
        label_visibility="collapsed", key=type_key,
    )

st.markdown("**⭐ Expert score:**")
score_cols = st.columns(5)
score_labels = {1:"1 — Trivial", 2:"2 — Basic", 3:"3 — Relevant",
                4:"4 — Operational", 5:"5 — Critical"}
for s, label in score_labels.items():
    is_selected = st.session_state[score_key] == s
    if score_cols[s-1].button(label,
        type="primary" if is_selected else "secondary",
        key=f"score_btn_{qid}_{s}", use_container_width=True):
        st.session_state[score_key] = s
        st.rerun()
st.caption(f"Current score: **{st.session_state[score_key]}** — "
          f"{score_labels[st.session_state[score_key]]}")

if st.session_state[q_key] != row.get("question","") and row.get("question",""):
    with st.expander("Original auto-generated question"):
        st.caption(row.get("question",""))

st.divider()
btn_cols = st.columns([1, 1, 2, 1, 1])

def save_decision(status):
    decisions[qid] = {
        "status":          status,
        "question":        st.session_state[q_key],
        "expected_answer": st.session_state[a_key],
        "answer_type":     st.session_state[type_key],
        "score":           st.session_state[score_key],
    }
    st.session_state[file_key] = decisions
    try:
        save_state(session_file, decisions)   # best-effort, no-op if read-only fs
    except Exception:
        pass

with btn_cols[0]:
    if st.button("← Prev", use_container_width=True, disabled=idx == 0):
        st.session_state.card_idx = max(0, idx - 1)
        st.rerun()
with btn_cols[1]:
    if st.button("❌ Reject", use_container_width=True, type="secondary"):
        save_decision("rejected")
        st.session_state.card_idx = min(idx + 1, len(filtered) - 1)
        st.rerun()
with btn_cols[2]:
    if st.button("✅ Approve", use_container_width=True, type="primary"):
        save_decision("approved")
        st.session_state.card_idx = min(idx + 1, len(filtered) - 1)
        st.rerun()
with btn_cols[3]:
    if st.button("Skip", use_container_width=True):
        st.session_state.card_idx = min(idx + 1, len(filtered) - 1)
        st.rerun()
with btn_cols[4]:
    if st.button("Next →", use_container_width=True, disabled=idx >= len(filtered)-1):
        st.session_state.card_idx = min(idx + 1, len(filtered) - 1)
        st.rerun()

st.divider()
jump = st.number_input("Jump to question", min_value=1, max_value=len(filtered),
                       value=idx + 1, step=1)
if jump - 1 != idx:
    st.session_state.card_idx = jump - 1
    st.rerun()

# ── Export — sharing between people happens entirely via these downloads ─────
st.divider()
st.markdown("### 3. Save / share your progress")
st.caption(
    "Nothing is stored on a server — download your session to resume later "
    "or send to a colleague, and download the approved CSV when finished."
)

exp_col1, exp_col2 = st.columns(2)

with exp_col1:
    st.download_button(
        label="💾 Download review session (.json) — resume or hand off later",
        data=json.dumps(decisions, indent=2).encode("utf-8"),
        file_name=f"{os.path.splitext(os.path.basename(selected_name))[0]}_session.json",
        mime="application/json",
    )

with exp_col2:
    if approved > 0:
        csv_data = export_approved(rows, decisions)
        st.download_button(
            label=f"⬇️ Download approved CSV ({approved} questions) → Layer 3",
            data=csv_data.encode("utf-8"),
            file_name=f"approved_{os.path.basename(selected_name)}",
            mime="text/csv",
            type="primary",
        )
    else:
        st.info("No approved questions yet.")

with st.expander("📊 All questions overview"):
    overview = []
    for r in rows:
        d = decisions.get(str(r["question_id"]), {})
        overview.append({
            "ID":       r["question_id"],
            "Tier":     r.get("tier",""),
            "Status":   d.get("status","pending"),
            "Score":    d.get("score",""),
            "Question": d.get("question", r["question"])[:80] + "...",
        })
    st.dataframe(pd.DataFrame(overview), use_container_width=True, hide_index=True)
