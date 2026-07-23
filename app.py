import json
import os
from datetime import datetime, timezone
from dotenv import load_dotenv

load_dotenv()  # Must run before project imports — nodes.py creates OpenAI client at module level

import pandas as pd
import streamlit as st
from langgraph.types import Command

# Explicitly pull from Streamlit secrets if present, and mirror into os.environ
# ourselves rather than relying only on Streamlit's automatic root-level mirroring.
if "OPENAI_API_KEY" in st.secrets:
    os.environ["OPENAI_API_KEY"] = st.secrets["OPENAI_API_KEY"]

if not os.environ.get("OPENAI_API_KEY"):
    st.error(
        "OPENAI_API_KEY is not set. On Streamlit Cloud: Settings → Secrets, and add "
        "it as a root-level key: OPENAI_API_KEY = \"sk-...\" (no section brackets). "
        "Locally: add it to your .env file."
    )
    st.stop()

# now safe to import
from graph.build_graph import build_graph
from schemas.output_schema import ClientIntelligenceReport

st.set_page_config(page_title="FUME Client Intelligence Analyzer", layout="wide")

st.title("FUME Client Intelligence Analyzer")
st.write("Analyzes a client-coach coaching transcript into an evidence-grounded weekly intelligence report.")
st.caption("Prototype for demonstration only — not for clinical or diagnostic use.")

@st.cache_resource
def get_compiled_graph():
    return build_graph()

uploaded_file = st.file_uploader("Upload chat transcript (.txt)", type=["txt"])
pasted_text = st.text_area("Or paste chat transcript here:", height=300)

if uploaded_file is not None:
    transcript_text = uploaded_file.read().decode("utf-8")
else:
    transcript_text = pasted_text

config = {"configurable": {"thread_id": "session-1"}}

if st.button("Run Analysis"):
    if not transcript_text.strip():
        st.error("Please upload or paste a transcript before running analysis.")
    else:
        import uuid
        run_config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        with st.spinner("Analyzing transcript..."):
            graph = get_compiled_graph()
            try:
                result = graph.invoke({"raw_conversation": transcript_text}, config=run_config)
            except Exception:
                # LangGraph raises GraphInterrupt when hitting interrupt(); that's expected.
                result = {}

            # The graph pauses at the interrupt node — read the full state from the checkpoint.
            state_snapshot = graph.get_state(run_config)
            state_values = state_snapshot.values if state_snapshot else {}

            st.session_state["result"] = state_values
            st.session_state["run_config"] = run_config

            raw_report = state_values.get("final_report") or (result or {}).get("final_report")
            if isinstance(raw_report, ClientIntelligenceReport):
                report_obj = raw_report
            elif isinstance(raw_report, dict):
                report_obj = ClientIntelligenceReport.model_validate(raw_report)
            else:
                report_obj = None

            st.session_state["report"] = report_obj
            st.session_state["saved_file_path"] = None
            st.session_state["review_action"] = None
            st.session_state["saved_json"] = None

if "report" in st.session_state and st.session_state["report"] is not None:
    report: ClientIntelligenceReport = st.session_state["report"]
    CONFIDENCE_EMOJIS = {
        "confirmed_fact": "🟢",
        "client_reported": "🔵",
        "ai_inference": "🟣",
        "missing": "⚪",
    }

    st.markdown("---")

    # a. Daily Metrics Section
    st.subheader("Daily Metrics")
    st.markdown("🟢 Confirmed Fact &nbsp;&nbsp; 🔵 Client-Reported &nbsp;&nbsp; 🟣 AI Inference &nbsp;&nbsp; ⚪ Missing")

    table_data = []
    categories = [
        ("sleep_hours", "Sleep Hours"),
        ("steps", "Steps"),
        ("water_litres", "Water Litres"),
        ("exercise", "Exercise"),
        ("nutrition_notes", "Nutrition Notes"),
        ("symptoms", "Symptoms"),
    ]

    for dm in report.daily_metrics:
        row = {"Day": dm.day}
        for cat_key, cat_label in categories:
            dp = getattr(dm, cat_key)
            emoji = CONFIDENCE_EMOJIS.get(dp.confidence, "⚪")
            val_str = str(dp.value) if dp.value is not None else "—"
            row[cat_label] = f"{emoji} {val_str}"
        table_data.append(row)

    if table_data:
        df = pd.DataFrame(table_data)
        st.dataframe(df, use_container_width=True)

    # b. Weekly Summary Section
    st.subheader("Weekly Summary")
    single_value_fields = [
        ("overview", "Overview"),
        ("nutrition_adherence", "Nutrition Adherence"),
        ("exercise_steps_summary", "Exercise & Steps Summary"),
        ("sleep_summary", "Sleep Summary"),
        ("water_intake_summary", "Water Intake Summary"),
        ("symptoms_stress_summary", "Symptoms & Stress Summary"),
        ("engagement_level", "Engagement Level"),
        ("recommended_next_action", "Recommended Next Action"),
    ]

    for field_key, field_label in single_value_fields:
        dp = getattr(report.weekly_summary, field_key)
        emoji = CONFIDENCE_EMOJIS.get(dp.confidence, "⚪")
        with st.expander(f"{emoji} {field_label}"):
            st.write(dp.value if dp.value is not None else "—")
            if dp.notes:
                st.write(f"**Notes:** {dp.notes}")
            if dp.evidence:
                st.write("**Evidence:**")
                for ev in dp.evidence:
                    st.markdown(f"- **{ev.day}:** \"{ev.quote}\"")

    # c. Key Barriers & Pending Actions Section
    st.subheader("Key Barriers")
    if not report.weekly_summary.key_barriers:
        st.write("No key barriers identified.")
    else:
        for idx, item in enumerate(report.weekly_summary.key_barriers, 1):
            emoji = CONFIDENCE_EMOJIS.get(item.confidence, "⚪")
            with st.expander(f"{emoji} Barrier {idx}"):
                st.write(item.value if item.value is not None else "—")
                if item.notes:
                    st.write(f"**Notes:** {item.notes}")
                if item.evidence:
                    st.write("**Evidence:**")
                    for ev in item.evidence:
                        st.markdown(f"- **{ev.day}:** \"{ev.quote}\"")

    st.subheader("Pending Actions")
    if not report.weekly_summary.pending_actions:
        st.write("No pending actions identified.")
    else:
        for idx, item in enumerate(report.weekly_summary.pending_actions, 1):
            emoji = CONFIDENCE_EMOJIS.get(item.confidence, "⚪")
            with st.expander(f"{emoji} Action {idx}"):
                st.write(item.value if item.value is not None else "—")
                if item.notes:
                    st.write(f"**Notes:** {item.notes}")
                if item.evidence:
                    st.write("**Evidence:**")
                    for ev in item.evidence:
                        st.markdown(f"- **{ev.day}:** \"{ev.quote}\"")

    # d. Risk & Attention Flags Section
    st.subheader("Risk & Attention Flags")
    if not report.risk_flags:
        st.info("No risk flags detected.")
    else:
        for flag in report.risk_flags:
            evidence_str = ""
            if flag.evidence:
                evidence_str = "\n" + "\n".join(f"- **{ev.day}:** \"{ev.quote}\"" for ev in flag.evidence)
            flag_text = f"**[{flag.severity.upper()}] {flag.day}:** {flag.description} *(Trigger: {flag.trigger_type})*{evidence_str}"
            
            if flag.severity == "high":
                st.error(flag_text)
            elif flag.severity == "medium":
                st.warning(flag_text)
            else:
                st.info(flag_text)

    # 8. Human Review Container
    st.markdown("---")
    with st.container(border=True):
        st.markdown("### Human Review")
        col1, col2, col3 = st.columns(3)

        if col1.button("✅ Approve"):
            st.session_state["review_action"] = "approve"

        if col2.button("✏️ Edit"):
            st.session_state["review_action"] = "edit"

        if col3.button("❌ Reject"):
            st.session_state["review_action"] = "reject"

        action = st.session_state.get("review_action")

        def save_report_json(rep: ClientIntelligenceReport):
            os.makedirs("output", exist_ok=True)
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            filename = f"report_{timestamp}.json"
            filepath = os.path.join("output", filename)
            json_str = rep.model_dump_json(indent=2)
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(json_str)
            return filepath, json_str, filename

        if action == "approve":
            graph = get_compiled_graph()
            graph.invoke(Command(resume={"status": "approved"}), config=st.session_state.get("run_config", config))
            report.review_status = "approved"
            filepath, json_str, filename = save_report_json(report)
            st.success("Report approved and saved.")
            st.download_button(
                label="Download Approved Report JSON",
                data=json_str,
                file_name=filename,
                mime="application/json",
            )

        elif action == "edit":
            current_overview = report.weekly_summary.overview.value or ""
            edited_overview = st.text_area("Overview", value=str(current_overview))
            reviewer_notes_input = st.text_area("Reviewer Notes", value=str(report.reviewer_notes or ""))

            if st.button("Save Edited Version"):
                graph = get_compiled_graph()
                graph.invoke(
                    Command(
                        resume={
                            "status": "edited",
                            "edited_overview": edited_overview,
                            "reviewer_notes": reviewer_notes_input,
                        }
                    ),
                    config=st.session_state.get("run_config", config),
                )
                report.weekly_summary.overview.value = edited_overview
                report.reviewer_notes = reviewer_notes_input
                report.review_status = "edited"
                filepath, json_str, filename = save_report_json(report)
                st.success("Edited report saved.")
                st.download_button(
                    label="Download Edited Report JSON",
                    data=json_str,
                    file_name=filename,
                    mime="application/json",
                )

        elif action == "reject":
            rejection_reason = st.text_area("Rejection Reason")

            if st.button("Confirm Reject"):
                graph = get_compiled_graph()
                graph.invoke(
                    Command(resume={"status": "rejected", "reason": rejection_reason}),
                    config=st.session_state.get("run_config", config),
                )
                report.reviewer_notes = rejection_reason
                report.review_status = "rejected"
                filepath, json_str, filename = save_report_json(report)
                st.warning("Report rejected and logged.")
                st.download_button(
                    label="Download Rejected Report JSON",
                    data=json_str,
                    file_name=filename,
                    mime="application/json",
                )
