# FUME Client Intelligence Analyzer

A prototype tool that analyzes a health-coaching client-coach chat transcript and produces a structured, evidence-grounded weekly intelligence report. The tool uses OpenAI's API for fact extraction and inference, LangGraph for multi-step pipeline orchestration with a built-in human review checkpoint, and Streamlit for the user interface. Every data point in the report is tagged with a confidence level and must include at least one verbatim quote from the transcript as evidence before it is accepted — unsupported claims are automatically downgraded to "missing" rather than passed through.

## Architecture

The pipeline runs in 7 sequential stages:

- **parse_conversation** — Splits the raw transcript into per-day segments using regex; no LLM.
- **extract_daily_facts** — Calls `gpt-4o-mini` (temperature 0.1) once per day to extract six health metrics as structured JSON; one LLM call per day.
- **compute_coverage** — Checks which days have data for each category and produces a sparsity summary; no LLM.
- **infer_weekly_summary** — Calls `gpt-4o` (temperature 0.3) once with the structured daily metrics and coverage summary to produce weekly-level coaching insights; one LLM call total.
- **flag_risks** — Runs a deterministic keyword scan first, then calls `gpt-4o` (temperature 0.2) to identify any additional risk flags not caught by the scanner; one LLM call total.
- **build_final_report** — Assembles the `ClientIntelligenceReport` and enforces the evidence rule: any claim without evidence is downgraded to "missing"; no LLM.
- **human_review** — Pauses execution via LangGraph's `interrupt()` so a human can approve, edit, or reject the report before the pipeline finishes; no LLM.

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure your OpenAI API key
copy .env.example .env        # Windows
# cp .env.example .env        # macOS/Linux
# Then open .env and replace "your_key_here" with your actual OpenAI API key

# 4. Run the app
streamlit run app.py
```

## Confidence Tagging

Each data point in the report carries one of four confidence tags:

- **confirmed_fact** — Objective, explicit, unambiguous information stated as a number or direct fact in the transcript (e.g. "8,000 steps", "5 hours sleep").
- **client_reported** — Subjective or qualitative information self-reported by the client without hard numbers (e.g. "feeling low", "lunch was okay").
- **ai_inference** — A judgment or synthesis produced by the LLM inference stage from the aggregated structured data; always flagged as inference, never presented as ground truth.
- **missing** — The category was not mentioned in the transcript for that day, or the claim had no supporting evidence and was downgraded; value is null.

## Known Limitations

- **Single-session in-memory checkpointing only** — the LangGraph `MemorySaver` does not persist state across app restarts; re-running the app starts a fresh session.
- **No authentication** — the Streamlit app has no login or access control and should not be exposed publicly.
- **PDF input not yet supported** — only `.txt` file upload and paste are available; `pdfplumber` is included in dependencies for a future step.
- **Keyword risk list is illustrative** — the list in `risk/keywords.py` is a small demonstration set and has not been clinically validated or reviewed by medical professionals.
- **Prototype not intended for production or clinical use** — this tool is for demonstration purposes only and must not be used for clinical decision-making, diagnosis, or patient care.
