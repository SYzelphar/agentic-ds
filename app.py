"""
Streamlit UI for the Groq Agentic Data Scientist.
Run with: streamlit run app.py
"""

import os
import sys
import tempfile
import logging
from pathlib import Path

import streamlit as st

# ── Page config (must be first Streamlit call) ───────────────────
st.set_page_config(
    page_title="Groq Agentic Data Scientist",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Syne:wght@400;700;800&display=swap');

    html, body, [class*="css"] { font-family: 'Syne', sans-serif; }
    code, pre, .stCode { font-family: 'JetBrains Mono', monospace; }

    .main { background: #0a0a0f; }
    .block-container { padding-top: 2rem; max-width: 1100px; }

    .agent-card {
        background: #12121a;
        border: 1px solid #2a2a3a;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        margin-bottom: 1rem;
    }
    .agent-card h4 { color: #a78bfa; margin: 0 0 0.5rem 0; font-size: 0.9rem; letter-spacing: 0.1em; text-transform: uppercase; }
    .agent-card p  { color: #c4c4d4; margin: 0; font-size: 0.95rem; line-height: 1.6; }

    .status-pass { color: #4ade80; font-weight: 700; }
    .status-fail { color: #f87171; font-weight: 700; }

    .iteration-badge {
        display: inline-block;
        background: #1e1e30;
        border: 1px solid #3a3a5c;
        border-radius: 20px;
        padding: 2px 12px;
        font-size: 0.8rem;
        color: #818cf8;
        margin-bottom: 0.5rem;
    }

    h1 { color: #f8f8ff !important; font-size: 2.2rem !important; font-weight: 800 !important; }
    h2, h3 { color: #e0e0f0 !important; }
    .stButton > button {
        background: linear-gradient(135deg, #6366f1, #8b5cf6);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 2rem;
        font-weight: 700;
        font-family: 'Syne', sans-serif;
        font-size: 1rem;
        transition: opacity 0.2s;
    }
    .stButton > button:hover { opacity: 0.85; }
</style>
""", unsafe_allow_html=True)


# ── Imports (after path setup) ───────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

from core.groq_client import GroqClient, AVAILABLE_MODELS
from core.loop_controller import LoopController
from agents.planner import PlannerAgent
from agents.executor import ExecutorAgent
from agents.reviewer import ReviewerAgent

logging.basicConfig(level=logging.WARNING)  # Keep UI clean


# ── Sidebar ───────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")

    api_key = st.text_input(
        "Groq API Key",
        type="password",
        placeholder="gsk_...",
        help="Get your free key at console.groq.com",
    )

    model_choice = st.selectbox(
        "Model",
        options=list(AVAILABLE_MODELS.keys()),
        index=1,
        help="balanced = llama3-70b (recommended)",
    )

    max_iter = st.slider("Max Iterations", min_value=1, max_value=6, value=3)

    st.markdown("---")
    st.markdown("### 📁 Upload CSV (optional)")
    uploaded_file = st.file_uploader("", type=["csv"])

    st.markdown("---")
    st.markdown(
        "**Groq Agentic Data Scientist**  \n"
        "100% free • No OpenAI needed  \n"
        "[Get API key →](https://console.groq.com)"
    )


# ── Main UI ───────────────────────────────────────────────────────
st.markdown("# 🤖 Groq Agentic Data Scientist")
st.markdown(
    "Ask any data analysis question. The system will **plan**, **code**, **run**, "
    "**review**, and **fix** — automatically."
)

query = st.text_area(
    "Your analysis query",
    placeholder="e.g. Load the CSV, show descriptive stats, and plot the distribution of each numeric column.",
    height=100,
)

run_button = st.button("🚀  Run Analysis", use_container_width=True)

# ── Run pipeline ──────────────────────────────────────────────────
if run_button:
    if not api_key:
        st.error("Please enter your Groq API key in the sidebar.")
        st.stop()
    if not query.strip():
        st.error("Please enter a query.")
        st.stop()

    os.environ["GROQ_API_KEY"] = api_key

    # Handle CSV upload
    csv_path = None
    tmp_dir = tempfile.mkdtemp()
    if uploaded_file:
        csv_path = os.path.join(tmp_dir, uploaded_file.name)
        with open(csv_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.success(f"📎 CSV uploaded: {uploaded_file.name}")

    output_dir = os.path.join(tmp_dir, "outputs")
    Path(output_dir).mkdir(exist_ok=True)

    # Init agents
    groq = GroqClient(model=model_choice)
    planner = PlannerAgent(groq)
    executor = ExecutorAgent(groq)
    reviewer = ReviewerAgent(groq)
    controller = LoopController(max_iterations=max_iter, output_dir=output_dir)

    # ── Step 1: Plan ─────────────────────────────────────────────
    st.markdown("---")
    st.markdown("## 📋 Step 1 — Planning")
    with st.spinner("Planner is breaking down your query..."):
        plan = planner.create_plan(query=query, csv_path=csv_path)

    st.markdown('<div class="agent-card"><h4>🧠 Planner Agent</h4><p>' +
                plan.replace('\n', '<br>') + '</p></div>', unsafe_allow_html=True)

    # ── Step 2: Generate initial code ────────────────────────────
    st.markdown("## 💻 Step 2 — Code Generation")
    with st.spinner("Executor is writing code..."):
        initial_code = executor.generate_code(plan=plan, query=query, csv_path=csv_path)

    with st.expander("View Initial Code", expanded=False):
        st.code(initial_code, language="python")

    # ── Step 3–6: Loop ───────────────────────────────────────────
    st.markdown("## 🔁 Step 3 — Execution + Review Loop")

    current_code = initial_code
    fix_feedback = ""
    final_summary = None

    from core.runner import PythonRunner
    runner = PythonRunner(output_dir=output_dir)

    for iteration in range(1, max_iter + 1):
        with st.spinner(f"Iteration {iteration}/{max_iter} — running code..."):
            result = runner.run(current_code)

        it_container = st.container()
        with it_container:
            st.markdown(f'<div class="iteration-badge">Iteration {iteration}</div>', unsafe_allow_html=True)

            col1, col2 = st.columns(2)
            with col1:
                if result.success:
                    st.markdown('<span class="status-pass">✅ Execution succeeded</span>', unsafe_allow_html=True)
                else:
                    st.markdown('<span class="status-fail">❌ Execution failed</span>', unsafe_allow_html=True)

            if result.stdout:
                st.text_area("Output", value=result.stdout.strip(), height=150, key=f"out_{iteration}")
            if result.exception:
                st.text_area("Exception", value=result.exception.strip(), height=100, key=f"exc_{iteration}")

        with st.spinner("Reviewer evaluating..."):
            review_text, needs_fix, fix_instructions = reviewer.review(
                code=current_code,
                execution_result=result,
            )

        with st.expander(f"Reviewer verdict (iteration {iteration})", expanded=True):
            st.markdown(review_text)

        if not needs_fix:
            st.success("✅ Reviewer approved the result!")
            final_summary = (current_code, result, review_text, iteration, True)
            break

        if iteration < max_iter:
            with st.spinner("Executor is fixing the code..."):
                current_code = executor.fix_code(
                    original_code=current_code,
                    fix_instructions=fix_instructions,
                    execution_result=result,
                    plan=plan,
                    query=query,
                    csv_path=csv_path,
                )
            with st.expander(f"Fixed code (iteration {iteration + 1})", expanded=False):
                st.code(current_code, language="python")
        else:
            st.warning("⚠️ Max iterations reached.")
            final_summary = (current_code, result, review_text, iteration, False)

    if not final_summary:
        final_summary = (current_code, result, review_text, max_iter, False)

    final_code, final_result, final_review, total_iters, success = final_summary

    # ── Final Results ─────────────────────────────────────────────
    st.markdown("---")
    st.markdown("## 🎯 Final Results")

    col1, col2, col3 = st.columns(3)
    col1.metric("Iterations", f"{total_iters}/{max_iter}")
    col2.metric("Status", "✅ Success" if success else "⚠️ Partial")
    col3.metric("Model", AVAILABLE_MODELS.get(model_choice, model_choice))

    # Show saved plots
    plot_files = list(Path(output_dir).glob("plot_*.png"))
    if plot_files:
        st.markdown("### 📊 Generated Plots")
        cols = st.columns(min(len(plot_files), 3))
        for i, plot_file in enumerate(sorted(plot_files)):
            with cols[i % 3]:
                st.image(str(plot_file), use_container_width=True)

    # Download buttons
    st.markdown("### 💾 Download Results")
    col_a, col_b = st.columns(2)
    with col_a:
        st.download_button(
            "⬇️ Download Final Code (.py)",
            data=final_code,
            file_name="final_code.py",
            mime="text/plain",
        )
    with col_b:
        report = f"Query: {query}\n\nPlan:\n{plan}\n\nFinal Review:\n{final_review}\n\nFinal Code:\n{final_code}"
        st.download_button(
            "⬇️ Download Report (.txt)",
            data=report,
            file_name="analysis_report.txt",
            mime="text/plain",
        )
