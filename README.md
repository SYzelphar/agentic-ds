# 🤖 Groq-Based Agentic Data Scientist (Free Version)

A production-quality multi-agent AI system that autonomously plans, writes, runs, reviews, and fixes Python data analysis code — powered entirely by **Groq's free API**.

No OpenAI. No Anthropic. No paid APIs required.

---

## 🏗️ Architecture

```
User Query
    │
    ▼
┌─────────────┐    numbered steps    ┌──────────────┐
│  Planner    │ ──────────────────►  │   Executor   │
│  Agent      │                      │   Agent      │
└─────────────┘                      └──────┬───────┘
                                            │ Python code
                                            ▼
                                    ┌──────────────┐
                                    │   Python     │
                                    │   Runner     │  (stdout, stderr, exceptions)
                                    └──────┬───────┘
                                            │ execution result
                                            ▼
                                    ┌──────────────┐
                                    │   Reviewer   │
                                    │   Agent      │
                                    └──────┬───────┘
                                            │
                              ┌─────────────┴────────────┐
                              │ PASS                      │ FAIL
                              ▼                           ▼
                        Final Result           Fix Instructions
                                                    │
                                                    └──► Executor (fix_code)
                                                              │
                                                         Loop again
                                                    (max 4 iterations)
```

---

## 📁 Project Structure

```
agentic-ds/
├── main.py                  # CLI entry point
├── app.py                   # Streamlit web UI
├── requirements.txt
├── README.md
│
├── agents/
│   ├── planner.py           # Breaks query into steps
│   ├── executor.py          # Generates + fixes Python code
│   └── reviewer.py          # Evaluates code + output quality
│
├── core/
│   ├── groq_client.py       # Reusable Groq API wrapper
│   ├── runner.py            # Safe Python execution engine
│   └── loop_controller.py   # Orchestrates the feedback loop
│
├── prompts/
│   ├── planner_prompt.txt   # System prompt for Planner
│   ├── executor_prompt.txt  # System prompt for Executor
│   └── reviewer_prompt.txt  # System prompt for Reviewer
│
├── utils/
│   └── logger.py            # Logging setup
│
└── outputs/                 # Auto-created: plots, logs, final code
```

---

## ⚡ Setup

### 1. Clone / download the project

```bash
cd agentic-ds
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Get a free Groq API key

Visit **https://console.groq.com** → Sign up → Create API key (free tier available).

### 4. Set your API key

```bash
# Linux / macOS
export GROQ_API_KEY=gsk_your_key_here

# Windows PowerShell
$env:GROQ_API_KEY = "gsk_your_key_here"

# Windows CMD
set GROQ_API_KEY=gsk_your_key_here
```

---

## 🚀 How to Run

### Option A — Command Line (CLI)

```bash
# Interactive mode (prompted for query)
python main.py

# With a query
python main.py --query "Describe the dataset and show distributions"

# With a CSV file
python main.py --query "Find the top 10 products by revenue" --csv data/sales.csv

# Choose a model (fast / balanced / large)
python main.py --query "Cluster the data using KMeans" --csv data.csv --model balanced

# Increase iterations for harder tasks
python main.py --query "Build a regression model" --csv data.csv --max-iterations 5
```

**CLI options:**

| Flag | Description | Default |
|------|-------------|---------|
| `--query` / `-q` | Analysis query (prompted if omitted) | — |
| `--csv` / `-c` | Path to CSV file | None |
| `--model` / `-m` | Groq model: `fast`, `balanced`, `large` | `balanced` |
| `--max-iterations` / `-i` | Max fix iterations | 4 |
| `--output-dir` / `-o` | Output directory | `outputs/` |
| `--log-level` | `DEBUG`, `INFO`, `WARNING` | `INFO` |

### Option B — Streamlit Web UI

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser. Enter your API key in the sidebar.

---

## 💡 Example Queries

```
"Load the CSV and show the first 5 rows, shape, and data types."

"Plot the distribution of all numeric columns as histograms."

"Find the top 10 customers by total purchase value."

"Check for missing values and fill numeric columns with their median."

"Build a simple linear regression to predict the target column."

"Show a correlation heatmap of all numeric variables."

"Cluster the data into 3 groups using KMeans and visualise with a scatter plot."
```

---

## 🔧 Available Models (all free on Groq)

| Alias | Model | Best For |
|-------|-------|----------|
| `fast` | llama3-8b-8192 | Quick tasks, simple queries |
| `balanced` | llama3-70b-8192 | General use (recommended) |
| `large` | mixtral-8x7b-32768 | Complex analysis, long context |

---

## 📤 Outputs

After each run, the `outputs/` directory contains:

- `final_code.py` — The last working Python script
- `final_report.txt` — Summary of the run
- `plot_0.png`, `plot_1.png`, ... — Any generated charts
- `session_YYYYMMDD_HHMMSS.log` — Full debug log

---

## 🧩 Extending the System

- **Add a new agent**: Create `agents/new_agent.py`, add a prompt in `prompts/`, wire it into `main.py`.
- **Change the model per agent**: Pass different `GroqClient(model=...)` instances to each agent.
- **Add memory**: Store `history` from `LoopController` between runs in a JSON file.
- **Add more tools**: Extend `PythonRunner._setup_namespace()` to pre-import more libraries.

---

## 🔒 Notes

- Generated code runs in the **same Python process**. For production deployments, consider running `PythonRunner` in a subprocess or Docker container.
- The system **never connects to the internet** during code execution — only the Groq API calls go out.
- Plots are always saved as PNG files (never displayed interactively), making it safe for headless/server environments.
