"""
Groq-Based Agentic Data Scientist
==================================
Entry point for the multi-agent analysis pipeline.

Usage:
    python main.py
    python main.py --query "Analyse sales trends" --csv data/sales.csv
    python main.py --query "Describe the dataset" --csv data/iris.csv --model fast
"""

import argparse
import logging
import os
import sys
from pathlib import Path

from utils.logger import setup_logging
from core.groq_client import GroqClient, AVAILABLE_MODELS
from core.loop_controller import LoopController
from agents.planner import PlannerAgent
from agents.executor import ExecutorAgent
from agents.reviewer import ReviewerAgent

logger = logging.getLogger(__name__)
from dotenv import load_dotenv
load_dotenv()

BANNER = """
╔══════════════════════════════════════════════════════════╗
║       🤖  GROQ AGENTIC DATA SCIENTIST  (Free)            ║
║       Plan → Code → Run → Review → Fix → Repeat          ║
╚══════════════════════════════════════════════════════════╝
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Groq-Based Agentic Data Scientist",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--query", "-q",
        type=str,
        default=None,
        help="Natural language data analysis query (prompted if omitted)",
    )
    parser.add_argument(
        "--csv", "-c",
        type=str,
        default=None,
        help="Path to a CSV file to analyse",
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        default="default",
        choices=list(AVAILABLE_MODELS.keys()) + list(AVAILABLE_MODELS.values()),
        help=f"Groq model to use. Options: {list(AVAILABLE_MODELS.keys())}",
    )
    parser.add_argument(
        "--max-iterations", "-i",
        type=int,
        default=4,
        help="Maximum fix iterations (default: 4)",
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="outputs",
        help="Directory for plots and logs (default: outputs/)",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity",
    )
    parser.add_argument(
        "--no-log-file",
        action="store_true",
        help="Disable file logging",
    )
    return parser.parse_args()


def validate_inputs(args: argparse.Namespace) -> None:
    """Validate CLI arguments before running."""
    if args.csv:
        csv_path = Path(args.csv)
        if not csv_path.exists():
            print(f"❌  CSV file not found: {args.csv}")
            sys.exit(1)
        if not csv_path.suffix.lower() == ".csv":
            print(f"⚠️  File does not have .csv extension: {args.csv}")


def run_pipeline(
    query: str,
    csv_path: str | None,
    model: str,
    max_iterations: int,
    output_dir: str,
) -> None:
    """
    Execute the full agentic pipeline.

    Args:
        query: User's natural language question.
        csv_path: Optional CSV file path.
        model: Groq model alias or model string.
        max_iterations: Max feedback loop iterations.
        output_dir: Where to save plots and logs.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # ── Initialise components ────────────────────────────────────
    print("\n⚙️   Initialising agents...")
    groq = GroqClient(model=model)
    planner = PlannerAgent(groq)
    executor = ExecutorAgent(groq)
    reviewer = ReviewerAgent(groq)
    controller = LoopController(max_iterations=max_iterations, output_dir=output_dir)

    # ── Step 1: Plan ─────────────────────────────────────────────
    print("\n📋  STEP 1: Planning...")
    print(f"   Query: {query}")
    if csv_path:
        print(f"   CSV:   {csv_path}")

    plan = planner.create_plan(query=query, csv_path=csv_path)
    print("\n" + "─" * 58)
    print("📌  PLAN:")
    print(plan)
    print("─" * 58)

    # ── Step 2: Generate initial code ────────────────────────────
    print("\n💻  STEP 2: Generating code...")
    initial_code = executor.generate_code(plan=plan, query=query, csv_path=csv_path)
    logger.debug(f"Initial code:\n{initial_code}")

    # ── Step 3–6: Feedback loop ──────────────────────────────────
    print("\n🔁  STEP 3: Starting execution + review loop...")
    summary = controller.run_loop(
        executor_agent=executor,
        reviewer_agent=reviewer,
        initial_code=initial_code,
        plan=plan,
        query=query,
        csv_path=csv_path,
    )

    # ── Final Report ─────────────────────────────────────────────
    print("\n" + summary.to_report())

    # Save final code to file
    code_file = Path(output_dir) / "final_code.py"
    code_file.write_text(summary.final_code, encoding="utf-8")
    print(f"\n💾  Final code saved to: {code_file}")

    # Save final report
    report_file = Path(output_dir) / "final_report.txt"
    report_file.write_text(summary.to_report(), encoding="utf-8")
    print(f"📄  Report saved to:    {report_file}")


def main() -> None:
    args = parse_args()

    # Setup logging first
    setup_logging(
        log_level=args.log_level,
        log_to_file=not args.no_log_file,
        log_dir=args.output_dir,
    )

    print(BANNER)

    # Validate inputs
    validate_inputs(args)

    # Prompt for query if not provided
    query = args.query
    if not query:
        print("💬  Enter your data analysis query (or Ctrl+C to exit):")
        try:
            query = input("   > ").strip()
        except KeyboardInterrupt:
            print("\n👋  Aborted.")
            sys.exit(0)

    if not query:
        print("❌  No query provided. Exiting.")
        sys.exit(1)

    # Check for Groq API key
    if not os.environ.get("GROQ_API_KEY"):
        print("\n❌  GROQ_API_KEY environment variable is not set.")
        print("   Get your free key at: https://console.groq.com")
        print("   Then run: export GROQ_API_KEY=your_key_here")
        sys.exit(1)

    try:
        run_pipeline(
            query=query,
            csv_path=args.csv,
            model=args.model,
            max_iterations=args.max_iterations,
            output_dir=args.output_dir,
        )
    except KeyboardInterrupt:
        print("\n\n👋  Interrupted by user.")
        sys.exit(0)
    except RuntimeError as e:
        logger.error(f"Pipeline error: {e}")
        print(f"\n❌  Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
