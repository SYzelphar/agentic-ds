"""
Executor Agent.
Generates and fixes Python code based on the plan and reviewer feedback.
"""

import re
import logging
from pathlib import Path
from typing import Optional

from core.groq_client import GroqClient
from core.runner import ExecutionResult

logger = logging.getLogger(__name__)

PROMPT_PATH = Path(__file__).parent.parent / "prompts" / "executor_prompt.txt"


def _strip_code_fences(text: str) -> str:
    """Remove markdown code fences that the LLM may accidentally include."""
    # Remove ```python ... ``` or ``` ... ```
    text = re.sub(r"^```(?:python)?\s*\n?", "", text.strip(), flags=re.IGNORECASE)
    text = re.sub(r"\n?```\s*$", "", text.strip())
    return text.strip()


class ExecutorAgent:
    """
    Generates executable Python code from a plan and can regenerate with fixes.
    """

    def __init__(self, groq_client: GroqClient):
        self.client = groq_client
        self.system_prompt = PROMPT_PATH.read_text(encoding="utf-8")
        logger.info("ExecutorAgent initialized.")

    def generate_code(
        self,
        plan: str,
        query: str,
        csv_path: Optional[str] = None,
    ) -> str:
        """
        Generate Python code that implements the plan.

        Args:
            plan: The structured plan from the PlannerAgent.
            query: The original user query (for context).
            csv_path: Optional CSV file path to embed in the code.

        Returns:
            Clean Python code as a string.
        """
        user_message = self._build_message(plan, query, csv_path)
        logger.info("Executor generating initial code...")
        raw = self.client.chat(
            system_prompt=self.system_prompt,
            user_message=user_message,
            temperature=0.1,  # Low temp = more deterministic code
            max_tokens=3000,
        )
        code = _strip_code_fences(raw)
        logger.info(f"Code generated ({len(code.splitlines())} lines).")
        return code

    def fix_code(
        self,
        original_code: str,
        fix_instructions: str,
        execution_result: ExecutionResult,
        plan: str,
        query: str,
        csv_path: Optional[str] = None,
    ) -> str:
        """
        Regenerate code incorporating the reviewer's fix instructions.

        Args:
            original_code: The previous code that failed.
            fix_instructions: The specific fix instructions from the Reviewer.
            execution_result: The failed execution result for context.
            plan: Original plan for reference.
            query: Original user query for context.
            csv_path: Optional CSV path.

        Returns:
            Updated Python code as a string.
        """
        error_context = ""
        if execution_result.exception:
            error_context = f"\nEXCEPTION THAT OCCURRED:\n{execution_result.exception}"
        elif execution_result.stderr:
            error_context = f"\nSTDERR:\n{execution_result.stderr}"

        user_message = f"""The following Python code failed or produced incorrect output.

ORIGINAL QUERY: {query}

PLAN:
{plan}

PREVIOUS CODE:
{original_code}
{error_context}

FIX INSTRUCTIONS FROM REVIEWER:
{fix_instructions}

Write the COMPLETE corrected Python code (not just the changed parts). Output ONLY raw Python code."""

        if csv_path:
            user_message += f"\nCSV FILE PATH: {csv_path}"

        logger.info("Executor generating fixed code...")
        raw = self.client.chat(
            system_prompt=self.system_prompt,
            user_message=user_message,
            temperature=0.1,
            max_tokens=3000,
        )
        code = _strip_code_fences(raw)
        logger.info(f"Fixed code generated ({len(code.splitlines())} lines).")
        return code

    def _build_message(self, plan: str, query: str, csv_path: Optional[str]) -> str:
        msg = f"""Write Python code to solve the following data analysis task.

ORIGINAL QUERY: {query}

STEP-BY-STEP PLAN TO IMPLEMENT:
{plan}

Remember: output ONLY raw Python code. No explanations. No markdown."""
        if csv_path:
            msg += f'\n\nCSV_PATH = "{csv_path}"  # Use this variable to load the data'
        return msg
