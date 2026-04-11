"""
Reviewer Agent.
Evaluates execution results and provides targeted fix instructions.
"""

import re
import logging
from pathlib import Path
from typing import Tuple

from core.groq_client import GroqClient
from core.runner import ExecutionResult

logger = logging.getLogger(__name__)

PROMPT_PATH = Path(__file__).parent.parent / "prompts" / "reviewer_prompt.txt"


class ReviewerAgent:
    """
    Reviews generated code and execution results.
    Returns a structured verdict: pass/fail + fix instructions.
    """

    def __init__(self, groq_client: GroqClient):
        self.client = groq_client
        self.system_prompt = PROMPT_PATH.read_text(encoding="utf-8")
        logger.info("ReviewerAgent initialized.")

    def review(
        self,
        code: str,
        execution_result: ExecutionResult,
    ) -> Tuple[str, bool, str]:
        """
        Evaluate code and execution output.

        Args:
            code: The Python code that was executed.
            execution_result: The result object from PythonRunner.

        Returns:
            Tuple of:
                - review_text (str): Full reviewer response
                - needs_fix (bool): True if code needs to be fixed
                - fix_instructions (str): Specific instructions for the fix (empty if pass)
        """
        user_message = self._build_review_prompt(code, execution_result)

        logger.info("Reviewer evaluating result...")
        review_text = self.client.chat(
            system_prompt=self.system_prompt,
            user_message=user_message,
            temperature=0.2,
            max_tokens=1024,
        )

        needs_fix, fix_instructions = self._parse_verdict(review_text)
        status = "FAIL (fix requested)" if needs_fix else "PASS"
        logger.info(f"Reviewer verdict: {status}")

        return review_text.strip(), needs_fix, fix_instructions

    def _build_review_prompt(self, code: str, result: ExecutionResult) -> str:
        parts = [
            "REVIEW THE FOLLOWING CODE AND EXECUTION RESULT:",
            "",
            "--- CODE ---",
            code,
            "",
            "--- EXECUTION STATUS ---",
            "SUCCESS" if result.success else "FAILED",
        ]

        if result.stdout:
            parts += ["", "--- STDOUT ---", result.stdout.strip()]
        if result.stderr:
            parts += ["", "--- STDERR ---", result.stderr.strip()]
        if result.exception:
            parts += ["", "--- EXCEPTION ---", result.exception.strip()]
        if result.plots_generated:
            parts += ["", "--- PLOTS ---", "One or more plots were saved successfully."]
        if not (result.stdout or result.stderr or result.exception):
            parts += ["", "--- NOTE ---", "No output was produced by the code."]

        return "\n".join(parts)

    def _parse_verdict(self, review_text: str) -> Tuple[bool, str]:
        """
        Parse the structured reviewer response to extract verdict and fix instructions.

        Returns:
            (needs_fix: bool, fix_instructions: str)
        """
        needs_fix = False
        fix_instructions = ""

        # Check FIX_NEEDED field
        fix_needed_match = re.search(r"FIX_NEEDED:\s*(YES|NO)", review_text, re.IGNORECASE)
        if fix_needed_match:
            needs_fix = fix_needed_match.group(1).upper() == "YES"
        else:
            # Fallback: if STATUS says FAIL, assume fix needed
            status_match = re.search(r"STATUS:\s*(PASS|FAIL)", review_text, re.IGNORECASE)
            if status_match:
                needs_fix = status_match.group(1).upper() == "FAIL"

        # Extract fix instructions
        if needs_fix:
            fix_match = re.search(
                r"FIX_INSTRUCTIONS:\s*(.+?)(?:\n[A-Z_]+:|$)",
                review_text,
                re.IGNORECASE | re.DOTALL,
            )
            if fix_match:
                fix_instructions = fix_match.group(1).strip()
            else:
                # Fallback: use the whole assessment
                fix_instructions = review_text.strip()

        return needs_fix, fix_instructions
