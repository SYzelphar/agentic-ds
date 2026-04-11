"""
Planner Agent.
Converts a natural language query into a structured step-by-step analysis plan.
"""

import logging
from pathlib import Path
from typing import Optional

from core.groq_client import GroqClient

logger = logging.getLogger(__name__)

PROMPT_PATH = Path(__file__).parent.parent / "prompts" / "planner_prompt.txt"


class PlannerAgent:
    """
    Breaks a user query into a numbered data science action plan.
    """

    def __init__(self, groq_client: GroqClient):
        self.client = groq_client
        self.system_prompt = PROMPT_PATH.read_text(encoding="utf-8")
        logger.info("PlannerAgent initialized.")

    def create_plan(self, query: str, csv_path: Optional[str] = None) -> str:
        """
        Generate a structured plan for the given query.

        Args:
            query: The user's natural language data analysis request.
            csv_path: Optional path to a CSV file to be analysed.

        Returns:
            A numbered list of steps as a string.
        """
        user_message = f"USER QUERY: {query}"
        if csv_path:
            user_message += f"\nCSV FILE PATH: {csv_path}"

        logger.info(f"Planner generating plan for: {query[:80]}...")
        plan = self.client.chat(
            system_prompt=self.system_prompt,
            user_message=user_message,
            temperature=0.3,
            max_tokens=1024,
        )
        logger.info(f"Plan generated ({len(plan.splitlines())} steps).")
        return plan.strip()
