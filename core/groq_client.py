"""
Groq API client wrapper.
Handles all LLM inference calls with retry logic and error handling.
"""

import os
import time
import logging
from groq import Groq

logger = logging.getLogger(__name__)

# Available free Groq models
AVAILABLE_MODELS = {
    "fast": "llama-3.1-8b-instant",
    "balanced": "llama-3.3-70b-versatile",
    "large": "llama-3.3-70b-versatile",
    "default": "llama-3.3-70b-versatile",
}


class GroqClient:
    """
    Reusable Groq API client with retry logic and model selection.
    """

    def __init__(self, model: str = "default", max_retries: int = 3, retry_delay: float = 2.0):
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GROQ_API_KEY environment variable not set. "
                "Get your free key at https://console.groq.com"
            )
        self.client = Groq(api_key=api_key)
        self.model = AVAILABLE_MODELS.get(model, model)
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        logger.info(f"GroqClient initialized with model: {self.model}")

    def chat(
        self,
        system_prompt: str,
        user_message: str,
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> str:
        """
        Send a chat completion request to Groq.

        Args:
            system_prompt: The system instructions for the model.
            user_message: The user's input message.
            temperature: Sampling temperature (lower = more deterministic).
            max_tokens: Maximum tokens in the response.

        Returns:
            The model's response as a string.
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]

        for attempt in range(1, self.max_retries + 1):
            try:
                logger.debug(f"Groq API call attempt {attempt}/{self.max_retries}")
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                content = response.choices[0].message.content
                logger.debug(f"Groq response received ({len(content)} chars)")
                return content

            except Exception as e:
                logger.warning(f"Groq API error on attempt {attempt}: {e}")
                if attempt < self.max_retries:
                    time.sleep(self.retry_delay * attempt)
                else:
                    raise RuntimeError(
                        f"Groq API failed after {self.max_retries} attempts: {e}"
                    ) from e

    def chat_with_history(
        self,
        messages: list[dict],
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> str:
        """
        Send a multi-turn conversation to Groq.

        Args:
            messages: List of message dicts with 'role' and 'content' keys.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens in the response.

        Returns:
            The model's response as a string.
        """
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                return response.choices[0].message.content
            except Exception as e:
                logger.warning(f"Groq API error on attempt {attempt}: {e}")
                if attempt < self.max_retries:
                    time.sleep(self.retry_delay * attempt)
                else:
                    raise RuntimeError(
                        f"Groq API failed after {self.max_retries} attempts: {e}"
                    ) from e
