"""Shared LLM utilities for Dartmouth Chat API."""
import os

from dotenv import load_dotenv

load_dotenv()

DARTMOUTH_API_BASE = "https://chat.dartmouth.edu/api"


def dartmouth_completion_kwargs() -> dict:
    """Extra kwargs for litellm.completion() when using Dartmouth Chat API."""
    api_key = os.environ.get("DARTMOUTH_CHAT_API_KEY")
    if not api_key:
        raise ValueError(
            "DARTMOUTH_CHAT_API_KEY not set. Add it to .env or export it."
        )
    return {
        "api_base": DARTMOUTH_API_BASE,
        "api_key": api_key,
    }
