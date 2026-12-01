"""Chat Completions adapter for live scoring and deterministic offline testing."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import os
import re
from urllib.parse import urlsplit


PARLEY_URL = "https://parley.api.mit.edu/v1"
SCORE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "triage_result",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"triage_score": {"type": "integer", "enum": [1, 2, 3, 4, 5]}},
            "required": ["triage_score"],
            "additionalProperties": False,
        },
    },
}


@dataclass(frozen=True)
class Reply:
    text: str
    model: str
    finish_reason: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class RequestError(Exception):
    """A gateway error safe to record without logging credentials or response bodies."""

    def __init__(self, code: str, *, retryable: bool, fatal: bool = False):
        super().__init__(code)
        self.retryable = retryable
        self.fatal = fatal


def messages_for(prompt: str, note: str) -> list[dict[str, str]]:
    """Build the entire independent request context from the prompt and one note."""
    return [{"role": "system", "content": prompt}, {"role": "user", "content": note}]


def parse_score(text: str, structured: bool = False) -> int:
    """Validate the complete response as an integer score or exact JSON object."""
    if not structured:
        if not re.fullmatch(r"[1-5]", text.strip()):
            raise ValueError("Expected one digit from 1 to 5.")
        return int(text.strip())
    pairs = json.loads(text, object_pairs_hook=list)
    if (
        not isinstance(pairs, list) or len(pairs) != 1 or not isinstance(pairs[0], tuple)
        or pairs[0][0] != "triage_score" or type(pairs[0][1]) is not int
        or pairs[0][1] not in range(1, 6)
    ):
        raise ValueError("Expected a JSON object with one integer triage_score from 1 to 5.")
    return pairs[0][1]


class MockClient:
    """Provide a repeatable plumbing check and no simulated clinical evidence."""

    def complete(self, model: str, messages: list[dict], params: dict) -> Reply:
        score = 1 + sha256(messages[1]["content"].encode()).digest()[0] % 5
        text = json.dumps({"triage_score": score}) if "response_format" in params else str(score)
        return Reply(text, model, "stop")


class ParleyClient:
    def __init__(self, env_path: Path):
        from dotenv import load_dotenv
        from openai import OpenAI

        load_dotenv(env_path)
        key = os.getenv("PARLEY_API_KEY")
        if not key:
            raise ValueError("PARLEY_API_KEY is missing.")
        base_url = os.getenv("PARLEY_BASE_URL", PARLEY_URL)
        parsed = urlsplit(base_url)
        if (
            parsed.scheme != "https" or not parsed.hostname
            or not parsed.hostname.endswith(".mit.edu") or parsed.username or parsed.password
        ):
            raise ValueError("PARLEY_BASE_URL must be an HTTPS MIT hostname.")
        self.sdk = OpenAI(api_key=key, base_url=base_url, max_retries=0, timeout=45.0)

    def model_ids(self) -> list[str]:
        """Discover gateway model IDs if the model-listing endpoint is enabled."""
        from openai import APIError

        try:
            return sorted({model.id for model in self.sdk.models.list()})
        except APIError as error:
            raise ValueError(f"Model listing failed ({type(error).__name__}).") from None

    def complete(self, model: str, messages: list[dict], params: dict) -> Reply:
        from openai import APIConnectionError, APIError, APIStatusError

        try:
            response = self.sdk.chat.completions.create(model=model, messages=messages, **params)
        except APIConnectionError as error:
            raise RequestError(type(error).__name__, retryable=True) from None
        except APIStatusError as error:
            code = error.status_code
            raise RequestError(
                f"HTTP_{code}", retryable=code in (408, 409, 429) or code >= 500,
                fatal=code in (400, 401, 402, 403, 404, 422),
            ) from None
        except APIError as error:
            raise RequestError(type(error).__name__, retryable=False) from None

        choice = response.choices[0] if response.choices else None
        usage = response.usage
        return Reply(
            choice.message.content or "" if choice else "",
            response.model,
            choice.finish_reason if choice else "no_choices",
            usage.prompt_tokens if usage else None,
            usage.completion_tokens if usage else None,
        )
