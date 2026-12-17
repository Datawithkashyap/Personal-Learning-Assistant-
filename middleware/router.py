import os
from typing import Type, TypeVar
from dotenv import load_dotenv
from litellm import completion
from pydantic import BaseModel

load_dotenv()

FAST_MODEL = os.getenv("FAST_MODEL", "ollama/qwen2.5:7b")
REASONING_MODEL = os.getenv("REASONING_MODEL", "gemini/gemini-2.5-pro")

T = TypeVar("T", bound=BaseModel)


def call_fast_model(
    system_prompt: str,
    user_prompt: str,
    response_schema: Type[T],
    temperature: float = 0.0,
) -> T:
    """Fast tier (Ollama qwen2.5:7b / Flash / Haiku) with strict JSON schema output."""
    response = completion(
        model=FAST_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        response_format=response_schema,
    )
    raw_json = response.choices[0].message.content
    return response_schema.model_validate_json(raw_json)


def call_reasoning_model(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.3,
) -> str:
    """Reasoning tier (frontier model) for diagnosis, Socratic tutoring, and grading."""
    response = completion(
        model=REASONING_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
    )
    return response.choices[0].message.content
