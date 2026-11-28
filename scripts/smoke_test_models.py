"""Check that the chat model (Gemini) and the embedding model (Azure) answer.

python -m scripts.smoke_test_models
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from trialmatch.config import get_settings
from trialmatch.embeddings import embed
from trialmatch.llm import generate_structured, generate_text, list_gemini_models

# A made-up patient sentence, no real data.
SYNTHETIC_PATIENT = (
    "A 58-year-old woman with type 2 diabetes for 10 years, HbA1c 8.4%, "
    "on metformin, no history of heart failure."
)


class PatientFacts(BaseModel):
    age: int = Field(description="Age in years")
    sex: str = Field(description="'female', 'male' or 'unknown'")
    conditions: list[str] = Field(description="Diagnosed conditions")
    medications: list[str] = Field(description="Current medications")


def main() -> None:
    settings = get_settings()

    print("1) Gemini models available to this key (flash / gemma):")
    for name in list_gemini_models(settings):
        if "flash" in name or "gemma" in name:
            print("   -", name)
    print(f"   configured CHAT_MODEL = {settings.chat_model}")

    print("\n2) Plain text call:")
    print("  ", generate_text("Reply with exactly: ready", settings).strip())

    print("\n3) Structured output (pydantic schema):")
    facts = generate_structured(
        f"Extract the patient facts from this note:\n{SYNTHETIC_PATIENT}", PatientFacts, settings
    )
    print("  ", facts.model_dump())

    print("\n4) Azure embeddings:")
    result = embed(["type 2 diabetes", "HbA1c above 7%"], settings)
    print(
        f"   {len(result.vectors)} vectors, dimension {len(result.vectors[0])}, "
        f"{result.total_tokens} tokens"
    )


if __name__ == "__main__":
    import logging

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    main()
