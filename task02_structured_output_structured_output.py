import json
import os
from typing import Literal
from pydantic import BaseModel, Field, ValidationError


class StudyCard(BaseModel):
    front: str = Field(..., min_length=5, max_length=140, description="Concise revision question.")
    back: str = Field(..., min_length=5, max_length=240, description="Accurate answer grounded strictly in the source text.")
    difficulty: Literal["easy", "medium", "hard"] = Field(..., description="Estimated concept difficulty.")


class StructuredStudyOutput(BaseModel):
    topic: str = Field(..., min_length=2, max_length=80)
    is_sufficient_context: bool = Field(..., description="True if source text has enough detail to generate valid cards.")
    cards: list[StudyCard] = Field(default_factory=list, max_length=3)
    missing_info_note: str | None = Field(default=None, description="Explanation if context is insufficient.")


def simulate_model_response(prompt: str, attempt: int) -> str:
    """
    Simulated LLM responses across retry attempts so the script runs offline
    and demonstrates bad/malformed JSON -> schema validation failure -> repair & retry -> valid JSON.
    Replace this function with a live LLM SDK call when connecting an API key.
    """
    if attempt == 1:
        # Deliberately invalid: broken JSON + missing required fields
        return '''```json
{
  "topic": "Binary Search Trees",
  "cards": [{"front": "What is a BST?"}]
```'''
    if attempt == 2:
        # Deliberately invalid: valid JSON, but violates schema (difficulty not in Literal, >3 cards)
        return json.dumps({
            "topic": "Binary Search Trees",
            "is_sufficient_context": True,
            "missing_info_note": None,
            "cards": [
                {"front": "When is BST search O(log n)?", "back": "On average when balanced.", "difficulty": "medium"},
                {"front": "When is BST search O(n)?", "back": "When skewed like a linked list.", "difficulty": "medium"},
                {"front": "What does inorder traversal give?", "back": "Sorted keys on a valid BST.", "difficulty": "easy"},
                {"front": "Extra fourth card", "back": "Exceeds max_length=3 limit.", "difficulty": "hard"},
            ],
        })
    # Attempt 3: valid JSON matching StructuredStudyOutput schema
    return json.dumps({
        "topic": "Binary Search Trees",
        "is_sufficient_context": True,
        "missing_info_note": None,
        "cards": [
            {
                "front": "When is BST search O(n) vs. O(log n)?",
                "back": "O(n) when skewed like a linked list; O(log n) on average when balanced.",
                "difficulty": "medium",
            },
            {
                "front": "What does inorder traversal yield on a valid BST?",
                "back": "Visiting left, root, and right yields keys in sorted order.",
                "difficulty": "easy",
            },
        ],
    })


def strip_markdown_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


def generate_validated_output(source_notes: str, max_retries: int = 3) -> StructuredStudyOutput:
    schema_json = json.dumps(StructuredStudyOutput.model_json_schema(), indent=2)
    base_prompt = (
        "Return ONLY valid JSON matching this JSON Schema. Do not include extra commentary.\n"
        f"JSON Schema:\n{schema_json}\n\n"
        f"Source Notes:\n{source_notes}"
    )

    last_raw = ""
    last_error = ""

    for attempt in range(1, max_retries + 1):
        if attempt == 1:
            prompt = base_prompt
        else:
            # Repair prompt feeds back the exact validation/JSON error so the model fixes it
            prompt = (
                f"{base_prompt}\n\n"
                f"Previous output failed validation on attempt {attempt - 1}.\n"
                f"Error details:\n{last_error}\n"
                f"Previous raw output:\n{last_raw}\n"
                "Fix the output so it strictly conforms to the schema."
            )

        raw_response = simulate_model_response(prompt, attempt=attempt)
        last_raw = raw_response
        cleaned = strip_markdown_fences(raw_response)

        try:
            parsed_dict = json.loads(cleaned)
            validated = StructuredStudyOutput.model_validate(parsed_dict)
            print(f"[Attempt {attempt}] SUCCESS: Output passed JSON parsing and Pydantic schema validation.")
            return validated
        except json.JSONDecodeError as exc:
            last_error = f"JSONDecodeError: {exc}"
            print(f"[Attempt {attempt}] REJECTED (Invalid JSON): {last_error}")
        except ValidationError as exc:
            last_error = exc.json()
            print(f"[Attempt {attempt}] REJECTED (Schema ValidationError): {exc.error_count()} issue(s) found.")

    raise RuntimeError(f"Failed to produce valid structured output after {max_retries} attempts. Last error: {last_error}")


if __name__ == "__main__":
    sample_notes = (
        "A binary search tree (BST) has left subtree keys smaller than the root and right subtree keys larger. "
        "Worst-case search is O(n) if skewed like a linked list, average is O(log n) when balanced. "
        "Inorder traversal visits left, root, right, yielding sorted order for valid BSTs."
    )
    result = generate_validated_output(sample_notes, max_retries=3)
    print("\n--- Final Validated Typed Object ---")
    print(result.model_dump_json(indent=2))
