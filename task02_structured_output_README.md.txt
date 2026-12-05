Task 02: Structured Output (Artificial Intelligence & Generative AI)
Overview
This project implements a small, deterministic Python pipeline (structured_output.py) that enforces a strict JSON schema on model outputs, validates every response using Pydantic, rejects invalid or malformed outputs, and runs a repair/retry loop until valid typed data is returned.
What It Includes
1. Strict Schema (StructuredStudyOutput & StudyCard): Defines required fields, string length bounds, allowed difficulty literals ("easy", "medium", "hard"), and a maximum flashcard count (max_length=3).
2. Validation & Rejection: Strips optional markdown code fences, parses JSON with json.loads, and validates types/constraints with model_validate. Malformed JSON or schema mismatches raise errors and are rejected rather than passed downstream.
3. Repair & Retry Loop: On failure, generate_validated_output constructs a repair prompt including the specific error message and prior output, retrying up to max_retries until a valid typed object is returned.
Key Engineering Decisions
* Pydantic v2 (BaseModel + ValidationError): Chosen for clear type enforcement, automatic JSON Schema generation (model_json_schema()), and structured error details.
* Offline-first simulated responses (simulate_model_response): Included by default so reviewers can run the script immediately without needing an external API key or billing setup, while keeping a clear place to plug in a live LLM client.
How to Run
1. Install Pydantic (v2+):
pip install pydantic
2. Run the script:
python structured_output.py
