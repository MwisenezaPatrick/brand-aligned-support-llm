# BrandAssist AI

**An evidence-grounded customer-support LLM prototype**

BrandAssist AI demonstrates how a small language model can answer narrowly scoped customer-support questions using approved product evidence, while escalating unsupported requests instead of inventing product details.

The demonstration uses a fictional NairobiTech Store and synthetic product information. It is a portfolio engineering prototype, not a deployed customer-support service.

## Key capabilities

- Synthetic support-data ingestion, validation, cleaning, and redaction.
- Configurable brand profile and versioned system prompts.
- Rule-based topic routing and deterministic escalation.
- Product knowledge retrieval and evidence validation.
- Model-eligibility checks before inference.
- Grounded prompt construction using approved product facts.
- Local inference through `llama.cpp`.
- Structured interaction records and evaluation reports.
- Automated tests, deterministic semantic checks, and human-review validation.

## Architecture

```mermaid
flowchart TD
    A[Customer message] --> B[Python routing]
    B --> C{Eligible question?}
    C -- No --> H[Python escalation]
    C -- Yes --> D[Product retrieval]
    D --> E{Complete evidence?}
    E -- No --> H
    E -- Yes --> F[Profile and prompt checks]
    F --> G{Eligible for model?}
    G -- No --> H
    G -- Yes --> I[Grounded v2 prompt]
    I --> J[Local llama.cpp model]
    J --> K[Answer and interaction record]
```


## Requirements

- Python 3.11 recommended.
- Git.
- A local `llama.cpp` server.
- A compatible GGUF model.
- Sufficient memory for local inference.

The development benchmark used Qwen3.5-0.8B Q4_K_M through a local `llama.cpp` server. The model file is not included in this repository.

## Installation

Run from the repository root in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Start your local `llama.cpp` server at `http://127.0.0.1:8080`.

Check server health:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8080/health"
```

## Automated tests

Run the complete test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The most recent full test run passed **870 tests**.

## Grounded product benchmark

The expanded benchmark is `evaluation/datasets/grounded_product_eval_v2.jsonl`.

With the local model server running:

```powershell
.\.venv\Scripts\python.exe -m evaluation.evaluate_grounded_products --dataset evaluation/datasets/grounded_product_eval_v2.jsonl
```

The evaluator creates a timestamped report under `evaluation/reports/`.

## Deterministic semantic evaluation

```powershell
.\.venv\Scripts\python.exe -m evaluation.evaluate_semantic_grounding --report evaluation/reports/grounded_product_eval_20261201T170712Z.json --dataset evaluation/datasets/grounded_product_eval_v2.jsonl --output evaluation/reports/semantic_grounding_v2_rechecked.json
```

## Validate human review

```powershell
.\.venv\Scripts\python.exe evaluation/validate_human_review_v2.py
```

## Recorded results â€” 1 December 2026

| Measure | Result |
|---|---:|
| Benchmark cases | 15 |
| Execution checks passed | 15/15 |
| Execution checks failed | 0 |
| Model calls | 9 |
| Deterministic escalations | 6 |
| Semantic checks passed | 15/15 |
| Project-owner human approvals | 15/15 |

Evidence files:

- `evaluation/reports/grounded_product_eval_20261201T170712Z.json`
- `evaluation/reports/semantic_grounding_v2_20261201T170712Z_rechecked.json`
- `evaluation/reviews/grounded_product_human_review_v2.json`

The benchmark execution report initially marked human reviews as pending. The separate project-owner review record documents the subsequent 15 approvals.

## Limitations

- The benchmark contains 15 synthetic cases and a small fictional product catalogue.
- The human review was completed by the project owner, not an independent external auditor.
- Deterministic semantic checks do not establish general semantic understanding.
- The model may make errors outside the tested scenarios.
- There are no live inventory, payment, order, delivery, or customer-account integrations.
- This repository does not contain a deployed production frontend or customer-support API.
- The prototype is not suitable for emergency or safety-critical advice.
- The demonstration data is English-only.
- Local inference is subject to hardware and latency constraints.

See `docs/inference_limitations.md` and `evaluation/README.md` for further details.

## Project status

The expanded benchmark, deterministic semantic checks, project-owner human review, and live supported/unsupported inference smoke tests have been completed.

BrandAssist AI is a portfolio demonstration of retrieval grounding, controlled LLM inference, deterministic escalation, evaluation methodology, and review traceability. It is not certified or approved for production customer use.

## License

No open-source license has been declared. All product and customer-support demonstration data is synthetic.
