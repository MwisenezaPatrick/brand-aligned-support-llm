# BrandAssist AI evaluation

## Evaluation overview

The project uses separate evaluations for Python routing, historical response generation, and evidence-grounded product support. Results from one evaluation must not be presented as results from another.

## Routing evaluation

The routing benchmark in `datasets/support_eval_v1.jsonl` evaluates the Python routing layer against authored synthetic cases. Its results measure agreement with expected labels; they do not establish real-world customer-support accuracy.

## Historical response-generation experiment

`datasets/support_response_eval_v1.jsonl` is retained as a historical experiment containing six support-scope prompts.

The original Qwen model experiments using prompt versions v1, v2 and v3 returned short answers that did not meet the experiment's expected coverage. The project subsequently moved support-scope answers into deterministic Python routing.

Consequently:

- These six prompts no longer invoke the language model.
- `collect_responses.py` intentionally refuses this historical dataset before opening a model session.
- `evaluate_responses.py` may still inspect previously collected response files, but its results are not an evaluation of the current deterministic routing implementation.
- The response evaluator checks phrase coverage, sentence count, and a limited set of unsupported-claim patterns. It does not prove semantic correctness or factual grounding.
- Every evaluated response requires manual review.

The original prompt versions and evaluation files are preserved as development history, not as the active support-scope execution path.

## Evidence-grounded product benchmark

The active product benchmark is `datasets/grounded_product_eval_v2.jsonl`. It contains 15 synthetic cases covering supported product descriptions, materials, capacities and features, unsupported product claims, and mixed supported/unsupported requests.

The original nine v1 cases are preserved unchanged in v2. Six additional cases extend coverage.

Run the benchmark with the local `llama.cpp` server available at `http://127.0.0.1:8080`:

```powershell
.\.venv\Scripts\python.exe -m evaluation.evaluate_grounded_products --dataset evaluation/datasets/grounded_product_eval_v2.jsonl
```

The evaluator saves a timestamped JSON report in `evaluation/reports/`. Execution checks include retrieval status, expected facts, model-call behavior, prompt version, and model finish reason. Each case is marked for manual review.

## Deterministic semantic grounding checks

Run the semantic evaluator against an execution report:

```powershell
.\.venv\Scripts\python.exe -m evaluation.evaluate_semantic_grounding --report evaluation/reports/grounded_product_eval_20261201T170712Z.json --dataset evaluation/datasets/grounded_product_eval_v2.jsonl --output evaluation/reports/semantic_grounding_v2_rechecked.json
```

The semantic evaluator checks recorded execution outcomes, expected facts, approved knowledge, required answer phrases, unsupported claims, and escalation behavior. It does not make a model call.

These checks are deterministic and specific to the synthetic benchmark. They do not establish general language understanding or guarantee factual accuracy on unseen requests.

## Human review

The project-owner human review is recorded in `reviews/grounded_product_human_review_v2.json`.

It contains 15 confirmed approvals, including the six additional v2 cases. The review records the actual answers, decisions, reasons, and the carried-forward v1 decision history.

Validate the review record with:

```powershell
.\.venv\Scripts\python.exe evaluation/validate_human_review_v2.py
```

The review is a project-owner assessment, not an independent external audit.

## Recorded results — 1 December 2026

| Measure | Result |
|---|---:|
| Benchmark cases | 15 |
| Execution checks passed | 15/15 |
| Model calls | 9 |
| Deterministic escalations | 6 |
| Semantic checks passed | 15/15 |
| Project-owner human approvals | 15/15 |

The execution report initially recorded all manual reviews as pending. The separate human-review record documents the subsequent completed review. Later benchmark reruns are execution-only evidence and must not be described as independently human-reviewed.

## Limitations

- All product and customer-support data is synthetic.
- The benchmark contains only 15 cases and does not represent broad customer traffic.
- Human review was completed by the project owner, not an independent auditor.
- Deterministic semantic checks are targeted assertions, not a general-purpose model-quality metric.
- Passing tests and benchmark cases do not establish production readiness.
- The application has no live commerce, account, payment, inventory, or order integrations.
