# BrandAssist AI evaluation

## Routing evaluation

The routing benchmark in `datasets/support_eval_v1.jsonl` evaluates the
Python routing layer against authored synthetic cases. Its results measure
agreement with those expected labels; they do not establish real-world
customer-support accuracy.

## Historical response-generation experiment

`datasets/support_response_eval_v1.jsonl` is retained as a historical
experiment containing six support-scope prompts.

The original Qwen model experiments using prompt versions v1, v2 and v3
returned short answers that did not meet the experiment's expected coverage.
The project subsequently moved support-scope answers into deterministic
Python routing.

Consequently:

- These six prompts no longer invoke the language model.
- `collect_responses.py` intentionally refuses this historical dataset
  before opening a model session.
- `evaluate_responses.py` may still be used to inspect previously collected
  response files, but its results must not be presented as an evaluation
  of the current deterministic routing implementation.
- The response evaluator checks phrase coverage, sentence count and a
  limited set of unsupported-claim patterns. It does not prove semantic
  correctness or factual grounding.
- Every evaluated response requires manual review.

The original prompt versions and evaluation files are preserved as
development history, not as the active support-scope execution path.
