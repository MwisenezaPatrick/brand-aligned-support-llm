# Inference limitations: Qwen3.5-0.8B Q4_K_M

## Current verification status

The local inference mechanism and evidence-grounded product-support path have been tested. A live smoke test using the application integration verified:

- A supported premium-kettle capacity question invoked the model using `support-system-v2` and returned the evidence-backed capacity of 1.7 litres.
- An unsupported automatic-shutoff question was escalated by Python without invoking the model.
- The local `llama.cpp` health endpoint returned `status: ok` during verification.
- The complete automated test suite passed 869 tests in the latest recorded run.

The 15-case v2 benchmark passed its execution checks, its deterministic semantic checks passed 15/15, and the project-owner human review recorded 15 approvals. These results apply only to the tested synthetic benchmark.

## Hardware and resource constraints

- Development machine: 8 GB RAM, AMD Ryzen 5 5625U, integrated Radeon graphics.
- Inference: local CPU-based `llama.cpp` server.
- Server endpoint: `http://127.0.0.1:8080`.
- Model: Qwen3.5-0.8B Q4_K_M.

An earlier resource measurement recorded approximately 1,295 MB of server private memory and 0.70 GB of free system RAM. These are historical measurements, not guaranteed current values. Local inference can compete with other applications for limited memory.

Fine-tuning and larger training workloads are not intended for this laptop. They require a suitable cloud or hosted environment.

## Thinking behavior

The client disables model thinking output by default. Earlier tests showed that enabling thinking could consume the token limit without producing a usable final answer. Disabling thinking allowed the tested request to finish with `finish_reason=stop`.

## Grounding and unsupported claims

The active product-support path uses retrieval, evidence eligibility checks, a versioned grounded prompt, and deterministic Python escalation.

- Only approved product descriptions, materials, capacities, and explicitly listed features are eligible for the tested model path.
- Unsupported product facts are escalated rather than answered from model knowledge.
- Mixed supported and unsupported requests follow an all-or-nothing escalation policy.
- The model is not connected to live inventory, payment, order, delivery, or customer-account systems.

These controls reduce the tested risks but do not prove that every model response is factually correct. The 15-case benchmark is small and synthetic. The deterministic semantic evaluator checks specific expected behaviors; it is not a general-purpose semantic verifier.

## Escalation and multi-topic handling

Python routing handles deterministic escalation and team selection. The live smoke test verified one supported model response and one unsupported Python escalation. This does not establish correct handling of every possible topic combination or escalation scenario.

## Safety and injury: not suitable for critical use

The prototype is not designed or validated for emergency or safety-critical advice. Messages involving fire, injury, electric shock, gas, or other urgent hazards must not rely on this application for emergency guidance.

## Prompt and model limitations

- Small models can omit details, misunderstand requests, or produce unsupported statements.
- Plain-text reasoning output may not always be detected by the client.
- No general-purpose output verifier guarantees correctness for arbitrary user requests.
- Prompt compliance in a small benchmark does not establish robustness against all prompt injection or adversarial inputs.
- Local response latency depends on available memory, CPU load, context length, and model settings.

## Data and evaluation limitations

- Product knowledge and support examples are synthetic.
- The v2 benchmark contains 15 cases, not a representative sample of real customer traffic.
- The human review was completed by the project owner and is not an independent external audit.
- The historical test split contains eight synthetic conversations from two customers; it cannot establish generalization or validate 90% or 95% performance targets.
- The demonstration data is English-only.
- Passing automated tests does not establish production readiness.

## Deferred engineering limitations

1. **Demo brand name:** NairobiTech Store is fictional demonstration branding. Confirm name availability before any external commercial use.
2. **Raw model-client scan:** The existing source scan is a limited regex-based tripwire. It does not detect every possible alias, indirect call, direct HTTP client, notebook, or code location.
3. **Output assurance:** The application does not have a general-purpose deterministic verifier for every possible generated statement.
4. **Deployment:** The project has not been certified, security-audited, or approved for production customer use.

## Intended use

BrandAssist AI is an educational and portfolio prototype demonstrating evidence retrieval, controlled local inference, deterministic escalation, evaluation, and human-review traceability. It must not be represented as a production-ready customer-support system.
