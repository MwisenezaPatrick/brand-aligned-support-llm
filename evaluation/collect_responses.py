"""Historical collector for the original support-scope model experiment.

The current routing layer handles support-scope questions deterministically.
This collector therefore refuses the superseded support-scope dataset.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluation.evaluate_responses import DEFAULT_DATASET, load_dataset
from training.inference.prompting import load_system_prompt, prompted_chat_session


DEFAULT_OUTPUT = Path("evaluation/reports/support_response_outputs_v1.jsonl")


def collect_responses(
    dataset_path: Path,
    output_path: Path,
    overwrite: bool = False,
) -> int:
    """Collect model-generated responses and save them as JSONL."""

    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}. "
            "Use --overwrite only if replacement is intended."
        )

    cases = load_dataset(dataset_path)
    if not cases:
        raise ValueError("The response evaluation dataset is empty.")

    categories = {case["category"] for case in cases}
    if categories == {"support_scope"}:
        raise RuntimeError(
            "The support-scope response dataset is a historical model "
            "experiment. These questions are now answered deterministically "
            "by Python routing, so model collection is disabled for this "
            "dataset. No model session was opened and no output was written."
        )

    system = load_system_prompt()
    collected: list[dict[str, str]] = []

    print(f"Cases to collect: {len(cases)}")
    print(f"Prompt version: {system.prompt_version}")
    print(f"Profile version: {system.profile_version}")
    print("Connecting to the local model server...")

    with prompted_chat_session(system) as assistant:
        for index, case in enumerate(cases, start=1):
            print(f"[{index}/{len(cases)}] Collecting {case['id']}...")

            reply = assistant.ask([
                {"role": "user", "content": case["message"]}
            ])

            if not reply.model_called:
                raise RuntimeError(
                    f"{case['id']} was handled by Python, not the model. "
                    f"Routing status: {reply.routing.status}. "
                    "No output file was written."
                )

            if not reply.content.strip():
                raise RuntimeError(
                    f"{case['id']} returned an empty response. "
                    "No output file was written."
                )

            collected.append({
                "id": case["id"],
                "response": reply.content,
            })

            print(
                f"  Model call confirmed; "
                f"{reply.chat.completion_tokens} completion tokens; "
                f"{reply.chat.wall_seconds:.2f}s"
            )

    if len(collected) != len(cases):
        raise RuntimeError("Collection count does not match dataset count.")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in collected:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    print("\n=== COLLECTION COMPLETE ===")
    print(f"Responses collected: {len(collected)}")
    print(f"Output file: {output_path}")
    print("All responses came through PromptedChat.")
    print("No evaluation scores have been calculated yet.")

    return len(collected)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Collect model responses for support-response evaluation."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help="Path to the response evaluation dataset.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Path for the collected response JSONL file.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacement of an existing output file.",
    )

    args = parser.parse_args()

    try:
        collect_responses(
            dataset_path=args.dataset,
            output_path=args.output,
            overwrite=args.overwrite,
        )
    except Exception as exc:
        parser.exit(1, f"Collection failed: {exc}\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())