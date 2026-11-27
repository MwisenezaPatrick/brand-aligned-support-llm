from pathlib import Path

import pytest

from evaluation.collect_responses import collect_responses


def test_collector_refuses_historical_support_scope_dataset(tmp_path):
    dataset = (
        Path(__file__).resolve().parents[1]
        / "evaluation"
        / "datasets"
        / "support_response_eval_v1.jsonl"
    )
    output = tmp_path / "responses.jsonl"

    with pytest.raises(RuntimeError, match="historical model experiment"):
        collect_responses(dataset, output)

    assert not output.exists()
