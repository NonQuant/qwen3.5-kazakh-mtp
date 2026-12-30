import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

score = importlib.import_module("07_score")


def test_gaps_compare_the_written_token_with_the_best():
    scores = [
        None,
        {"5": {"logprob": -0.5}},
        {"9": {"logprob": -0.25}, "6": {"logprob": -2.25}},
    ]
    assert score.gaps(scores, [1, 5, 6], 1) == [0.0, 2.0]


def test_summarize_counts_tokens_and_texts():
    row = score.summarize([[0.0, 0.25], [0.0, 4.0]])
    assert (row["tokens"], row["top_pct"], row["max_gap"]) == (4, 50.0, 4.0)
    assert row["over_0.25_pct"] == 25.0
    assert row["texts_with_over_1.0"] == 1
