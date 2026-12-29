import importlib.util
from pathlib import Path

import pytest

from kazakh_mtp import data

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_first_trained_position_predicts_the_first_new_token():
    ids, first = data.sequence({"prompt_ids": [1, 2, 3], "output_ids": [4, 5]})
    assert ids == [1, 2, 3, 4, 5]
    assert ids[first + 2] == 4


def test_batches_keep_everything_within_the_budget():
    items = [([0] * n, 0) for n in (5, 9, 2, 7, 3)]
    groups = data.batches(items, tokens_per_batch=18)
    assert sorted(len(i) for g in groups for i, _ in g) == [2, 3, 5, 7, 9]
    assert all(len(g) * max(len(i) for i, _ in g) <= 18 for g in groups)


def test_prompts_skip_repeats_and_the_eval_set():
    script = load("03_gen_data")
    found = list(script.clean(["A  b", "a b", "eval one", "c"], {"eval one"}))
    assert found == ["A  b", "c"]
    assert sorted(script.mix({"x": [1, 2, 3], "y": [4]})) == [1, 2, 3, 4]


def test_loss_is_zero_only_when_the_head_looks_one_token_ahead():
    torch = pytest.importorskip("torch")
    script = load("04_train_mtp")
    torch.manual_seed(0)
    weight = torch.randn(11, 8)
    hidden = torch.randn(2, 6, 8)
    ids, mask = script.collate([([1] * 6, 1), ([1] * 4, 0)], "cpu")
    assert mask.tolist() == [[False, True, True, True, True], [True, True, True, False, False]]

    ahead = hidden[:, 1:]
    kl, agree, count = script.distill(ahead, hidden, weight, mask)
    assert count == 7 and agree == 7 and abs(kl.item()) < 1e-4
    kl, _, _ = script.distill(hidden[:, :-1], hidden, weight, mask)
    assert kl.item() > 0.1
