"""Greedy output with MTP on has to match MTP off, except at near ties.

The GPU test runs only with EXACTNESS_MODEL set to a checkpoint that has an
MTP head:

    EXACTNESS_MODEL=checkpoints/kazakh-transplant pytest -s tests/test_exactness.py

It sends one request at a time. A prompt passes if both outputs are the same,
or if at the first differing token the two best candidates of the run without
MTP are at most NEAR_TIE apart in logprob. The gap with MTP is only recorded.
EXACTNESS_OUT names a CSV for the details.
"""

import csv
import importlib
import json
import os
import sys
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from kazakh_mtp import bench  # noqa: E402

runner = importlib.import_module("01_bench")

NEAR_TIE = 0.25
MAX_TOKENS = 512


def first_difference(plain, spec):
    """Compare two lists of (token, top-two gap).

    Returns None if the tokens match, else (index, plain gap, spec gap). The
    gaps are None if one output is just shorter than the other.
    """
    for index, (a, b) in enumerate(zip(plain, spec)):
        if a[0] != b[0]:
            return index, a[1], b[1]
    if len(plain) != len(spec):
        return min(len(plain), len(spec)), None, None
    return None


def passes(difference):
    if difference is None:
        return True
    _, plain_gap, _ = difference
    # No gap means one output is only shorter, which is never a near tie.
    return plain_gap is not None and plain_gap <= NEAR_TIE + 1e-6


@pytest.mark.parametrize(
    "plain, spec, expected",
    [
        ([("a", 2.0)], [("a", 2.0)], True),
        ([("a", 2.0), ("b", 0.25)], [("a", 2.0), ("c", 0.125)], True),
        ([("a", 2.0), ("b", 0.375)], [("a", 2.0), ("c", 0.0)], False),
        ([("a", 2.0), ("b", 0.0)], [("a", 2.0), ("c", 0.375)], True),
        ([("a", 2.0)], [("a", 2.0), ("b", 0.0)], False),
    ],
)
def test_near_tie_rule(plain, spec, expected):
    assert passes(first_difference(plain, spec)) is expected


def generate(url, model, prompt, thinking):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "logprobs": True,
        "top_logprobs": 2,
        "return_tokens_as_token_ids": True,
        "skip_special_tokens": False,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    request = urllib.request.Request(
        f"{url}/v1/chat/completions", json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        content = json.load(response)["choices"][0]["logprobs"]["content"]
    return [
        (
            item["token"],
            abs(item["top_logprobs"][0]["logprob"] - item["top_logprobs"][1]["logprob"]),
        )
        for item in content
    ]


@pytest.mark.skipif("EXACTNESS_MODEL" not in os.environ, reason="needs a GPU and a checkpoint")
def test_mtp_output_matches(tmp_path):
    model = os.environ["EXACTNESS_MODEL"]
    out = Path(os.environ.get("EXACTNESS_OUT", tmp_path / "exactness.csv"))
    prompts = [
        item
        for lang in runner.LANGUAGES
        for item in bench.load_prompts(ROOT / "prompts" / f"{lang}.jsonl")
    ]
    modes = (False, True)
    outputs, accepted = {}, 0
    for name, spec in (("plain", None), ("mtp", runner.mtp(2))):
        log = out.with_name(f"exactness_{name}.log")
        with runner.Server(model, spec, 8000, log) as server:
            for thinking in modes:
                outputs[name, thinking] = []
                for count, item in enumerate(prompts, 1):
                    outputs[name, thinking].append(
                        generate(server.url, model, item["prompt"], thinking)
                    )
                    if count % 100 == 0:
                        print(name, "thinking" if thinking else "no thinking", count, flush=True)
            if spec:
                accepted = bench.read_spec_counters(server.url)["accepted_tokens"]
    # Without this a server that silently ignored the head would pass.
    assert accepted > 0, "the head never drafted an accepted token"

    failures, differing = [], 0
    with out.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["thinking", "prompt", "tokens_plain", "tokens_mtp",
             "differs_at", "gap_plain", "gap_mtp", "passed"]
        )
        for thinking in modes:
            for item, plain, spec in zip(prompts, outputs["plain", thinking], outputs["mtp", thinking]):
                difference = first_difference(plain, spec)
                ok = passes(difference)
                differing += difference is not None
                if not ok:
                    failures.append((thinking, item["id"], difference))
                writer.writerow(
                    ["on" if thinking else "off", item["id"], len(plain), len(spec),
                     *(difference or ("", "", "")), int(ok)]
                )
    total = len(prompts) * len(modes)
    print(f"identical {total - differing}/{total}, near ties {differing - len(failures)}, "
          f"failed {len(failures)}")
    assert not failures
