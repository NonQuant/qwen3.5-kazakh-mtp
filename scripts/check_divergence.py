#!/usr/bin/env python3
"""How close was the call where speculation changed a greedy output?

Both servers answer one prompt at a time with logprobs. At the first token
where they differ, record the gap between the two best candidates. A gap near
zero points to floating point noise, a large gap to a wrong model state.
"""

import argparse
import csv
import importlib
import json
import statistics
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from kazakh_mtp import bench  # noqa: E402

runner = importlib.import_module("01_bench")

PAIRS = (("base", "base-mtp2"), ("kazakh", "kazakh-ngram2"))


def generate(url, model, prompt, max_tokens):
    """Return [(token, gap between the two best logprobs)]."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "logprobs": True,
        "top_logprobs": 2,
        "chat_template_kwargs": {"enable_thinking": False},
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prompts", type=int, default=20, help="per language")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args(argv)
    logs = args.out / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    prompts = [
        item
        for lang in runner.LANGUAGES
        for item in bench.load_prompts(ROOT / "prompts" / f"{lang}.jsonl")[: args.prompts]
    ]
    rows = []
    for pair in PAIRS:
        outputs = []
        for config in pair:
            model, spec = runner.CONFIGS[config]
            log = logs / f"divergence_{config}.log"
            with runner.Server(model, spec, args.port, log) as server:
                outputs.append(
                    [generate(server.url, model, p["prompt"], args.max_tokens) for p in prompts]
                )
        every_gap = [gap for answer in outputs[0] for _, gap in answer]
        for item, plain, spec in zip(prompts, *outputs):
            for index, (a, b) in enumerate(zip(plain, spec)):
                if a[0] != b[0]:
                    rows.append([pair[1], item["id"], index, round(a[1], 4), round(b[1], 4)])
                    break
        gaps = [max(row[3], row[4]) for row in rows if row[0] == pair[1]]
        print(
            pair[1], f"diverged {len(gaps)}/{len(prompts)}",
            f"median gap there {statistics.median(gaps) if gaps else None}",
            f"largest {max(gaps, default=None)}",
            f"median gap over all tokens {round(statistics.median(every_gap), 3)}",
            flush=True,
        )
    with (args.out / "greedy_divergence.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["config", "prompt", "token_index", "gap_without", "gap_with"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
