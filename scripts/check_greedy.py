#!/usr/bin/env python3
"""Find out what changes greedy output: rerunning, batching or speculation.

Each config answers the same prompts twice one at a time and once at
concurrency 32. Texts are saved and compared pairwise.
"""

import argparse
import csv
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from kazakh_mtp import bench  # noqa: E402

runner = importlib.import_module("01_bench")

PAIRS = (("base", "base-mtp2"), ("kazakh", "kazakh-ngram2"))
RUNS = (("single", 1), ("again", 1), ("batched", 32))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prompts", type=int, default=20, help="per language")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument(
        "--serve-args", nargs=argparse.REMAINDER, default=[],
        help="everything after this is passed to vllm serve",
    )
    args = parser.parse_args(argv)
    logs = args.out / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    prompts = [
        item
        for lang in runner.LANGUAGES
        for item in bench.load_prompts(ROOT / "prompts" / f"{lang}.jsonl")[: args.prompts]
    ]
    texts = {}
    for config in (name for pair in PAIRS for name in pair):
        model, spec = runner.CONFIGS[config]
        with runner.Server(model, spec, args.port, logs / f"greedy_{config}.log", args.serve_args) as server:
            for run, concurrency in RUNS:
                _, results = bench.run_cell(
                    server.url, model, prompts, thinking=False, sampling="greedy",
                    concurrency=concurrency, max_tokens=args.max_tokens,
                )
                texts[config, run] = [r["text"] for r in results]
                print(config, run, "done", flush=True)
        saved = {run: texts[config, run] for run, _ in RUNS}
        (logs / f"greedy_{config}.json").write_text(json.dumps(saved, ensure_ascii=False))

    comparisons = []
    for plain, spec in PAIRS:
        for config in (plain, spec):
            comparisons.append(("rerun", config, "single", config, "again"))
            comparisons.append(("batching", config, "single", config, "batched"))
        comparisons.append(("speculation", plain, "single", spec, "single"))
    with (args.out / "greedy_check.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["difference", "a", "b", "identical", "prompts"])
        for kind, config_a, run_a, config_b, run_b in comparisons:
            same = sum(
                a == b for a, b in zip(texts[config_a, run_a], texts[config_b, run_b])
            )
            row = [kind, f"{config_a}/{run_a}", f"{config_b}/{run_b}", same, len(prompts)]
            writer.writerow(row)
            print(*row, flush=True)


if __name__ == "__main__":
    main()
