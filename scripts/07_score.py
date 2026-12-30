#!/usr/bin/env python3
"""Does speculation make the text worse? Let the model without it judge.

Writes every prompt's greedy answer twice, without and with speculation. Then
the server without speculation scores every token of both texts: the gap is how
far the written token's logprob is below the best one at that position. A token
the model would have picked itself has gap 0.
"""

import argparse
import csv
import importlib
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from kazakh_mtp import bench  # noqa: E402

runner = importlib.import_module("01_bench")

MAX_TOKENS = 512
# Gaps above these are counted: near tie, clearly second best, unlikely.
LIMITS = (0.25, 1.0, 3.0)


def post(url, body):
    request = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=900) as response:
        return json.load(response)


def generate(url, model, prompt, thinking):
    """Return (prompt token ids, answer token ids)."""
    reply = post(f"{url}/v1/chat/completions", {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "return_token_ids": True,
        "chat_template_kwargs": {"enable_thinking": thinking},
    })
    return reply["prompt_token_ids"], reply["choices"][0]["token_ids"]


def gaps(scores, ids, start):
    """Gap of each token of `ids` from position `start` on.

    `scores` is vLLM's prompt_logprobs: one {token id: {"logprob": ..}} per
    position, holding the best token and the one that is there.
    """
    return [
        max(c["logprob"] for c in scores[i].values()) - scores[i][str(ids[i])]["logprob"]
        for i in range(start, len(ids))
    ]


def score(url, model, prompt_ids, answer_ids):
    ids = prompt_ids + answer_ids
    reply = post(f"{url}/v1/completions", {
        "model": model, "prompt": ids, "max_tokens": 1, "temperature": 0.0,
        "prompt_logprobs": 1,
    })
    return gaps(reply["choices"][0]["prompt_logprobs"], ids, len(prompt_ids))


def summarize(texts):
    """One result row from the per-token gaps of several texts."""
    flat = [gap for text in texts for gap in text]
    row = {"texts": len(texts), "tokens": len(flat),
           "top_pct": round(100 * sum(g <= 0 for g in flat) / len(flat), 3)}
    for limit in LIMITS:
        row[f"over_{limit}_pct"] = round(100 * sum(g > limit for g in flat) / len(flat), 4)
    row["mean_gap"] = round(sum(flat) / len(flat), 5)
    row["max_gap"] = round(max(flat), 3)
    row[f"texts_with_over_{LIMITS[1]}"] = sum(any(g > LIMITS[1] for g in t) for t in texts)
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--spec", default="kazakh-two-mtp2", choices=runner.CONFIGS)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    model, spec = runner.CONFIGS[args.spec]
    modes = (False, True)
    items = [
        {**item, "language": lang}
        for lang in runner.LANGUAGES
        for item in bench.load_prompts(ROOT / "prompts" / f"{lang}.jsonl")
    ]
    cases = [(thinking, item) for thinking in modes for item in items]

    def each(function, inputs):
        with ThreadPoolExecutor(args.concurrency) as pool:
            return list(pool.map(function, inputs))

    written = {}
    # The speculating run goes first, so the plain server is still up to score.
    with runner.Server(model, spec, args.port, args.out / "score_spec.log") as server:
        written["speculation"] = each(
            lambda c: generate(server.url, model, c[1]["prompt"], c[0]), cases)
        assert bench.read_spec_counters(server.url)["accepted_tokens"] > 0
        print("written with speculation", flush=True)
    with runner.Server(model, None, args.port, args.out / "score_plain.log") as server:
        written["plain"] = each(
            lambda c: generate(server.url, model, c[1]["prompt"], c[0]), cases)
        print("written without speculation", flush=True)
        scored = {
            source: each(lambda t: score(server.url, model, *t), texts)
            for source, texts in written.items()
        }

    rows = []
    for source in ("plain", "speculation"):
        for thinking in modes:
            for language in (*runner.LANGUAGES, "all"):
                texts = [
                    g for (t, item), g in zip(cases, scored[source])
                    if t == thinking and language in ("all", item["language"])
                ]
                rows.append({"text": source, "thinking": "on" if thinking else "off",
                             "language": language, **summarize(texts)})
    with (args.out / "scoring.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # Kept so the worst tokens can be read afterwards.
    with (args.out / "scoring_texts.jsonl").open("w") as stream:
        for source in written:
            for (thinking, item), (prompt_ids, answer_ids), g in zip(
                cases, written[source], scored[source]
            ):
                stream.write(json.dumps({
                    "text": source, "thinking": thinking, "prompt": item["id"],
                    "tokens": answer_ids, "gaps": [round(x, 4) for x in g],
                }) + "\n")
    for row in rows:
        if row["language"] == "all":
            print(row, flush=True)
    print("SCORE-END", flush=True)


if __name__ == "__main__":
    main()
