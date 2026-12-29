#!/usr/bin/env python3
"""Let the Kazakh model answer public prompts and save the token ids (Day 3).

Each language and thinking mode gets its own share of the output tokens.
Rerunning continues where it stopped.

Prompt sources, all Apache-2.0: Aya dataset, Aya collection (language splits),
OpenAssistant OASST2.
"""

import argparse
import collections
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kazakh_mtp import bench  # noqa: E402

MODEL = "issai/Qwen3.5-4B-Kazakh"
LANGUAGE_SHARE = {"kk": 0.6, "ru": 0.2, "en": 0.2}
THINKING_SHARE = 0.25  # of output tokens, not of prompts
MAX_OUTPUT = {False: 768, True: 2048}
MAX_PROMPT_CHARS = 3000
COLLECTION = {"kk": "kazakh", "ru": "russian"}


def normal(text):
    return " ".join(text.lower().split())


def mix(groups, seed=0):
    """Shuffle each group, then take from them in turn until all are empty."""
    rng = random.Random(seed)
    queues = [list(group) for _, group in sorted(groups.items())]
    for queue in queues:
        rng.shuffle(queue)
    out = []
    while queues:
        out += [queue.pop() for queue in queues]
        queues = [queue for queue in queues if queue]
    return out


def clean(prompts, banned):
    """Drop repeats, very long prompts and anything in the eval set."""
    seen = set(banned)
    for prompt in prompts:
        key = normal(prompt)
        if key and key not in seen and len(prompt) <= MAX_PROMPT_CHARS:
            seen.add(key)
            yield prompt


def load_prompts(language, limit):
    from datasets import load_dataset

    groups = collections.defaultdict(list)
    if language in ("ru", "en"):
        code = {"ru": "rus", "en": "eng"}[language]
        aya = load_dataset("CohereLabs/aya_dataset", "default", split="train")
        groups["aya"] = [r["inputs"] for r in aya if r["language_code"] == code]
        for row in load_dataset("OpenAssistant/oasst2", split="train"):
            if (row["lang"] == language and row["role"] == "prompter"
                    and row["parent_id"] is None and not row["deleted"]):
                groups["oasst2"].append(row["text"])
    if language in COLLECTION:
        data = load_dataset(
            "CohereLabs/aya_collection_language_split", COLLECTION[language], split="train"
        )
        names = data["dataset_name"]
        rows = collections.defaultdict(list)
        for index, name in enumerate(names):
            rows[name].append(index)
        rng = random.Random(0)
        for name, indices in rows.items():
            picked = rng.sample(indices, min(len(indices), limit // 8))
            groups[name] = data.select(picked)["inputs"]
    banned = {
        normal(item["prompt"])
        for name in ("kk", "ru", "en")
        for item in bench.load_prompts(ROOT / "prompts" / f"{name}.jsonl")
    }
    return list(clean(mix(groups), banned))[:limit]


def done_ids(path):
    """Ids already saved and their output tokens per thinking mode."""
    ids, tokens = set(), collections.Counter()
    if path.exists():
        data = path.read_bytes()
        # Cut a half-written last line, so appending stays valid.
        path.write_bytes(data[: data.rfind(b"\n") + 1])
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                record = json.loads(line)
                ids.add(record["id"])
                tokens[record["thinking"]] += len(record["output_ids"])
    return ids, tokens


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tokens", type=float, default=40e6, help="output tokens in all")
    parser.add_argument("--chunk", type=int, default=2000, help="requests per save")
    parser.add_argument("--max-prompts", type=int, default=60000, help="per language")
    parser.add_argument("--out", type=Path, default=ROOT / "data")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    from vllm import LLM, SamplingParams

    llm = LLM(
        MODEL, max_model_len=4096, gpu_memory_utilization=0.9,
        language_model_only=True,
    )
    for language, share in LANGUAGE_SHARE.items():
        prompts = load_prompts(language, args.max_prompts)
        path = args.out / f"{language}.jsonl"
        ids, tokens = done_ids(path)
        used = 0
        print(language, len(prompts), "prompts", flush=True)
        for thinking in (True, False):
            budget = args.tokens * share * (THINKING_SHARE if thinking else 1 - THINKING_SHARE)
            params = SamplingParams(
                max_tokens=MAX_OUTPUT[thinking], seed=int(thinking), **bench.SAMPLING["default"]
            )
            while tokens[thinking] < budget:
                chunk = []
                while used < len(prompts) and len(chunk) < args.chunk:
                    if f"{language}-{used}" not in ids:
                        chunk.append((f"{language}-{used}", prompts[used]))
                    used += 1
                if not chunk:
                    print(language, "ran out of prompts", flush=True)
                    break
                outputs = llm.chat(
                    [[{"role": "user", "content": prompt}] for _, prompt in chunk],
                    params, chat_template_kwargs={"enable_thinking": thinking},
                    use_tqdm=False,
                )
                with path.open("a", encoding="utf-8") as stream:
                    for (key, _), output in zip(chunk, outputs):
                        answer = list(output.outputs[0].token_ids)
                        tokens[thinking] += len(answer)
                        stream.write(json.dumps({
                            "id": key, "language": language, "thinking": thinking,
                            "prompt_ids": list(output.prompt_token_ids),
                            "output_ids": answer,
                        }) + "\n")
                print(language, "thinking" if thinking else "no thinking",
                      f"{tokens[thinking] / 1e6:.2f}M of {budget / 1e6:.1f}M", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
