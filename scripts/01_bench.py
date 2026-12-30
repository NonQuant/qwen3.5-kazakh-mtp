#!/usr/bin/env python3
"""Run the baseline benchmark matrix and write results/*.csv.

For each server config this starts `vllm serve`, runs every missing cell and
appends it to the raw CSV, so an interrupted run resumes where it stopped.

Two suites:
  accept  every prompt once at concurrency 32: acceptance per language
  speed   a fixed prompt subset at each concurrency, repeated for timing
"""

import argparse
import csv
import itertools
import json
import os
import signal
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kazakh_mtp import bench  # noqa: E402

BASE = "Qwen/Qwen3.5-4B"
KAZAKH = "issai/Qwen3.5-4B-Kazakh"
# Made by 02_transplant.py. Relative to the repo root.
TRANSPLANT = "checkpoints/kazakh-transplant"
# Made by 05_export.py.
TRAINED = "checkpoints/kazakh-mtp"
# The same, with the second guess trained.
TRAINED_TWO = "checkpoints/kazakh-mtp-two"


def mtp(tokens):
    return {"method": "mtp", "num_speculative_tokens": tokens}


def ngram(tokens):
    return {
        "method": "ngram",
        "num_speculative_tokens": tokens,
        "prompt_lookup_min": 2,
        "prompt_lookup_max": 4,
    }


CONFIGS = {
    "base": (BASE, None),
    "base-mtp1": (BASE, mtp(1)),
    "base-mtp2": (BASE, mtp(2)),
    "base-mtp3": (BASE, mtp(3)),
    "kazakh": (KAZAKH, None),
    "kazakh-ngram1": (KAZAKH, ngram(1)),
    "kazakh-ngram2": (KAZAKH, ngram(2)),
    "kazakh-ngram3": (KAZAKH, ngram(3)),
    "kazakh-mtp2": (TRANSPLANT, mtp(2)),
    "kazakh-trained-mtp1": (TRAINED, mtp(1)),
    "kazakh-trained-mtp2": (TRAINED, mtp(2)),
    "kazakh-two-mtp1": (TRAINED_TWO, mtp(1)),
    "kazakh-two-mtp2": (TRAINED_TWO, mtp(2)),
    "kazakh-two-mtp3": (TRAINED_TWO, mtp(3)),
}
LANGUAGES = ("kk", "ru", "en")
KEY = ("suite", "config", "language", "thinking", "sampling", "concurrency", "repeat")
TIMED = (
    "throughput_tok_s",
    "decode_tok_s_per_user",
    "ttft_p50_ms",
    "ttft_p99_ms",
    "itl_p50_ms",
    "itl_p99_ms",
    "tpot_p50_ms",
)


class Server:
    def __init__(self, model, spec, port, log_path, extra=()):
        self.url = f"http://127.0.0.1:{port}"
        command = [
            "vllm", "serve", model,
            "--host", "127.0.0.1", "--port", str(port),
            "--max-model-len", "4096",
            "--gpu-memory-utilization", "0.90",
            "--language-model-only",
            "--no-enable-prefix-caching",
        ]
        if spec:
            command += ["--speculative-config", json.dumps(spec)]
        command += extra
        self.command = command
        self.log_path = log_path

    def __enter__(self):
        if self._healthy():
            raise RuntimeError(f"something already serves {self.url}")
        self.log = open(self.log_path, "w")
        env = {**os.environ, "HF_HUB_OFFLINE": "1"}
        env["PATH"] = f"{Path(sys.executable).parent}:{env['PATH']}"
        # Own process group, so the engine workers are stopped with the server.
        self.process = subprocess.Popen(
            self.command, stdout=self.log, stderr=subprocess.STDOUT,
            env=env, start_new_session=True,
        )
        deadline = time.time() + 900
        while not self._healthy():
            if self.process.poll() is not None or time.time() > deadline:
                self.__exit__()
                raise RuntimeError(f"server did not start, see {self.log_path}")
            time.sleep(5)
        return self

    def __exit__(self, *_):
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(self.process.pid, sig)
                self.process.wait(timeout=60)
            except ProcessLookupError:
                break
            except subprocess.TimeoutExpired:
                continue
        self.log.close()
        time.sleep(10)  # let the driver release GPU memory

    def _healthy(self):
        try:
            with urllib.request.urlopen(f"{self.url}/health", timeout=5):
                return True
        except OSError:
            return False


def cells(args, config):
    if "accept" in args.suites:
        for language, thinking, sampling in itertools.product(
            args.languages, args.thinking, args.sampling
        ):
            yield ("accept", config, language, thinking, sampling, 32, 1)
    if "speed" in args.suites:
        # Repeats are the outer loop, so reruns are separated in time.
        for repeat in range(1, args.repeats + 1):
            for language, thinking, sampling, concurrency in itertools.product(
                args.languages, args.thinking, args.sampling, args.concurrency
            ):
                yield ("speed", config, language, thinking, sampling, concurrency, repeat)


def read_rows(path):
    if not path.exists():
        return []
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def append_row(path, row):
    new = not path.exists()
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)
        # The GPU machine can lose power mid-run, so get each row onto disk.
        stream.flush()
        os.fsync(stream.fileno())


def aggregate(raw_path, out_path):
    """Median over repeats, plus the spread of throughput between them."""
    groups = {}
    for row in read_rows(raw_path):
        groups.setdefault(tuple(row[k] for k in KEY[:-1]), []).append(row)
    out = []
    for rows in groups.values():
        merged = {k: v for k, v in rows[0].items() if k != "repeat"}
        merged["repeats"] = len(rows)
        for column in rows[0]:
            if column in KEY or column in ("model", "gpu"):
                continue
            values = [float(r[column]) for r in rows if r[column] != ""]
            merged[column] = round(statistics.median(values), 3) if values else ""
        speeds = [float(r["throughput_tok_s"]) for r in rows]
        middle = statistics.median(speeds)
        merged["throughput_spread_pct"] = (
            round(100 * max(abs(s - middle) for s in speeds) / middle, 2)
            if len(speeds) > 1
            else ""
        )
        out.append(merged)
    if out:
        with out_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(out[0]))
            writer.writeheader()
            writer.writerows(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=CONFIGS)
    parser.add_argument("--suites", nargs="+", default=["accept", "speed"])
    parser.add_argument("--languages", nargs="+", default=list(LANGUAGES))
    parser.add_argument("--thinking", nargs="+", default=["off", "on"])
    parser.add_argument("--sampling", nargs="+", default=list(bench.SAMPLING))
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 4, 16, 32])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--speed-prompts", nargs="+", type=int, default=[8, 16, 32, 64],
        help="prompts per speed cell, one number for each --concurrency value",
    )
    parser.add_argument("--accept-prompts", type=int, help="default: all")
    parser.add_argument("--max-tokens", type=int, help="override 512 / 2048")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args(argv)
    if len(args.speed_prompts) != len(args.concurrency):
        parser.error("--speed-prompts needs one number per --concurrency value")

    args.out.mkdir(parents=True, exist_ok=True)
    logs = args.out / "logs"
    logs.mkdir(exist_ok=True)
    raw = args.out / "baselines_raw.csv"
    prompts = {
        lang: bench.load_prompts(ROOT / "prompts" / f"{lang}.jsonl")
        for lang in LANGUAGES
    }
    size = dict(zip(args.concurrency, args.speed_prompts))

    from transformers import AutoTokenizer

    per_word = {}
    for model in {CONFIGS[c][0] for c in args.configs}:
        tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
        for lang, items in prompts.items():
            texts = [item["prompt"] for item in items]
            per_word[model, lang] = round(bench.tokens_per_word(tokenizer, texts), 3)

    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
    ).strip()

    failed = []
    for config in args.configs:
        done = {tuple(row[k] for k in KEY) for row in read_rows(raw)}
        todo = [c for c in cells(args, config) if tuple(map(str, c)) not in done]
        if not todo:
            continue
        model, spec = CONFIGS[config]
        try:
            with Server(model, spec, args.port, logs / f"{config}.log") as server:
                # Warm up compilation and caches before anything is timed.
                for thinking in (False, True):
                    bench.run_cell(
                        server.url, model, prompts["en"][:32], thinking=thinking,
                        sampling="default", concurrency=32, max_tokens=64,
                    )
                for cell in todo:
                    suite, _, language, thinking, sampling, concurrency, _ = cell
                    count = args.accept_prompts if suite == "accept" else size[concurrency]
                    row, results = bench.run_cell(
                        server.url, model, prompts[language][:count],
                        thinking=thinking == "on", sampling=sampling,
                        concurrency=concurrency, max_tokens=args.max_tokens,
                    )
                    append_row(raw, {
                        **dict(zip(KEY, cell)), "model": model, "gpu": gpu, **row,
                        "prompt_tokens_per_word": per_word[model, language],
                    })
                    if suite == "accept":
                        name = f"{config}_{language}_{thinking}_{sampling}.jsonl"
                        with open(logs / name, "w", encoding="utf-8") as stream:
                            for item, result in zip(prompts[language], results):
                                record = {
                                    "id": item["id"], "tokens": result["tokens"],
                                    "finish": result["finish"], "text": result["text"],
                                }
                                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                    aggregate(raw, args.out / "baselines.csv")
                    print(time.strftime("%H:%M:%S"), *cell, row["throughput_tok_s"],
                          row["mean_acceptance_length"], flush=True)
        except Exception as error:  # one broken config must not stop the rest
            print(f"FAILED {config}: {error}", file=sys.stderr, flush=True)
            failed.append(config)
    aggregate(raw, args.out / "baselines.csv")
    print("done" if not failed else f"done, failed: {failed}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
