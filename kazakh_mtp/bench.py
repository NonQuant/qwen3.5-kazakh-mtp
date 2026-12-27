"""Benchmark client for the vLLM OpenAI API.

One "cell" is a fixed list of prompts sent at a fixed concurrency with fixed
generation settings. Speculative decoding counters are read from /metrics
before and after the cell, so nothing else may use the server meanwhile.
"""

import asyncio
import json
import time
import urllib.request

SAMPLING = {
    "default": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
    "greedy": {"temperature": 0.0},
}
MAX_TOKENS = {False: 512, True: 2048}  # keyed by thinking on/off
SPEC_COUNTERS = {
    "drafts": "vllm:spec_decode_num_drafts_total",
    "draft_tokens": "vllm:spec_decode_num_draft_tokens_total",
    "accepted_tokens": "vllm:spec_decode_num_accepted_tokens_total",
}


def load_prompts(path):
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def parse_spec_counters(text):
    """Sum each spec decoding counter over its label sets."""
    totals = dict.fromkeys(SPEC_COUNTERS, 0.0)
    for line in text.splitlines():
        name = line.split("{", 1)[0].split(" ", 1)[0]
        for key, counter in SPEC_COUNTERS.items():
            if name == counter:
                totals[key] += float(line.rsplit(" ", 1)[1])
    return totals


def read_spec_counters(url):
    with urllib.request.urlopen(f"{url}/metrics", timeout=30) as response:
        return parse_spec_counters(response.read().decode())


def percentile(values, q):
    """Linear-interpolated percentile, q in [0, 100]."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def tokens_per_word(tokenizer, texts):
    """Tokens per whitespace-separated word, without special tokens."""
    tokens = sum(len(tokenizer.encode(t, add_special_tokens=False)) for t in texts)
    return tokens / sum(len(t.split()) for t in texts)


async def request_one(session, url, body):
    start = time.perf_counter()
    stamps, parts, usage, finish = [], [], None, None
    async with session.post(f"{url}/v1/chat/completions", json=body) as response:
        if response.status != 200:
            raise RuntimeError(f"{response.status}: {await response.text()}")
        async for raw in response.content:
            line = raw.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            chunk = json.loads(data)
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {})
                text = delta.get("content") or delta.get("reasoning") or ""
                if text:
                    stamps.append(time.perf_counter())
                    parts.append(text)
                finish = choice.get("finish_reason") or finish
    if usage is None or not stamps:
        raise RuntimeError("stream ended without tokens or usage")
    return {
        "start": start,
        "stamps": stamps,
        "text": "".join(parts),
        "tokens": usage["completion_tokens"],
        "finish": finish,
    }


async def _run_requests(url, bodies, concurrency):
    # Imported here so the pure helpers work without the serving environment.
    import aiohttp

    limit = asyncio.Semaphore(concurrency)
    timeout = aiohttp.ClientTimeout(total=None, sock_read=600)
    connector = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:

        async def bounded(body):
            async with limit:
                return await request_one(session, url, body)

        begin = time.perf_counter()
        results = await asyncio.gather(*(bounded(body) for body in bodies))
        return results, time.perf_counter() - begin


def summarize(results, wall, counters):
    """Turn request records and spec counter deltas into one result row."""
    tokens = sum(r["tokens"] for r in results)
    ttft = [r["stamps"][0] - r["start"] for r in results]
    # A chunk carries every token of one engine step, so with speculation the
    # gap between chunks covers several tokens.
    gaps = [b - a for r in results for a, b in zip(r["stamps"], r["stamps"][1:])]
    decode = [
        (r["tokens"] - 1) / (r["stamps"][-1] - r["stamps"][0])
        for r in results
        if len(r["stamps"]) > 1
    ]
    per_token = [
        (r["stamps"][-1] - r["stamps"][0]) / (r["tokens"] - 1)
        for r in results
        if r["tokens"] > 1
    ]
    drafts = counters["drafts"]
    accepted = counters["accepted_tokens"]
    drafted = counters["draft_tokens"]

    def ms(value):
        return None if value is None else round(value * 1000, 2)

    return {
        "requests": len(results),
        "output_tokens": tokens,
        "wall_s": round(wall, 2),
        "throughput_tok_s": round(tokens / wall, 2),
        "decode_tok_s_per_user": round(percentile(decode, 50) or 0, 2),
        "ttft_p50_ms": ms(percentile(ttft, 50)),
        "ttft_p99_ms": ms(percentile(ttft, 99)),
        "itl_p50_ms": ms(percentile(gaps, 50)),
        "itl_p99_ms": ms(percentile(gaps, 99)),
        "tpot_p50_ms": ms(percentile(per_token, 50)),
        "truncated_share": round(
            sum(r["finish"] == "length" for r in results) / len(results), 3
        ),
        "draft_tokens": int(drafted),
        "accepted_tokens": int(accepted),
        "acceptance_rate_pct": round(100 * accepted / drafted, 2) if drafted else None,
        "mean_acceptance_length": round(1 + accepted / drafts, 3) if drafts else None,
    }


def run_cell(url, model, prompts, *, thinking, sampling, concurrency, max_tokens=None):
    """Run one cell. Returns (row, request records)."""
    bodies = [
        {
            "model": model,
            "messages": [{"role": "user", "content": item["prompt"]}],
            "max_tokens": max_tokens or MAX_TOKENS[thinking],
            "seed": index,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": thinking},
            **SAMPLING[sampling],
        }
        for index, item in enumerate(prompts)
    ]
    before = read_spec_counters(url)
    results, wall = asyncio.run(_run_requests(url, bodies, concurrency))
    after = read_spec_counters(url)
    delta = {key: after[key] - before[key] for key in after}
    return summarize(results, wall, delta), results
