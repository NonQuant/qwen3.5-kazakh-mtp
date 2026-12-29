"""Self-distillation data: token ids of prompts and the model's own answers.

One JSON line per sequence: {"id", "language", "thinking", "prompt_ids",
"output_ids"}. 03_gen_data.py writes them, 04_train_mtp.py reads them.
"""

import hashlib
import json
import random
from pathlib import Path

MAX_LENGTH = 2048


def is_held_out(key, share=0.01):
    """A fixed choice per id, so a resumed run keeps the same split."""
    digest = hashlib.sha256(key.encode()).digest()
    return int.from_bytes(digest[:8], "big") < share * 2**64


def read_records(folder):
    for path in sorted(Path(folder).glob("*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                # A killed generator can leave half a line at the end.
                if line.endswith("\n"):
                    yield json.loads(line)


def sequence(record, max_length=MAX_LENGTH):
    """(token ids, index of the first head position to train on).

    Head position i reads tokens up to i+1 and predicts token i+2, so the first
    position that predicts a generated token is len(prompt) - 2.
    """
    ids = (record["prompt_ids"] + record["output_ids"])[:max_length]
    return ids, max(len(record["prompt_ids"]) - 2, 0)


def batches(sequences, tokens_per_batch, seed=0):
    """Group sequences of similar length, at most `tokens_per_batch` padded."""
    order = sorted(range(len(sequences)), key=lambda i: len(sequences[i][0]))
    groups, group = [], []
    for index in order:
        if group and (len(group) + 1) * len(sequences[index][0]) > tokens_per_batch:
            groups.append(group)
            group = []
        group.append(index)
    if group:
        groups.append(group)
    random.Random(seed).shuffle(groups)
    return [[sequences[i] for i in group] for group in groups]
