#!/usr/bin/env python3
"""Put the trained head into a servable copy of the Kazakh checkpoint.

The copy links to the files of the transplanted checkpoint and replaces only
its mtp.* shard. It refuses a head whose training did not reach its last step.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHARD = "mtp.safetensors"


def finished(log):
    """Whether the last row of the training log is the final evaluation."""
    rows = [json.loads(line) for line in Path(log).read_text().splitlines()]
    totals = [row["of"] for row in rows if "of" in row]
    return bool(totals) and "agreement" in rows[-1] and rows[-1]["step"] == totals[-1]


def shapes(path):
    from safetensors import safe_open

    with safe_open(path, framework="pt") as stream:
        return {
            name: (stream.get_slice(name).get_shape(), stream.get_slice(name).get_dtype())
            for name in stream.keys()
        }


def export(template, head, out):
    """Write `template` with its mtp shard replaced by `head` into `out`."""
    if shapes(head) != shapes(template / SHARD):
        raise ValueError(f"{head} does not have the tensors of {template / SHARD}")
    out.mkdir(parents=True)
    for path in template.iterdir():
        if path.name != SHARD:
            (out / path.name).symlink_to(path.resolve())
    shutil.copyfile(head, out / SHARD)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    checkpoints = ROOT / "checkpoints"
    parser.add_argument("--template", type=Path, default=checkpoints / "kazakh-transplant")
    parser.add_argument("--head", type=Path, default=checkpoints / "head")
    parser.add_argument("--out", type=Path, default=checkpoints / "kazakh-mtp")
    args = parser.parse_args(argv)
    if not finished(args.head / "train_log.jsonl"):
        sys.exit("training did not finish, nothing exported")
    export(args.template, args.head / SHARD, args.out)
    print(f"{args.out}: trained head written")


if __name__ == "__main__":
    main()
