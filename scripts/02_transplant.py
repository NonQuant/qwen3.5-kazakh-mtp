#!/usr/bin/env python3
"""Copy mtp.* from Qwen3.5-4B into a copy of the Kazakh model.

The copy links to the Kazakh files, adds the head as one new shard and writes
a new index, so it takes almost no disk space.
"""

import argparse
import json
import sys
from pathlib import Path

INDEX = "model.safetensors.index.json"
SHARD = "mtp.safetensors"
# The head reuses the main model's embeddings and runs one decoder layer, so
# these have to agree for the copied weights to mean anything.
SAME = (
    "hidden_size", "intermediate_size", "num_attention_heads",
    "num_key_value_heads", "head_dim", "rms_norm_eps", "rope_parameters",
    "mtp_num_hidden_layers", "mtp_use_dedicated_embeddings",
    "tie_word_embeddings",
)


def snapshot(model):
    """Return the local folder of a checkpoint path or a cached Hub repo."""
    if Path(model).is_dir():
        return Path(model)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model, local_files_only=True))


def text_config(folder):
    config = json.loads((folder / "config.json").read_text())
    text = config.get("text_config", config)
    return {key: text.get(key) for key in SAME}


def read_index(folder):
    return json.loads((folder / INDEX).read_text())


def transplant(base, target, out):
    """Write `target` plus the mtp.* tensors of `base` into `out`."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    ours, theirs = text_config(target), text_config(base)
    different = [key for key in SAME if ours[key] != theirs[key]]
    if different:
        raise ValueError(f"configs differ in {different}")
    index = read_index(target)
    if any(name.startswith("mtp.") for name in index["weight_map"]):
        raise ValueError(f"{target} already has mtp.* tensors")
    head = {
        name: shard
        for name, shard in read_index(base)["weight_map"].items()
        if name.startswith("mtp.")
    }
    if not head:
        raise ValueError(f"{base} has no mtp.* tensors")

    tensors = {}
    for name, shard in head.items():
        with safe_open(base / shard, framework="pt") as stream:
            tensors[name] = stream.get_tensor(name)

    out.mkdir(parents=True)
    for path in target.iterdir():
        if path.name != INDEX:
            (out / path.name).symlink_to(path.resolve())
    save_file(tensors, out / SHARD, metadata={"format": "pt"})
    index["weight_map"].update(dict.fromkeys(tensors, SHARD))
    if "total_size" in index.get("metadata", {}):
        index["metadata"]["total_size"] += sum(
            t.numel() * t.element_size() for t in tensors.values()
        )
    (out / INDEX).write_text(json.dumps(index, indent=2))
    return sorted(tensors)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--target", default="issai/Qwen3.5-4B-Kazakh")
    parser.add_argument("--out", type=Path, default=Path("checkpoints/kazakh-transplant"))
    args = parser.parse_args(argv)
    names = transplant(snapshot(args.base), snapshot(args.target), args.out)
    print(f"{args.out}: added {len(names)} mtp.* tensors")


if __name__ == "__main__":
    sys.exit(main())
