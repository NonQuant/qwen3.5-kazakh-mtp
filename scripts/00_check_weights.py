#!/usr/bin/env python3
"""List the mtp.* tensors in Hugging Face checkpoints.

Each argument is a local checkpoint folder or a Hub repo id. Only file indexes
and safetensors headers are read, never the weights. Standard library only.
"""

import argparse
import json
import os
import struct
import sys
import urllib.error
import urllib.request
from pathlib import Path

HUB = "https://huggingface.co"
INDEX = "model.safetensors.index.json"
SINGLE = "model.safetensors"


def read_header(stream):
    """Return the tensor names from the start of a safetensors stream."""
    (size,) = struct.unpack("<Q", stream.read(8))
    header = json.loads(stream.read(size))
    return [name for name in header if name != "__metadata__"]


def local_tensor_names(folder):
    # Read the shard headers rather than the index, so a stale index cannot
    # hide or invent tensors.
    shards = sorted(folder.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"no .safetensors files in {folder}")
    names = []
    for shard in shards:
        with shard.open("rb") as stream:
            names += read_header(stream)
    return names


def open_url(url):
    request = urllib.request.Request(url)
    token = os.environ.get("HF_TOKEN")
    if token:
        # Not forwarded to the CDN the Hub redirects to.
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    return urllib.request.urlopen(request, timeout=60)


def hub_tensor_names(repo, revision):
    base = f"{HUB}/{repo}/resolve/{revision}"
    try:
        with open_url(f"{base}/{INDEX}") as response:
            return list(json.load(response)["weight_map"])
    except urllib.error.HTTPError as error:
        if error.code != 404:
            raise
    # Small checkpoints have one file and no index.
    with open_url(f"{base}/{SINGLE}") as response:
        return read_header(response)


def tensor_names(model, revision="main"):
    path = Path(model)
    if path.is_dir():
        return local_tensor_names(path)
    return hub_tensor_names(model, revision)


def mtp_names(names):
    return sorted(n for n in names if n.startswith("mtp.") or ".mtp." in n)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("models", nargs="+", help="local folder or Hub repo id")
    parser.add_argument("--revision", default="main", help="Hub revision")
    parser.add_argument("--list", action="store_true", help="print tensor names")
    args = parser.parse_args(argv)

    failed = False
    for model in args.models:
        try:
            names = tensor_names(model, args.revision)
        except (OSError, ValueError, KeyError, struct.error) as error:
            print(f"{model}: could not read ({error})", file=sys.stderr)
            failed = True
            continue
        found = mtp_names(names)
        print(f"{model}: {len(found)} mtp.* of {len(names)} tensors")
        if args.list:
            for name in found:
                print(f"  {name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
