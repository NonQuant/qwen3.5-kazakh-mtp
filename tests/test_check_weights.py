import importlib.util
import json
import struct
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "00_check_weights.py"
spec = importlib.util.spec_from_file_location("check_weights", SCRIPT)
check_weights = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_weights)


def write_shard(path, names):
    header = {n: {"dtype": "F32", "shape": [0], "data_offsets": [0, 0]} for n in names}
    header["__metadata__"] = {"format": "pt"}
    blob = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(blob)) + blob)


def test_counts_mtp_tensors_across_shards(tmp_path):
    write_shard(tmp_path / "a.safetensors", ["lm_head.weight", "mtp.fc.weight"])
    write_shard(tmp_path / "b.safetensors", ["mtp.norm.weight"])

    names = check_weights.tensor_names(str(tmp_path))

    assert len(names) == 3
    assert check_weights.mtp_names(names) == ["mtp.fc.weight", "mtp.norm.weight"]


def test_unreadable_folder_fails(tmp_path, capsys):
    assert check_weights.main([str(tmp_path)]) == 1
    assert "could not read" in capsys.readouterr().err
