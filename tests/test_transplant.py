import importlib.util
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "02_transplant.py"
spec = importlib.util.spec_from_file_location("transplant", SCRIPT)
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def checkpoint(folder, tensors, hidden_size=4):
    folder.mkdir()
    safetensors_torch.save_file(tensors, folder / "model.safetensors")
    index = {"weight_map": dict.fromkeys(tensors, "model.safetensors")}
    (folder / script.INDEX).write_text(json.dumps(index))
    config = {"text_config": {"hidden_size": hidden_size}}
    (folder / "config.json").write_text(json.dumps(config))
    return folder


def test_adds_only_the_head(tmp_path):
    base = checkpoint(tmp_path / "base", {"w": torch.zeros(2), "mtp.fc.weight": torch.ones(2)})
    target = checkpoint(tmp_path / "target", {"w": torch.full((2,), 7.0)})
    out = tmp_path / "out"

    assert script.transplant(base, target, out) == ["mtp.fc.weight"]

    weight_map = script.read_index(out)["weight_map"]
    assert weight_map == {"w": "model.safetensors", "mtp.fc.weight": "mtp.safetensors"}
    head = safetensors_torch.load_file(out / "mtp.safetensors")
    assert torch.equal(head["mtp.fc.weight"], torch.ones(2))
    main = safetensors_torch.load_file(out / "model.safetensors")
    assert torch.equal(main["w"], torch.full((2,), 7.0))


def test_refuses_a_different_shape(tmp_path):
    base = checkpoint(tmp_path / "base", {"mtp.fc.weight": torch.ones(2)})
    target = checkpoint(tmp_path / "target", {"w": torch.ones(2)}, hidden_size=8)

    with pytest.raises(ValueError, match="hidden_size"):
        script.transplant(base, target, tmp_path / "out")
