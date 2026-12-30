import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

plots = importlib.import_module("06_plots")


def test_speedup_is_the_throughput_ratio_of_the_same_cell():
    rows = {
        ("speed", "fast", "kk", "off", 1): {"throughput_tok_s": "200"},
        ("speed", "plain", "kk", "off", 1): {"throughput_tok_s": "160"},
    }
    assert plots.speedup(rows, "fast", "plain", "kk", "off") == 1.25
    assert plots.speedup(rows, "fast", "plain", "kk", "on") is None
    assert plots.pair(lambda t: plots.speedup(rows, "fast", "plain", "kk", t), "x") == "1.25x / -"
