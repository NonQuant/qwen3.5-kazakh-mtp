from kazakh_mtp import bench


def test_parse_spec_counters_sums_label_sets():
    text = """# HELP vllm:spec_decode_num_drafts_total Number of spec decoding drafts.
vllm:spec_decode_num_drafts_total{engine="0"} 4.0
vllm:spec_decode_num_drafts_total{engine="1"} 6.0
vllm:spec_decode_num_drafts_created{engine="0"} 1.7e+09
vllm:spec_decode_num_draft_tokens_total{engine="0"} 20.0
vllm:spec_decode_num_accepted_tokens_total{engine="0"} 15.0
"""
    assert bench.parse_spec_counters(text) == {
        "drafts": 10.0, "draft_tokens": 20.0, "accepted_tokens": 15.0,
    }


def test_percentile_interpolates():
    assert bench.percentile([1, 2, 3, 4], 50) == 2.5
    assert bench.percentile([], 50) is None


def test_summarize_acceptance():
    results = [{"start": 0.0, "stamps": [0.5, 1.0, 1.5], "tokens": 5, "finish": "stop"}]
    counters = {"drafts": 2.0, "draft_tokens": 4.0, "accepted_tokens": 3.0}
    row = bench.summarize(results, 2.0, counters)
    assert row["mean_acceptance_length"] == 2.5
    assert row["acceptance_rate_pct"] == 75.0
    assert row["throughput_tok_s"] == 2.5
    assert row["itl_p50_ms"] == 500.0
