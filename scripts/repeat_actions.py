"""Descriptive repetition screen on the same 30 maps. Requires archived episodes."""
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = [
    "zero_shot", "zero_shot_v2_qwen3_8b", "zero_shot_gptoss20b_low", "zero_shot_v2_gptoss20b_low",
    "eval_pre_gpt2_v2", "eval_post5_gpt2", "eval_pre_hnet_v2s2", "eval_post5_hnet",
    "eval_pre_hybrid_v2s2", "eval_post5_hybrid", "compare_test_gpt2_pre", "compare_test_gpt2_post",
    "compare_test_hybrid_pre", "compare_test_hybrid_post",
]


def longest(episode):
    last, length, best = None, 0, (0, "", 0)
    for i, step in enumerate(episode["steps"]):
        action = step["executed_action"]
        if not step["valid"] or action == "NOOP" or step["new_achievements"]:
            last, length = None, 0
            continue
        length = length + 1 if action == last else 1
        last = action
        best = max(best, (length, action, i + 2 - length))
    return best


if __name__ == "__main__":
    for run in RUNS:
        attempts = []
        for seed in range(30000, 30030):
            path = ROOT / "artifacts/runs" / run / "episodes" / f"seed_{seed}.json.gz"
            with gzip.open(path, "rt") as source:
                episode = json.load(source)
            assert episode["seed"] == seed
            attempts.append((*longest(episode), seed, episode["stop_reason"]))
        print(run, sum(s[0] >= 10 for s in attempts), max(attempts))
