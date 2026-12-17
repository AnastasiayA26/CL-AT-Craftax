"""Recount assigned-goal success from the 100 held-out episodes per policy."""
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GOALS = ("place_table", "make_wood_pickaxe", "collect_stone", "make_stone_pickaxe", "collect_iron")
RUNS = {
    "students": ("compare_test_gpt2_pre", "compare_test_gpt2_post", "compare_test_hybrid_pre",
                 "compare_test_hybrid_post", "compare_test_hybrid_ratio_post"),
    "qwen": ("heldout_pre_gpt2_v2", "heldout_post5_gpt2", "heldout_pre_hnet_v2s2",
             "heldout_post5_hnet", "heldout_pre_hybrid_v2s2", "heldout_post5_hybrid",
             "heldout_post5_hybrid_ratio"),
}


def recount(run):
    """Count wins for each assigned goal, excluding incidental achievements."""
    folder = ROOT / "artifacts/runs" / run / "episodes"
    wins = [0] * len(GOALS)
    for seed in range(20900, 21000):
        with gzip.open(folder / f"seed_{seed}.json.gz", "rt") as source:
            episode = json.load(source)
        i = seed % len(GOALS)
        assert episode["seed"] == seed and episode["goal_id"] == GOALS[i]
        assert episode["goal_success"] == (episode["stop_reason"] == "goal_success")
        wins[i] += int(episode["goal_success"])
    return wins


def goal_tables(data, goals, table, verify=False):
    fields = {}
    for key, runs in RUNS.items():
        labels = ["GPT-2", "GPT-2 + PPO"]
        if key == "qwen":
            labels.extend(["H-Net", "H-Net + PPO"])
        labels.extend(["Hybrid", "Hybrid + PPO", "Hybrid + PPO + ratio"])
        rates = {}
        for label, run in zip(labels, runs, strict=True):
            counts = data[key][label][-1]["goals"]
            assert len(counts) == 5 and all(g[1] == 20 for g in counts)
            wins = [g[0] for g in counts]
            if verify:
                assert recount(run) == wins, run
            rates[label] = [w * 5 for w in wins]
        rows = []
        for i, goal in enumerate(goals):
            row = [goal]
            for label in labels:
                if " + " not in label:
                    continue
                pre = rates[label.split(" + ")[0]][i]
                post = rates[label][i]
                delta = f"{post - pre:+d}" if post != pre else "0"
                row.append(f"{pre}% → {post}% ({delta})")
            rows.append(row)
        fields[key + "_sr"] = table(["Цель", *[n for n in labels if " + " in n]], rows)
    return fields

if __name__ == "__main__":
    metrics = json.loads((ROOT / "results/metrics.json").read_text())
    goal_tables(metrics, GOALS, lambda columns, rows: rows, verify=True)
    print("Verified 12 runs × 100 episodes against results/metrics.json")
