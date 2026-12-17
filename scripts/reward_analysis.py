"""Reconcile per-step rewards with episode completions in each PPO buffer."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def reward_rows(run, selected):
    folder = ROOT / "logs/ppo" / run
    episodes = json.loads((folder / "episodes.json").read_text())
    previous = steps = 0
    rows = []
    for r in map(json.loads, (folder / "updates.jsonl").read_text().splitlines()):
        finished = episodes[previous:r["episodes"]]
        n = r["env_steps"] - steps
        previous, steps = r["episodes"], r["env_steps"]
        wins = sum(e["success"] for e in finished)
        easy = sum(e["goal"] in ("place_table", "make_wood_pickaxe") for e in finished)
        errors = round(n * r["invalid_frac"])
        total = n * r["mean_reward"]
        # In these runs only first prerequisites, success and invalid actions pay.
        intermediate = round((total - wins + 0.1 * errors) / 0.2)
        assert intermediate >= 0 and abs(wins + 0.2 * intermediate - 0.1 * errors - total) < 1e-5
        if r["update"] in selected:
            rows.append([r["update"], len(finished), easy, wins, intermediate, errors,
                         f"{total:.1f}".replace(".", ","), f"{total / n:.5f}".replace(".", ",")])
    assert previous == len(episodes)
    return rows
