"""Build train-only transition windows and repeat retained teacher steps within a fixed budget."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path


GOALS = {"collect_stone", "make_stone_pickaxe", "collect_iron"}


def build(train_path, episodes):
    digest = hashlib.sha256()
    steps = {}
    with train_path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            seed = row["seed"]
            if not 20000 <= seed < 20800:
                raise ValueError(f"Unexpected training seed {seed}")
            goal, retained = steps.setdefault(seed, (row["goal"], set()))
            if goal != row["goal"] or row["t"] in retained:
                raise ValueError(f"Inconsistent training row {seed}, {row['t']}")
            retained.add(row["t"])
    windows, counts = {}, Counter()
    for seed, (goal, retained) in sorted(steps.items()):
        if goal not in GOALS:
            continue
        with gzip.open(episodes / f"seed_{seed}.json.gz", "rt") as stream:
            episode = json.load(stream)
        if (episode["seed"], episode["goal_id"], episode["split"]) != (seed, goal, "train"):
            raise ValueError(f"Teacher metadata mismatch for {seed}")
        first = {}
        for step in episode["steps"]:
            for achievement in step["new_achievements"]:
                first.setdefault(achievement, step["t"])
        table, pick = first.get("PLACE_TABLE"), first.get("MAKE_WOOD_PICKAXE")
        if table is None or pick is None or table >= pick:
            continue
        count = sum(table < t <= pick for t in retained)
        if count:
            windows[seed] = [table, pick]
            counts[goal] += count
    if set(counts) != GOALS:
        raise ValueError("Missing training examples for a target goal")
    return dict(train_sha256=digest.hexdigest(), windows=windows, counts=dict(counts),
                target_rows=sum(counts.values()), train_rows=sum(len(s) for _, s in steps.values()))


class TransitionSampler:
    def __init__(self, rows, manifest):
        windows = {int(s): pair for s, pair in manifest["windows"].items()}
        self.target, self.other = [], []
        for index, row in enumerate(rows):
            window = windows.get(row["seed"])
            selected = window and row["goal"] in GOALS and window[0] < row["t"] <= window[1]
            (self.target if selected else self.other).append(index)
        if len(self.target) != manifest["target_rows"] or len(rows) != manifest["train_rows"]:
            raise ValueError("Manifest and training rows disagree")

    def epoch_indices(self, batch_size, rng):
        size = len(self.target) + len(self.other)
        usable = size // batch_size * batch_size
        other_count = usable - 2 * len(self.target)
        if not 0 <= other_count <= len(self.other):
            raise ValueError("Cannot double the target steps within the original update budget")
        return self.target * 2 + rng.sample(self.other, other_count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("episodes", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = build(args.train, args.episodes)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=1) + "\n")
    tmp.replace(args.output)
    print({k: v for k, v in result.items() if k != "windows"}, flush=True)
