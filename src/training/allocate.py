"""Re-allocate the 1,000-trajectory dataset across goals from the student's failures on the TRAINING maps.

  python -m src.training.allocate --student-run reproduction/runs/student_s2_train --out reproduction/runs/dataset_gptoss_v2/allocation.json

Rule (fixed before looking at any new data):
  share of goal g  =  student failure rate on the training maps of goal g / sum over goals,
  with a floor of --floor episodes per goal (the remainder is shared out in the same proportion), rounded to
  multiples of 10 so that every goal splits 80 / 10 / 10 into train / validation / test. The total stays --total.

Episodes are taken from the existing collection first (runs/dataset_gptoss: 200 per goal, seeds 20000-20999, the lowest
seeds of each split are kept, whatever their outcome). Goals that need more get NEW seeds from --new-from upwards
(goal of a seed = seed % 5 as everywhere), assigned to train, then validation, then test. Nothing is collected here:
the output lists the seeds to keep, the seeds to drop and the new seeds to collect.
"""
import argparse
import glob
import gzip
import json
from collections import Counter, defaultdict

from src.environment.seeds import goal_of, split_of
from src.environment.prompts import GOAL_IDS

ap = argparse.ArgumentParser()
ap.add_argument("--student-run", required=True, help="src/evaluation/play.py output on the training maps 20000-20799")
ap.add_argument("--existing", default="artifacts/runs/dataset_gptoss/episodes")
ap.add_argument("--out", required=True)
ap.add_argument("--total", type=int, default=1000)
ap.add_argument("--floor", type=int, default=40)
ap.add_argument("--new-from", type=int, default=23000)  # 21000-22399 were used by the old Qwen re-balancing runs
args = ap.parse_args()

eps = [json.load(gzip.open(f, "rt")) for f in sorted(glob.glob(f"{args.student_run}/episodes/seed_*.json.gz"))]
n_ep, n_fail = Counter(), Counter()
for e in eps:
    assert split_of(e["seed"]) == "train", f"seed {e['seed']} is not a training map"
    n_ep[e["goal_id"]] += 1
    n_fail[e["goal_id"]] += not e["goal_success"]
assert set(n_ep) == set(GOAL_IDS), f"student run must cover all goals, has {dict(n_ep)}"
fail = {g: n_fail[g] / n_ep[g] for g in GOAL_IDS}

# proportional shares with a floor
alloc, free = {}, set(GOAL_IDS)
while True:
    rest = args.total - sum(alloc.values())
    tot = sum(fail[g] for g in free) or 1.0
    low = [g for g in free if rest * fail[g] / tot < args.floor]
    if not low:
        break
    for g in low:
        alloc[g] = args.floor
        free.discard(g)
rest = args.total - sum(alloc.values())
tot = sum(fail[g] for g in free) or 1.0
for g in free:
    alloc[g] = int(round(rest * fail[g] / tot / 10.0)) * 10
top = max(free or GOAL_IDS, key=lambda g: alloc[g])
alloc[top] += args.total - sum(alloc.values())  # rounding remainder goes to the largest goal
assert sum(alloc.values()) == args.total and all(v % 10 == 0 and v > 0 for v in alloc.values()), alloc

have = defaultdict(list)  # (goal, split) -> existing seeds
for f in sorted(glob.glob(f"{args.existing}/seed_*.json.gz")):
    seed = int(f.split("seed_")[1].split(".")[0])
    have[(goal_of(seed), split_of(seed))].append(seed)

plan, new_seeds, dropped = {}, [], []
nxt = {g: next(s for s in range(args.new_from, args.new_from + 5) if goal_of(s) == g) for g in GOAL_IDS}
table = []
for g in GOAL_IDS:
    need = {"train": alloc[g] * 8 // 10, "validation": alloc[g] // 10, "test": alloc[g] // 10}
    row = {"goal": g, "student_fail_rate": round(fail[g], 3), "episodes": alloc[g]}
    for sp in ("train", "validation", "test"):
        old = sorted(have[(g, sp)])
        for s in old[: need[sp]]:
            plan[s] = sp
        dropped += old[need[sp]:]
        for _ in range(max(0, need[sp] - len(old))):
            plan[nxt[g]] = sp
            new_seeds.append(nxt[g])
            nxt[g] += 5
        row[sp] = need[sp]
        row["new_" + sp] = max(0, need[sp] - len(old))
    table.append(row)
assert len(plan) == args.total

json.dump({"rule": "episodes per goal proportional to the student's failure rate on the training maps, floor %d, total %d"
                   % (args.floor, args.total),
           "student_run": args.student_run, "student_episodes": dict(n_ep), "table": table,
           "seeds": {str(s): sp for s, sp in sorted(plan.items())}, "new_seeds": sorted(new_seeds),
           "dropped_existing_seeds": sorted(dropped)}, open(args.out, "w"), indent=1)
open(args.out.replace(".json", "_new_seeds.txt"), "w").write(",".join(str(s) for s in sorted(new_seeds)))
for r in table:
    print(r)
print("total", sum(r["episodes"] for r in table), "| new episodes to collect", len(new_seeds), "| existing episodes left out", len(dropped))
