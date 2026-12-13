"""Reasoning-observation-action alignment of SLM test episodes (same automatic checks as the dataset audit,
src/teachers/quality.py::check_step), applied to every step of every evaluated episode.

The SLM evaluation stores responses and executed actions but not the full observation per step, so each episode
is replayed deterministically from its seed and executed actions; the replay is verified against the stored
per-step new achievements.

  python -m src.evaluation.alignment            # all runs/eval_pre_* and runs/eval_post_* -> runs/alignment.json
"""
import glob
import gzip
import json
import os
import sys

from src.environment.observations import BLOCK_NAMES
from src.environment.game import BatchEnv
from src.teachers.quality import check_step
from src.environment.prompts import parse_response

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "artifacts"))


def compact_obs(o):  # same as teacher.compact_obs (kept here to avoid importing vLLM)
    return {
        "blocks": [[BLOCK_NAMES.index(c["block"]) if c["visible"] else -1 for c in row] for row in o["map"]],
        "facing": o["facing"], "inventory": o["inventory"], "hud": o["hud"],
    }


def audit_dir(d, env):
    eps = [json.load(gzip.open(f, "rt")) for f in sorted(glob.glob(f"{d}/episodes/seed_*.json.gz"))]
    rows, mismatch = [], 0
    for e in eps:
        env.reset({0: e["seed"]}, {0: e["goal_id"]})
        for s in e["steps"]:
            obs = compact_obs(env.observation(0))
            p = parse_response(s["raw_response"])
            if p["valid"]:
                r = check_step({"observation": obs, "reasoning": p["reasoning"] or "", "parsed_action": p["action"]})
                rows.append({"seed": e["seed"], "t": s["t"], "action": p["action"], "reasoning": p["reasoning"], **r})
            info = env.step([s["executed_action"]])[0]
            if sorted(info["new_achievements"]) != sorted(s.get("new_achievements", [])):
                mismatch += 1
    chk = [r for r in rows if r["checks"]]
    n_steps = sum(len(e["steps"]) for e in eps)
    return {
        "episodes": len(eps), "steps": n_steps, "valid_steps": len(rows), "replay_mismatches": mismatch,
        "with_checkable_claims": len(chk),
        "grounded_rate_all": sum(r["grounded"] for r in rows) / max(1, len(rows)),
        "grounded_rate_checkable": sum(r["grounded"] for r in chk) / max(1, len(chk)),
        "explains_action_rate": sum(r["explained"] for r in rows) / max(1, len(rows)),
        "copies_fewshot_example": sum(r["copies_example"] for r in rows) / max(1, len(rows)),
        "error_examples": [r for r in rows if not r["grounded"] or not r["explained"]][:12],
    }


def main():
    out = {}
    path = os.path.join(ROOT, "runs/alignment.json")
    if os.path.exists(path):
        out = json.load(open(path))
    env = BatchEnv(1)
    dirs = sys.argv[1:] or sorted(glob.glob(os.path.join(ROOT, "runs/eval_pre_*")) + glob.glob(os.path.join(ROOT, "runs/eval_post_*")))
    for d in dirs:
        name = os.path.basename(d.rstrip("/"))
        if "partial" in name or len(glob.glob(f"{d}/episodes/*.gz")) < 30:
            continue
        out[name] = audit_dir(d, env)
        r = out[name]
        print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "error_examples"}, flush=True)
    json.dump(out, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
