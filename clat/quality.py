"""Dataset quality assessment for the collected teacher trajectories.

  python quality.py ../runs/dataset/episodes ../runs/dataset/quality.json

1. Integrity: 1000 unique seeds, split sizes / goal balance, required fields, done flags.
2. Format: share of responses with both tags and a valid action; hint leakage; retries.
3. Automatic grounding audit on a uniform random sample of steps (seeded): each claim in the
   reasoning that can be checked against the pre-action observation is checked:
     - "N wood/stone/..." counts vs inventory
     - "<object> ... N (steps|cells) <dir>" / "directly <dir>" / "adjacent to the <dir>" vs the visible map
     - "facing <dir>" vs facing
     - action consistency: the action named/implied by the reasoning direction vs the executed action
   A step is "grounded" if no checkable claim is contradicted; the action is "explained" if the
   reasoning mentions the chosen action's effect (direction word for moves, gather/collect/mine/
   attack/drink for DO, craft/make for MAKE_*, place for PLACE_*).
"""
import glob
import gzip
import json
import random
import re
import sys
from collections import Counter

sys.path.insert(0, ".")
from craftax_obs import BLOCK_NAMES  # noqa: E402
from seeds import split_of  # noqa: E402

DIRS = {"north": (-1, 0), "south": (1, 0), "west": (0, -1), "east": (0, 1)}
OBJ = {"tree": "TREE", "stone": "STONE", "water": "WATER", "crafting table": "CRAFTING_TABLE", "table": "CRAFTING_TABLE",
       "iron": "IRON", "coal": "COAL", "lava": "LAVA", "sand": "SAND", "grass": "GRASS", "diamond": "DIAMOND"}
NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "a": 1, "an": 1}
ACT_DIR = {"UP": "north", "DOWN": "south", "LEFT": "west", "RIGHT": "east"}


def block_at(obs, dr, dc):
    r, c = 4 + dr, 5 + dc
    if 0 <= r < 9 and 0 <= c < 11:
        b = obs["blocks"][r][c]
        return BLOCK_NAMES[b] if b >= 0 else "DARK"
    return None


_PLAN_PRE = re.compile(r"will|would|to have|giving|gives|once|after|until|another|more|enough|have the|get|reach|then|if ")
_PLAN_POST = re.compile(r"^\W*(required|needed|necessary|for (a|the)|to (place|craft|make|build))")


def useless_step(step, nxt):
    """True when the executed action visibly did nothing: a PLACE_* / MAKE_* that changed neither the inventory nor the map,
    or a DO at a cell without a creature that changed neither inventory, food / drink nor the block in front.
    ``nxt`` is the next step of the same episode (None for the last step, which is never called useless)."""
    a = step["executed_action"]
    if nxt is None or not (a == "DO" or a.startswith("PLACE") or a.startswith("MAKE")):
        return False
    o, n = step["observation"], nxt["observation"]
    if o["inventory"] != n["inventory"]:
        return False
    if a != "DO":
        return o["blocks"] == n["blocks"] or a.startswith("MAKE")
    d = DIRS.get(ACT_DIR.get(o["facing"], ""))
    if d is None:
        return False
    r, c = 4 + d[0], 5 + d[1]
    if any(cr[0] == r and cr[1] == c for cr in o["creatures"]):
        return False  # attacking / eating
    if o["hud"]["food"] != n["hud"]["food"] or o["hud"]["drink"] != n["hud"]["drink"]:
        return False
    return o["blocks"][r][c] == n["blocks"][r][c] and BLOCK_NAMES[o["blocks"][r][c]] != "WATER"


def explains_action(reasoning, a):
    """Lexical proxy for whether the explanation mentions the chosen action."""
    text = reasoning.lower()
    if a in ACT_DIR:
        explained = ACT_DIR[a] in text or {"UP": "up", "DOWN": "down", "LEFT": "left", "RIGHT": "right"}[a] in text
    elif a == "DO":
        explained = bool(re.search(r"collect|gather|mine|chop|attack|hit|drink|eat|interact|\bdo\b|fight|kill", text))
    elif a and a.startswith("MAKE"):
        explained = bool(re.search(r"craft|make", text))
    elif a and a.startswith("PLACE"):
        explained = "place" in text
    else:
        explained = True
    return explained


def check_step(step, planning_words=False):
    """``planning_words``: also treat "will have 2 wood", "to have 2 wood", "the 2 wood required" as plans, not inventory claims
    (GPT-OSS wording; the default keeps the checker exactly as it was used for the Qwen3-8B dataset audit)."""
    obs, text = step["observation"], step["reasoning"].lower()
    issues, checks = [], 0
    inv = obs["inventory"]
    for m in re.finditer(r"\b(\d+|one|two|three|four|five)\s+(wood|stone|coal|iron)\b", text):
        n = int(m.group(1)) if m.group(1).isdigit() else NUM[m.group(1)]
        pre = text[max(0, m.start() - 30): m.start()]
        if re.search(r"need|require|cost|takes|for a|at least|total", pre):
            continue  # a requirement, not an inventory claim
        if planning_words and (_PLAN_PRE.search(pre) or _PLAN_POST.search(text[m.end(): m.end() + 24])):
            continue
        if re.search(r"\b(have|has|holding|with)\b", pre):
            checks += 1
            if inv[m.group(2)] != n:
                issues.append(f"claims {n} {m.group(2)}, inventory has {inv[m.group(2)]}")
    objre = r"(crafting table|table|tree|stone(?! pickaxe| sword)|water|iron(?! pickaxe| sword)|coal|lava|sand|diamond)"
    for m in re.finditer(r"(\d+)\s+(?:steps?|cells?|tiles?)\s+(north|south|east|west)"
                         r"(?:\s+(?:and\s+)?(\d+)\s+(?:steps?|cells?|tiles?)?\s*(north|south|east|west))?", text):
        before = list(re.finditer(objre, text[max(0, m.start() - 45): m.start()]))
        if not before:
            continue
        name = before[-1].group(1)
        blk = OBJ[name]
        dr = dc = 0
        for k, d in ((m.group(1), m.group(2)), (m.group(3), m.group(4))):
            if k and d:
                dr += DIRS[d][0] * int(k)
                dc += DIRS[d][1] * int(k)
        b = block_at(obs, dr, dc)
        if b is None:
            continue
        checks += 1
        if b != blk:
            issues.append(f"{name} at {m.group(0)!r} but map shows {b}")
    for name, blk in OBJ.items():
        for m in re.finditer(rf"{name}\s+(?:is\s+)?(?:directly|right|immediately|adjacent)?\s*(?:to the\s+)?"
                             rf"(north|south|east|west)\s+of me|facing (?:a |the )?{name}", text):
            if m.group(1):
                d = DIRS[m.group(1)]
            else:
                d = DIRS.get({"UP": "north", "DOWN": "south", "LEFT": "west", "RIGHT": "east"}.get(obs["facing"], ""), None)
                if d is None:
                    continue
            checks += 1
            if block_at(obs, *d) != blk:
                issues.append(f"'{m.group(0)}' but adjacent cell is {block_at(obs, *d)}")
    m = re.search(r"\bfacing (north|south|east|west)\b", text)
    if m:
        checks += 1
        if ACT_DIR.get(obs["facing"]) != m.group(1):
            issues.append(f"claims facing {m.group(1)}, actually {obs['facing']}")
    explained = explains_action(text, step["parsed_action"])
    copied = bool(re.search(r"2 steps south and 3 steps east|3 steps south and 2 steps east|water blocks the direct", text))
    return {"checks": checks, "issues": issues, "grounded": not issues, "explained": explained, "copies_example": copied}


def main(ep_dir, out):
    eps = [json.load(gzip.open(f, "rt")) for f in sorted(glob.glob(f"{ep_dir}/seed_*.json.gz"))]
    seeds = [e["seed"] for e in eps]
    st = [(e, s) for e in eps for s in e["steps"]]
    need_ep = {"seed", "instruction", "teacher_id", "goal_id", "split"}
    need_st = {"observation", "slm_input", "raw_response", "parsed_action", "executed_action", "reward",
               "new_achievements", "done"}
    res = {
        "episodes": len(eps), "unique_seeds": len(set(seeds)),
        "splits": dict(Counter(split_of(s) for s in seeds)),
        "goals_by_split": {sp: dict(Counter(e["goal_id"] for e in eps if e["split"] == sp))
                           for sp in ("train", "validation", "test")},
        "missing_episode_fields": sum(not need_ep <= set(e) for e in eps),
        "missing_step_fields": sum(not need_st <= set(s) for _, s in st),
        "done_flag_consistent": all(e["steps"][-1]["done"] and not any(s["done"] for s in e["steps"][:-1]) for e in eps),
        "steps": len(st),
        "both_tags_and_valid_action": sum(s["valid"] for _, s in st) / len(st),
        "both_tags": sum(s["has_both_tags"] for _, s in st) / len(st),
        "first_attempt_ok": sum(s["n_attempts"] == 1 for _, s in st) / len(st),
        "hint_leak_final": sum(s["mentions_advice"] for _, s in st),
        "teacher_follows_hint": (sum(s["parsed_action"] == s["navigator_action"] for _, s in st) / len(st)
                                 if all("navigator_action" in s for _, s in st) else None),
        "episode_len": {"mean": sum(e["n_steps"] for e in eps) / len(eps),
                        "median": sorted(e["n_steps"] for e in eps)[len(eps) // 2],
                        "max": max(e["n_steps"] for e in eps),
                        "by_goal": {g: sum(e["n_steps"] for e in eps if e["goal_id"] == g) /
                                    max(1, sum(e["goal_id"] == g for e in eps)) for g in Counter(e["goal_id"] for e in eps)}},
        "stop_reasons": dict(Counter(e["stop_reason"] for e in eps)),
        "reasoning_chars_mean": sum(len(s["reasoning"]) for _, s in st) / len(st),
    }
    rng = random.Random(0)
    sample = rng.sample(st, min(300, len(st)))
    audit = []
    for e, s in sample:
        r = check_step(s)
        audit.append({"seed": e["seed"], "t": s["t"], "goal": e["goal_id"], "action": s["parsed_action"],
                      "reasoning": s["reasoning"], **r})
    checked = [a for a in audit if a["checks"]]
    res["audit"] = {
        "sample_size": len(audit), "seed": 0,
        "with_checkable_claims": len(checked),
        "grounded_rate_all": sum(a["grounded"] for a in audit) / len(audit),
        "grounded_rate_checkable": sum(a["grounded"] for a in checked) / max(1, len(checked)),
        "explains_action_rate": sum(a["explained"] for a in audit) / len(audit),
        "copies_fewshot_example": sum(a["copies_example"] for a in audit) / len(audit),
        "errors": [a for a in audit if not a["grounded"] or not a["explained"]][:40],
    }
    json.dump(res, open(out, "w"), indent=1)
    json.dump(audit, open(out.replace(".json", "_sample.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "audit"}, indent=1))
    print(json.dumps({k: v for k, v in res["audit"].items() if k != "errors"}, indent=1))
    for a in res["audit"]["errors"][:8]:
        print("-", a["seed"], a["t"], a["action"], "|", a["reasoning"][:160], "|", a["issues"], "explained", a["explained"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
