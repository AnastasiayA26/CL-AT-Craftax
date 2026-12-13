"""Compact state features for the PPO critic (asymmetric critic).

Built from the same decoded public observation the SLM input is rendered from, plus the episode step counter (the policy does
not see the step counter; the critic may, since it is only used to compute advantages). ~60 numbers: goal one-hot, time, HUD,
inventory, and for the blocks / creatures that matter for the five goals: visible count and distance to the nearest one.
"""
import numpy as np

from src.environment.prompts import GOAL_IDS

_BLOCKS = ["TREE", "STONE", "COAL", "IRON", "WATER", "CRAFTING_TABLE", "LAVA", "PATH", "DARKNESS"]
_MOBS = ["ZOMBIE", "SKELETON", "COW"]
_FACE = {"UP": (3, 5), "DOWN": (5, 5), "LEFT": (4, 4), "RIGHT": (4, 6)}
DIM = 5 + 2 + 6 + 7 + 2 * len(_BLOCKS) + 2 * len(_MOBS) + len(_BLOCKS) + 1


def critic_features(obs, goal_id, step, max_steps=300):
    inv, hud = obs["inventory"], obs["hud"]
    f = [float(goal_id == g) for g in GOAL_IDS]
    f += [step / max_steps, 1.0 - step / max_steps]
    f += [hud["health"] / 9, hud["food"] / 9, hud["drink"] / 9, hud["energy"] / 9, float(hud["light"]), float(hud["is_sleeping"])]
    f += [min(inv["wood"], 9) / 9, min(inv["stone"], 9) / 9, min(inv["coal"], 9) / 9, min(inv["iron"], 9) / 9,
          min(inv["sapling"], 9) / 9, inv["pickaxe"] / 4, inv["sword"] / 4]
    cnt = {b: 0 for b in _BLOCKS}
    near = {b: 15 for b in _BLOCKS}
    mcnt = {m: 0 for m in _MOBS}
    mnear = {m: 15 for m in _MOBS}
    for r, row in enumerate(obs["map"]):
        for c, cell in enumerate(row):
            d = abs(r - 4) + abs(c - 5)
            b = cell["block"] if cell["visible"] else "DARKNESS"
            if b in cnt and d:
                cnt[b] += 1
                near[b] = min(near[b], d)
            for m in cell["creatures"]:
                if m in mcnt:
                    mcnt[m] += 1
                    mnear[m] = min(mnear[m], d)
    for b in _BLOCKS:
        f += [min(cnt[b], 30) / 30, near[b] / 15]
    for m in _MOBS:
        f += [min(mcnt[m], 5) / 5, mnear[m] / 15]
    fr, fc = _FACE.get(obs["facing"], (4, 5))
    front = obs["map"][fr][fc]
    fb = front["block"] if front["visible"] else "DARKNESS"
    f += [float(fb == b) for b in _BLOCKS]
    f += [float(bool(front["creatures"]))]
    return np.asarray(f, dtype=np.float32)
