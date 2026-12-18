"""Replay a recorded policy with the pinned Craftax simulator."""
import sys
import gzip
import json
from pathlib import Path
from src.environment.game import BatchEnv

seed = int(sys.argv[1]) if len(sys.argv)>1 else 20949
assert seed in (20949, 20929)
with gzip.open(f"artifacts/runs/compare_test_hybrid_post/episodes/seed_{seed}.json.gz") as f:
    run = json.load(f)
env = BatchEnv(1)
env.reset({0: run["seed"]}, {0: run["goal_id"]})
frames = []
for step in [None] + run["steps"]:
    if step:
        info = env.step([step["executed_action"]])[0]
        assert info["new_achievements"] == step["new_achievements"], (step["t"], info)
    obs = env.observation(0)
    frames.append(dict(position=env.state.player_position[0].tolist(),
                       tiles=[[c["block"] for c in row] for row in obs["map"]],
                       inventory=obs["inventory"], facing=obs["facing"]))
    if seed == 20929:
        frames[-1]["mobs"] = [[x,y,m] for y,row in enumerate(obs["map"])
                              for x,c in enumerate(row) for m in c["creatures"]]
assert info["goal_success"]
name = "zombie-map" if seed == 20929 else "map"
Path(f"results/ppo/{name}.json").write_text(json.dumps(frames))
