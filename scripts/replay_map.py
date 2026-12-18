"""Replay a recorded policy with the pinned Craftax simulator."""
import gzip
import json
from pathlib import Path
from src.environment.game import BatchEnv

with gzip.open("artifacts/runs/compare_test_hybrid_post/episodes/seed_20949.json.gz") as f:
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
assert info["goal_success"]
Path("results/ppo/map.json").write_text(json.dumps(frames))
