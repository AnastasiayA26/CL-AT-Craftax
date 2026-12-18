"""Replay a recorded policy with the pinned Craftax simulator."""
import sys
import gzip
import json
from pathlib import Path
from src.environment.game import BatchEnv

for key in sys.argv[1:] or ["20949"]:
    seed = 20949 if key in ("gptoss", "hnet") else int(key)
    folder, name = {
        "gptoss": ("dataset_gptoss","teacher-20949"),
        "hnet": ("compare_test_hnet_f_grid_pre","hnet-20949"),
        20449: ("dataset_gptoss","plant-20449"),
        20949: ("compare_test_hybrid_post","map"),
        20929: ("compare_test_hybrid_post","zombie-map"),
        30012: ("zero_shot","qwen-stone"),
        30029: ("zero_shot","qwen-iron"),
    }[int(key) if key.isdigit() else key]
    with gzip.open(f"artifacts/runs/{folder}/episodes/seed_{seed}.json.gz") as f:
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
        if name != "map":
            frames[-1]["mobs"] = [[x,y,m] for y,row in enumerate(obs["map"])
                                  for x,c in enumerate(row) for m in c["creatures"]]
    assert info["goal_success"] == run["goal_success"]
    assert info["stop_reason"] == run["stop_reason"]
    if key in ("gptoss", "hnet"):
        frames = frames[:6]
    if seed == 20449:
        frames = frames[27:38]
    Path(f"results/ppo/{name}.json").write_text(json.dumps(frames))
