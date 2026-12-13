"""Summarise the archived sampling experiments without exporting trajectories."""

import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "results/sampling/trials.csv"
GOALS = ("place_table", "make_wood_pickaxe", "collect_stone", "make_stone_pickaxe", "collect_iron")
FILTERS = {
    "all": "Все игры, базовая проверка ответа",
    "all_half": "То же на первых 400 картах",
    "succ": "Только выигранные игры",
    "clean": "Победы, без бесполезных действий, до 400 байт",
    "half": "Та же очистка на первых 400 картах",
    "wa3": "Та же очистка, вес действия ×3",
    "do": "Та же очистка, dropout 0,1",
    "all_nu": "Все игры, без бесполезных действий, до 400 байт",
    "all_nu35": "Случайные ходы из предыдущей выборки",
    "prog": "Та же очистка, в проигрышах только до последнего достижения",
    "all_s2": "Все игры, два этапа",
    "v2_s2": "Больше заданий на камень и железо, два этапа",
}
QWEN = (
    "gpt2",
    "gpt2_aug",
    "gpt2_v2",
    "gpt2_v2h",
    "gpt2_v3",
    "hnet_v2",
    "hnet_v2s2",
    "hybrid_v2",
    "hybrid_v2s2",
    "gpt2_rbfinal",
    "hnet_rbfinal",
    "hybrid_rbfinal",
    "gpt2_rmfinal",
    "hnet_rmfinal",
    "hybrid_rmfinal",
)


def names():
    for key in FILTERS:
        yield "varg_" + key
    for key in ("clean", "prog"):
        for temperature in ("0.0", "0.5"):
            yield f"varg_{key}_T{temperature}"
    for key in (
        "gpt2_f",
        "gpt2_f_s2",
        "hybrid_f_plain",
        "hybrid_f_grid",
        "hybrid_f_grid_pickaxe2",
        "hybrid_f_s2",
    ):
        yield "varf_" + key
    for key in (*QWEN, "hnet", "hybrid", "hnet_fix", "hybrid_fix", "hnet_grid", "hybrid_grid"):
        yield "eval_pre_" + key
        if key in QWEN:
            yield "heldout_pre_" + key
    for key in ("hnet", "hybrid"):
        yield "eval_pre2_" + key
        yield "heldout_pre2_" + key


def extract(root, name):
    folder = root / "runs" / name
    config = json.loads((folder / "config.json").read_text())
    checkpoint = Path(config["ckpt"]).parent.name

    def training(key):
        return json.loads((root / "ckpt" / key / "summary.json").read_text())

    summary = training(checkpoint)
    epochs = summary["epochs"]
    if summary.get("init"):
        epochs += training(Path(summary["init"]).parent.name)["epochs"]
    seen = set()
    wins, counts = Counter(), Counter()
    for path in (folder / "episodes").glob("seed_*.json.gz"):
        with gzip.open(path) as f:
            game = json.load(f)
        seed = int(game["seed"])
        assert seed not in seen and game["ckpt"] == config["ckpt"], (name, seed)
        seen.add(seed)
        counts[game["goal_id"]] += 1
        wins[game["goal_id"]] += int(game["goal_success"])
    keys = "30000-30029" if config["seeds"] == "zero_shot" else config["seeds"]
    first, last = map(int, keys.split("-"))
    assert seen == set(range(first, last + 1)), name
    assert counts == Counter({g: len(seen) // 5 for g in GOALS}), name
    return dict(
        run=name,
        checkpoint=checkpoint,
        dataset=Path(summary["data"]).name,
        train_rows=summary["n_train"],
        epochs=epochs,
        updates=summary["updates"],
        best_val_resp_ce=round(summary["best_val_resp_ce"], 6),
        maps=keys,
        temperature=config["temperature"],
        slots=config["slots"],
        wins=sum(wins.values()),
        games=len(seen),
        **{g: wins[g] for g in GOALS},
    )


def load_trials():
    with OUT.open() as f:
        rows = list(csv.DictReader(f))
    assert [row["run"] for row in rows] == list(names())
    return {row["run"]: row for row in rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Local archive with runs/ and ckpt/")
    args = parser.parse_args()
    trials = [extract(args.archive, name) for name in names()]
    with OUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=trials[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(trials)
    print(f"{len(trials)} evaluations exported to {OUT.name}")
