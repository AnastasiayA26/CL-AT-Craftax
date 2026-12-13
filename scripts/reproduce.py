"""Portable entry points for the recorded runs. New results stay under reproduction/."""

import argparse
import ast
import json
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reproduction"
CODE = ROOT / "clat"
TEACHERS = [
    "zero_shot",
    "zero_shot_v2_qwen3_8b",
    "zero_shot_gptoss20b_low",
    "zero_shot_v2_gptoss20b_low",
    "dataset",
    "dataset_gptoss",
    "dataset_gptoss_extra",
]
TRAIN = ["gpt2_f", "hybrid_f_grid", "hybrid_f_plain", "hnet_f_grid", "gpt2_f_s2", "hybrid_f_s2"]
PPO = ["compare_ppo_hybrid", "compare_ppo_gpt2", "compare_ppo_hybrid_ratio"]
EVAL = ["varf_" + n for n in TRAIN] + [
    "compare_val_" + n + "_post" for n in ("gpt2", "hybrid", "hybrid_ratio")
]
EVAL += [
    "compare_test_" + n
    for n in (
        "gpt2_pre",
        "gpt2_post",
        "hybrid_pre",
        "hybrid_post",
        "hybrid_ratio_post",
        "hnet_f_grid_pre",
        "stage1_gpt2_f",
        "stage1_hybrid_f_grid",
    )
]


RELEASED = {
    row["path"] for row in json.loads((ROOT / "results/release.json").read_text())["weights"].values()
}


def read(path):
    return (ROOT / path).read_text()


def launch(program, *options):
    command = [sys.executable, str(CODE / program), *map(str, options)]
    print(shlex.join(command), flush=True)
    if not args.dry_run:
        subprocess.run(command, cwd=OUT, check=True)


def recorded(name, program):
    """Pass only original argparse switches. Derived metadata stays in the archive."""
    filename = {"train_slm.py": "ckpt/{}/summary.json", "ppo.py": "ckpt/{}/config.json"}.get(
        program, "runs/{}/config.json"
    )
    config = json.loads(read(filename.format(name)))
    options = []
    flags = [
        node.args[0].value
        for node in ast.walk(ast.parse(read("clat/" + program)))
        if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "add_argument"
    ]
    for flag in flags:
        key = flag[2:].replace("-", "_")
        value = config.get(key)
        if key == "model_path":
            if not args.model_dir and not args.dry_run:
                raise SystemExit("Pass --model-dir pointing to the pinned teacher snapshot.")
            value = args.model_dir.resolve() if args.model_dir else config["model_path"]
        elif key == "out":
            parent = "ckpt" if program in ("ppo.py", "train_slm.py") else "runs"
            value = OUT / parent / name
            if value.exists() and not args.dry_run:
                raise SystemExit(f"Output already exists: {value}. Choose an empty --output directory.")
        elif isinstance(value, str) and value.startswith("../"):
            path = Path(value[3:])
            if key == "ckpt" and args.saved:
                if path.as_posix() not in RELEASED:
                    raise SystemExit(
                        f"{path} is an exploratory checkpoint. Train it locally and omit --saved."
                    )
                value = ROOT / path
                if not args.dry_run and not value.is_file():
                    raise SystemExit("Run python3 scripts/artifacts.py weights first.")
            elif key in ("pickaxe_windows", "bpe"):
                value = ROOT / path
            else:
                value = OUT / path
        if value is True:
            options.append(flag)
        elif value is not None and value is not False:
            options.extend([flag, value])
    launch(program, *options)


def prepare(name, *extra):
    raw = OUT if args.fresh_data else ROOT
    source = "dataset" if name == "data_v2" else "dataset_gptoss"
    episodes = str(raw / "runs" / source / "episodes")
    if name == "data_g_v2":
        extra_dir = OUT / "runs/dataset_gptoss_extra/episodes"
        if not args.dry_run and len(list(extra_dir.glob("seed_*.json.gz"))) != 360:
            raise SystemExit("Collect the optional dataset_gptoss_extra run before building data_g_v2.")
        episodes += "," + str(extra_dir)
    if not args.dry_run and len(list(Path(episodes.split(",")[0]).glob("seed_*.json.gz"))) != 1000:
        raise SystemExit("Expected 1,000 teacher episodes. Extract the private dataset first.")
    flags = ["--bpe-from", ROOT / ("data" if name == "data_v2" else "data_g_all") / "bpe2048.json"]
    if name != "data_v2":
        flags.append("--planning-words")
    launch("prepare_data.py", "--episodes", episodes, "--out", OUT / name, *flags, *extra)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=[
            "teacher",
            "prepare",
            "train",
            "ppo",
            "eval",
            "train-one",
            "ppo-one",
            "eval-one",
            "prepare-extra",
            "prepare-qwen",
        ],
    )
    parser.add_argument("name", nargs="?")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument(
        "--fresh-data", action="store_true", help="Use newly collected episodes in the output tree"
    )
    parser.add_argument(
        "--saved", action="store_true", help="Use distributed weights for PPO or evaluation"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    OUT = args.output.resolve()
    if OUT == ROOT or ROOT.is_relative_to(OUT):
        parser.error("Choose a dedicated output directory")
    if not args.dry_run:
        OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "teacher":
        if args.name not in TEACHERS:
            parser.error("Choose one of " + ", ".join(TEACHERS))
        recorded(
            args.name, "collect_async.py" if args.name.startswith("dataset_gptoss") else "teacher.py"
        )
    elif args.stage == "prepare":
        prepare("data_f", "--max-target-bytes", 600)
    elif args.stage == "prepare-qwen":
        prepare("data_v2")
    elif args.stage == "prepare-extra":
        prepare("data_g_all")
        prepare("data_g_succ", "--success-only")
        clean = ["--success-only", "--drop-useless", "--max-target-bytes", 400]
        prepare("data_g_clean", *clean)
        prepare("data_g_half", *clean, "--train-fraction", 0.5)
        prepare("data_g_v2", "--allocation", ROOT / "runs/dataset_gptoss_v2/allocation.json")
    else:
        family = args.stage.split("-")[0]
        program, names = {
            "train": ("train_slm.py", TRAIN),
            "ppo": ("ppo.py", PPO),
            "eval": ("eval_slm.py", EVAL),
        }[family]
        if args.stage == "eval" and args.saved:
            names = [
                n
                for n in names
                if json.loads(read(f"runs/{n}/config.json"))["ckpt"].removeprefix("../") in RELEASED
            ]
        if args.stage.endswith("-one"):
            if not args.name or Path(args.name).name != args.name or args.name in (".", ".."):
                parser.error("Supply one recorded run name")
            names = [args.name]
        for name in names:
            recorded(name, program)
