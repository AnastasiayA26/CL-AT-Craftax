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
ARTIFACTS = ROOT / "artifacts"
PROGRAMS = {
    "train": ("pretraining", "src.training.pretrain"),
    "ppo": ("ppo", "src.ppo.train"),
    "eval": ("evaluation", "src.evaluation.play"),
    "teacher": ("teachers", "src.teachers.teacher"),
    "async": ("teachers", "src.teachers.collect_async"),
}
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
    row["path"] for row in json.loads((ROOT / "configs/release.json").read_text())["weights"].values()
}


RELEASED.update(
    row["path"] for row in json.loads((ROOT / "configs/qwen_release.json").read_text()).values()
)


def read(path):
    return (ROOT / path).read_text()


def launch(module, *options):
    command = [sys.executable, "-m", module, *map(str, options)]
    print(shlex.join(command), flush=True)
    if not args.dry_run:
        subprocess.run(command, cwd=ROOT, check=True)


def recorded(name, family):
    """Project paths are relative to the repository. New outputs use --output."""
    config_dir, module = PROGRAMS[family]
    filename = f"configs/{config_dir}/{name}.json"
    if not (ROOT / filename).is_file() or name in ("allocation", "pickaxe_windows"):
        raise SystemExit(f"No run named {name!r} in configs/{config_dir}/.")
    config = json.loads(read(filename))
    options = []
    # Recorded metadata includes non-CLI fields, such as the full teacher prompt.
    # Inspect the parser without importing CUDA dependencies in dry runs.
    source = read(module.replace(".", "/") + ".py")
    flags = [
        node.args[0].value
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "add_argument"
    ]
    for flag in flags:
        key = flag[2:].replace("-", "_")
        value = config.get(key)
        if key == "model_path":
            value = args.model_dir.resolve() if args.model_dir else ROOT / config["model_path"]
            if not args.dry_run and not value.is_dir():
                raise SystemExit("Pass --model-dir pointing to the pinned teacher snapshot.")
        elif key == "out":
            parent = "ckpt" if family in ("ppo", "train") else "runs"
            value = OUT / parent / name
            if value.exists() and not args.dry_run:
                raise SystemExit(f"Output already exists: {value}. Choose an empty --output directory.")
        elif key == "ckpt" and args.saved:
            if value not in RELEASED:
                raise SystemExit(
                    f"{value} is an exploratory checkpoint. Train it locally and omit --saved."
                )
            value = ARTIFACTS / value
            if not args.dry_run and not value.is_file():
                raise SystemExit("Run python3 scripts/artifacts.py weights first.")
        elif value and key in ("pickaxe_windows", "bpe"):
            value = ROOT / value
        elif value and key in ("data", "val", "init", "ckpt"):
            value = OUT / value
        if value is True:
            options.append(flag)
        elif value is not None and value is not False:
            options.extend([flag, value])
    launch(module, *options)


def prepare(name, *extra):
    raw = OUT if args.fresh_data else ARTIFACTS
    source = "dataset" if name == "data_v2" else "dataset_gptoss"
    episodes = str(raw / "runs" / source / "episodes")
    if name == "data_g_v2":
        extra_dir = OUT / "runs/dataset_gptoss_extra/episodes"
        if not args.dry_run and len(list(extra_dir.glob("seed_*.json.gz"))) != 360:
            raise SystemExit("Collect the optional dataset_gptoss_extra run before building data_g_v2.")
        episodes += "," + str(extra_dir)
    if not args.dry_run and len(list(Path(episodes.split(",")[0]).glob("seed_*.json.gz"))) != 1000:
        raise SystemExit("Expected 1,000 teacher episodes. Extract the private dataset first.")
    flags = [
        "--bpe-from",
        ROOT / "src/tokenization" / ("qwen.json" if name == "data_v2" else "gptoss.json"),
    ]
    if name != "data_v2":
        flags.append("--planning-words")
    launch("src.training.prepare", "--episodes", episodes, "--out", OUT / name, *flags, *extra)


def main(default_stage=None):
    global args, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    if default_stage is None:
        parser.add_argument(
            "stage",
            choices=[
                "teacher",
                "prepare",
                "prepare-qwen",
                "prepare-extra",
                "train",
                "train-one",
                "eval",
                "eval-one",
                "ppo",
                "ppo-one",
            ],
        )
    else:
        parser.set_defaults(stage=default_stage)
    parser.add_argument("name", nargs="?", help="Run name from configs/. Omit to run the full stage.")
    parser.add_argument("--model-dir", type=Path, help="Local snapshot of the teacher model")
    parser.add_argument("--output", type=Path, default=ROOT / "reproduction")
    parser.add_argument("--fresh-data", action="store_true", help="Prepare newly collected episodes")
    parser.add_argument(
        "--saved", action="store_true", help="Use published weights for PPO or evaluation"
    )
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running them")
    args = parser.parse_args()
    OUT = args.output.resolve()
    if OUT == ROOT or ROOT.is_relative_to(OUT) or OUT.is_relative_to(ARTIFACTS):
        parser.error("Choose a dedicated output directory")
    if args.name and (Path(args.name).name != args.name or args.name in (".", "..")):
        parser.error("Supply a run name, not a path")
    if args.saved and args.stage.split("-")[0] not in ("eval", "ppo"):
        parser.error("--saved is for PPO and evaluation")
    if args.stage.endswith("-one") and not args.name:
        parser.error("Supply one recorded run name")
    if args.name and args.stage.startswith("prepare"):
        parser.error("Preparation takes no run name")
    if not args.dry_run:
        OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "teacher":
        if args.name not in TEACHERS:
            parser.error("Choose one of " + ", ".join(TEACHERS))
        recorded(args.name, "async" if args.name.startswith("dataset_gptoss") else "teacher")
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
        prepare("data_g_v2", "--allocation", ROOT / "configs/teachers/allocation.json")
    else:
        family = args.stage.split("-")[0]
        names = {"train": TRAIN, "ppo": PPO, "eval": EVAL}[family]
        if args.name:
            names = [args.name]
        elif family == "eval" and args.saved:
            names = [
                n for n in names if json.loads(read(f"configs/evaluation/{n}.json"))["ckpt"] in RELEASED
            ]
        for name in names:
            recorded(name, family)


if __name__ == "__main__":
    main()
