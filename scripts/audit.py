"""Recompute the evidence in report.html from compressed episodes, without a GPU."""

import csv
import gzip
import json
from collections import Counter
from pathlib import Path
import random
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.environment.observations import ACHIEVEMENT_NAMES
from src.teachers.quality import check_step, explains_action
from src.environment.seeds import DATASET, TEST, ZERO_SHOT, goal_of, split_of
from src.environment.prompts import GOAL_IDS, GOALS, parse_response

RESULTS = ROOT / "results"
LOCAL = ROOT / "artifacts"
AUDIT = LOCAL / "audit"
VAL = range(50000, 50200)
FINAL = {
    "GPT-2": ("varf_gpt2_f_s2", "gpt2_pre"),
    "GPT-2 + PPO": ("compare_val_gpt2_post", "gpt2_post"),
    "H-Net": ("varf_hnet_f_grid", "hnet_f_grid_pre"),
    "Hybrid": ("varf_hybrid_f_s2", "hybrid_pre"),
    "Hybrid + PPO": ("compare_val_hybrid_post", "hybrid_post"),
    "Hybrid + PPO + ratio": ("compare_val_hybrid_ratio_post", "hybrid_ratio_post"),
}
QWEN = {
    "GPT-2": "pre_gpt2_v2",
    "GPT-2 + PPO": "post5_gpt2",
    "H-Net": "pre_hnet_v2s2",
    "H-Net + PPO": "post5_hnet",
    "Hybrid": "pre_hybrid_v2s2",
    "Hybrid + PPO": "post5_hybrid",
    "Hybrid + PPO + ratio": "post5_hybrid_ratio",
}
EARLY = {"H-Net": "pre_hnet_v2", "Hybrid": "pre_hybrid_v2"}
SUPPLEMENT = {"post5_hnet", *EARLY.values()}
TEACHERS = [
    "zero_shot",
    "zero_shot_v2_qwen3_8b",
    "zero_shot_gptoss20b_low",
    "zero_shot_v2_gptoss20b_low",
    "dataset",
    "dataset_gptoss",
]
REQUIRED = {
    "observation",
    "slm_input",
    "raw_response",
    "parsed_action",
    "executed_action",
    "reward",
    "new_achievements",
    "done",
    "valid",
    "has_both_tags",
}


def save(name, value):
    (RESULTS / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def load(run, seed):
    with gzip.open(LOCAL / "runs" / run / "episodes" / f"seed_{seed}.json.gz", "rt") as f:
        episode = json.load(f)
    assert episode["seed"] == seed and episode["goal_id"] == goal_of(seed), (run, seed)
    assert episode["n_steps"] == len(episode["steps"]) <= 300
    assert episode["steps"][-1]["done"] and not any(s["done"] for s in episode["steps"][:-1])
    assert episode["goal_success"] == (GOALS[episode["goal_id"]][1] in episode["achievements"])
    assert set(episode["achievements"]) <= set(ACHIEVEMENT_NAMES)
    return episode


def summarize(run, seeds, writer, reference=None):
    counts, stats, failures = Counter(), Counter(), Counter()
    wins, lengths = [], []
    by_goal = {g: [] for g in GOAL_IDS}
    sample = []
    rng = random.Random(42)
    example = None
    for seed in seeds:
        ep = load(run, seed)
        if ep["goal_success"]:
            wins.append(seed)
        lengths.append(ep["n_steps"])
        by_goal[ep["goal_id"]].append((ep["goal_success"], ep["n_steps"], ep["stop_reason"]))
        counts.update(set(ep["achievements"]))
        failures[ep["stop_reason"]] += 1
        writer.writerow(
            [
                run,
                seed,
                ep["goal_id"],
                int(ep["goal_success"]),
                ep["n_steps"],
                ep["stop_reason"],
                "|".join(ep["achievements"]),
            ]
        )
        if run in TEACHERS:
            assert ep["split"] == split_of(seed) and ep["instruction"] and ep["teacher_id"]
        for i, step in enumerate(ep["steps"]):
            stats["steps"] += 1
            valid = step["valid"] and step["has_both_tags"]
            stats["valid"] += valid
            if run in TEACHERS:
                assert REQUIRED <= step.keys() and step["t"] == i
                stats["retried"] += step["n_attempts"] > 1
                stats["one_wood"] += (
                    step["executed_action"] == "PLACE_TABLE"
                    and step["observation"]["inventory"]["wood"] == 1
                )
                stats["tables"] += step["executed_action"] == "PLACE_TABLE"
                if "navigator_action" in step:
                    stats["agreed"] += step["navigator_action"] == step["executed_action"]
                if run in ("dataset", "dataset_gptoss"):
                    index = len(sample) if len(sample) < 200 else rng.randrange(stats["steps"])
                    if index < 200:
                        row = dict(
                            seed=seed,
                            t=step["t"],
                            valid=valid,
                            action=step["parsed_action"],
                            response=step["raw_response"],
                            input=step["slm_input"],
                        )
                        if valid:
                            row.update(check_step(step))
                        if index == len(sample):
                            sample.append(row)
                        else:
                            sample[index] = row
            if reference is not None:
                for key in ("input_tokens", "output_tokens", "input_chunks", "output_chunks"):
                    stats[key] += step.get(key) or 0
                if seed == 30000 and i == 0:
                    example = step["raw_response"]
                if not valid:
                    continue
                parsed = parse_response(step["raw_response"])
                assert parsed["valid"] and parsed["action"] == step["executed_action"]
                # Only the first observation is persisted by eval_slm. Later turns
                # support the lexical action check, but no claims about grounding.
                if i == 0:
                    first = reference[seed]
                    assert first["slm_input"] == step["slm_input"]
                    row = check_step(
                        dict(
                            observation=first["observation"],
                            reasoning=parsed["reasoning"],
                            parsed_action=parsed["action"],
                        ),
                        planning_words=True,
                    )
                    stats["first_valid"] += 1
                    if row["checks"]:
                        stats["checkable"] += 1
                        stats["grounded"] += row["grounded"]
                stats["explained"] += explains_action(parsed["reasoning"], parsed["action"])
    if sample:
        (AUDIT / (run + "_sample.json")).write_text(
            json.dumps(sample, ensure_ascii=False, indent=2) + "\n"
        )
        if run == "dataset_gptoss":
            examples = [
                row
                for row in sample
                if (row["seed"], row["t"]) in {(20569, 284), (20534, 51), (20274, 101)}
            ]
            assert len(examples) == 3
            save("collection/error_examples.json", examples)
        valid_rows = [x for x in sample if x["valid"]]
        checked = [x for x in valid_rows if x["checks"]]
        stats.update(
            {
                "sample": len(sample),
                "sample_valid": len(valid_rows),
                "checkable": len(checked),
                "grounded": sum(x["grounded"] for x in checked),
                "explained": sum(x["explained"] for x in valid_rows),
            }
        )
    goals = []
    for group in by_goal.values():
        if not group:
            continue
        goals.append(
            [
                sum(x[0] for x in group),
                len(group),
                round(statistics.mean(x[1] for x in group), 1),
                sum(x[2] == "death" for x in group),
                sum(x[2] == "step_limit" for x in group),
            ]
        )
    return dict(
        n=len(seeds),
        wins=wins,
        goals=goals,
        achievements=[counts[a] for a in ACHIEVEMENT_NAMES],
        stops=failures,
        median=statistics.median(lengths),
        example=example,
        **stats,
    )


def supplementary(run, seeds, writer, reference):
    """Use the compact per-game records for the six extra evaluations when raw traces are absent."""
    import io

    path = RESULTS / "qwen" / f"{run}.csv"
    path.parent.mkdir(exist_ok=True)
    records = []
    if (LOCAL / "runs" / run / "episodes").is_dir():
        for seed in seeds:
            buffer = io.StringIO()
            m = summarize(run, [seed], csv.writer(buffer), reference)
            fields = next(csv.reader(io.StringIO(buffer.getvalue())))
            counters = (
                "valid",
                "input_tokens",
                "output_tokens",
                "input_chunks",
                "output_chunks",
                "first_valid",
                "explained",
                "checkable",
                "grounded",
            )
            records.append(
                dict(
                    zip(("run", "seed", "goal", "success", "steps", "stop", "achievements"), fields),
                    **{k: m.get(k, 0) for k in counters},
                    example=m["example"] or "",
                )
            )
        with path.open("w", newline="") as out:
            export = csv.DictWriter(out, fieldnames=records[0].keys(), lineterminator="\n")
            export.writeheader()
            export.writerows(records)
    with path.open(newline="") as source:
        records = list(csv.DictReader(source))
    assert [int(r["seed"]) for r in records] == list(seeds)
    badges, totals, stops = Counter(), Counter(), Counter()
    wins, lengths = [], []
    by_goal = {g: [] for g in GOAL_IDS}
    for r in records:
        seed, length = int(r["seed"]), int(r["steps"])
        assert r["run"] == run and r["goal"] == goal_of(seed) and 0 < length <= 300
        writer.writerow(
            [r[k] for k in ("run", "seed", "goal", "success", "steps", "stop", "achievements")]
        )
        if r["success"] == "1":
            wins.append(seed)
        lengths.append(length)
        by_goal[r["goal"]].append((int(r["success"]), length, r["stop"]))
        stops[r["stop"]] += 1
        badges.update(set(r["achievements"].split("|")) - {""})
        for k in (
            "steps",
            "valid",
            "input_tokens",
            "output_tokens",
            "input_chunks",
            "output_chunks",
            "first_valid",
            "explained",
            "checkable",
            "grounded",
        ):
            totals[k] += int(r[k])
    goals = [
        [
            sum(x[0] for x in group),
            len(group),
            round(statistics.mean(x[1] for x in group), 1),
            sum(x[2] == "death" for x in group),
            sum(x[2] == "step_limit" for x in group),
        ]
        for group in by_goal.values()
    ]
    return dict(
        n=len(seeds),
        wins=wins,
        goals=goals,
        achievements=[badges[a] for a in ACHIEVEMENT_NAMES],
        stops=stops,
        median=statistics.median(lengths),
        example=records[0]["example"] or None,
        **totals,
    )


def split_results():
    """Publish per-episode outcomes grouped by study. Raw answers stay local."""
    from contextlib import ExitStack

    stages = ("zero_shot", "collection", "pretraining", "ppo", "ablation_studies")
    groups = {run: ("zero_shot" if run.startswith("zero_shot") else "collection") for run in TEACHERS}
    for _, (validation, slug) in FINAL.items():
        stage = "ppo" if slug.endswith("_post") else "pretraining"
        groups[validation] = stage
        groups["compare_test_" + slug] = stage
    with ExitStack() as stack:
        raw = stack.enter_context((AUDIT / "episodes.csv").open(newline=""))
        records = csv.reader(raw)
        headers = next(records)
        writers = {}
        for stage in stages:
            dest = stack.enter_context((RESULTS / stage / "episodes.csv").open("w", newline=""))
            writers[stage] = csv.writer(dest)
            writers[stage].writerow(headers)
        for row in records:
            writers[groups.get(row[0], "ablation_studies")].writerow(row)


def main():
    AUDIT.mkdir(parents=True, exist_ok=True)
    for folder in ("zero_shot", "collection", "pretraining", "ppo", "ablation_studies"):
        (RESULTS / folder).mkdir(parents=True, exist_ok=True)
    if (
        not (LOCAL / "runs/dataset_gptoss/episodes").exists()
        or not (LOCAL / "runs/zero_shot/episodes").exists()
    ):
        raise SystemExit("Install the datasets and evaluation episodes with scripts/artifacts.py first.")
    ref = {
        seed: load("zero_shot_v2_gptoss20b_low" if seed >= 30000 else "dataset_gptoss", seed)["steps"][0]
        for seed in ZERO_SHOT + TEST
    }
    qref = {
        seed: load("zero_shot" if seed >= 30000 else "dataset", seed)["steps"][0]
        for seed in ZERO_SHOT + TEST
    }
    assert all(ref[seed]["slm_input"] == qref[seed]["slm_input"] for seed in ref)
    prompt = lambda run: json.loads((ROOT / "configs/teachers" / f"{run}.json").read_text())[
        "system_prompt"
    ]
    assert prompt("zero_shot_v2_gptoss20b_low") == prompt("dataset_gptoss")
    (RESULTS / "zero_shot/prompt.txt").write_text(
        prompt("dataset_gptoss") + "\n\n" + ref[30000]["teacher_user_message"] + "\n"
    )
    results = {
        "achievements": ACHIEVEMENT_NAMES,
        "teachers": {},
        "students": {},
        "qwen": {},
        "qwen_early": {},
        "example": {"seed": 30000, "input": ref[30000]["slm_input"]},
        "planner": {k: qref[20900][k] for k in ("navigator_action", "navigator_note", "raw_response")},
        "additional": {},
    }
    with (AUDIT / "episodes.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "seed", "goal", "success", "steps", "stop", "achievements"])
        for run in TEACHERS:
            seeds = ZERO_SHOT if run.startswith("zero_shot") else DATASET
            assert len(list((LOCAL / "runs" / run / "episodes").glob("*.gz"))) == len(seeds)
            results["teachers"][run] = summarize(run, seeds, writer)
        for label, (val, slug) in FINAL.items():
            run = "compare_test_" + slug
            results["students"][label] = [
                summarize(val, VAL, writer),
                summarize(run, ZERO_SHOT, writer, ref),
                summarize(run, TEST, writer, ref),
            ]
        for key, group in (("qwen", QWEN), ("qwen_early", EARLY)):
            for label, slug in group.items():
                evaluate = supplementary if slug in SUPPLEMENT else summarize
                results[key][label] = [
                    evaluate("eval_" + slug, ZERO_SHOT, writer, qref),
                    evaluate("heldout_" + slug, TEST, writer, qref),
                ]
        extra = results["additional"]
        for run in (
            "varf_gpt2_f varf_hybrid_f_grid varf_hybrid_f_plain varf_hybrid_f_grid_pickaxe2 "
            "varg_all varg_succ varg_clean varg_wa3 varg_do varg_half varg_all_s2 varg_v2_s2 "
            "var9_base var9_warm0 var9_top2 var9_lr5 var9_nokl var10_act var10_hard var10_hardact "
            "var10_hardact_dp var10_hardact_lr val_gpt2_ppo_length_upd6 val_gpt2_ppo_length_upd10"
        ).split():
            extra[run] = summarize(run, VAL, writer)
        for run in ["replica_61000_gpt2_pre", "replica_61000_gpt2_post", "replica_61000_hybrid_pre"]:
            extra[run] = summarize(run, range(61000, 61200), writer)
        for run in [
            "compare_test_gpt2_round9_pre",
            "compare_test_gpt2_round9_nokl_post",
            "compare_test_stage1_gpt2_f",
            "compare_test_stage1_hybrid_f_grid",
        ]:
            extra[run] = [summarize(run, seeds, writer) for seeds in (ZERO_SHOT, TEST)]
    save("metrics.json", results)
    split_results()
    for name in ["dataset_gptoss", "dataset"]:
        with (AUDIT / (name + "_split.csv")).open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["seed", "split", "goal", "path"])
            for seed in DATASET:
                writer.writerow(
                    [seed, split_of(seed), goal_of(seed), f"runs/{name}/episodes/seed_{seed}.json.gz"]
                )
    for k, v in results["students"].items():
        print(k, [len(x["wins"]) for x in v])


if __name__ == "__main__":
    main()
