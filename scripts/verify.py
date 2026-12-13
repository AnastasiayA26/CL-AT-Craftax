"""Check the published numbers against per-episode CSVs and training logs, offline."""

import csv
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

from audit import EARLY, FINAL, GOAL_IDS, QWEN
from sampling import GOALS, load_trials
from trace_boundaries import example

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text())


def check(value, context):
    if not value:
        raise ValueError(f"Verification failed: {context}")


class Report(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.ids = set()
        self.tables = 0

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.add(attrs["id"])
        if "href" in attrs:
            self.links.append(attrs["href"])
        if tag == "table":
            self.tables += 1


def check_links():
    page = Report()
    page.feed((ROOT / "report.html").read_text())
    check(page.tables >= 20, "report tables")
    md = (ROOT / "REPORT.md").read_text()
    check(len(re.findall(r"^\|(?:---\|)+$", md, re.MULTILINE)) == page.tables, "Markdown tables")
    check(md.count("<details") == md.count("</details>") and "</pre>" not in md, "Markdown sections")
    check(md.count("```text") == (ROOT / "report.html").read_text().count("<pre>"), "Markdown examples")
    for path, n in [("ppo/comparison", 6), ("zero_shot/achievements", 67), ("zero_shot/qwen", 67)]:
        file = f"results/{path}.svg"
        check(file in md and len(ET.parse(ROOT / file).findall(".//{*}rect")) == 2 * n + 1, file)
    for doc in (
        "README.md",
        "REPORT.md",
        "ARTIFACTS.md",
        "results/README.md",
        "results/sampling/README.md",
        "report.html",
    ):
        source = ROOT / doc
        links = page.links if doc.endswith("html") else re.findall(r"\]\(([^)]+)\)", source.read_text())
        for href in links:
            url = urlsplit(href)
            if url.scheme:
                continue
            target = source.parent / url.path if url.path else source
            check(target.exists(), f"{doc} -> {href}")
            if url.fragment:
                fragment = unquote(url.fragment)
                if target.suffix == ".html":
                    check(fragment in page.ids, href)
                else:
                    content = target.read_text()
                    headings = re.findall(r"^#{1,6} ([\w -]+)$", content, re.MULTILINE)
                    anchors = {heading.lower().replace(" ", "-") for heading in headings}
                    check(fragment in anchors or f'id="{fragment}"' in content, href)
    print(f"Report: {page.tables} tables. Local links resolved.")


def outcomes():
    rows = defaultdict(dict)
    for stage, count in (
        ("zero_shot", 120),
        ("collection", 2000),
        ("pretraining", 990),
        ("ppo", 990),
        ("ablation_studies", 7090),
    ):
        with (ROOT / "results" / stage / "episodes.csv").open(newline="") as src:
            records = list(csv.DictReader(src))
        check(len(records) == count, stage)
        for row in records:
            name, seed = row["run"], int(row["seed"])
            check(seed not in rows[name], f"duplicate {name} {seed}")
            check(0 < int(row["steps"]) <= 300 and row["success"] in ("0", "1"), (name, seed))
            rows[name][seed] = row
    for name in rows:
        folder = "teachers" if name.startswith(("dataset", "zero_shot")) else "evaluation"
        check((ROOT / "configs" / folder / f"{name}.json").exists(), name)
    return rows


def check_figures(data):
    html = (ROOT / "report.html").read_text()
    md = (ROOT / "REPORT.md").read_text()
    for path in (
        "ppo/comparison",
        "zero_shot/achievements",
        "zero_shot/qwen",
        "qwen/token-boundaries",
        "pretraining/tokens",
        "pretraining/loss",
        "ppo/diagnostics",
        "ppo/hybrid-goals",
    ):
        file = f"results/{path}.svg"
        svg = (ROOT / file).read_text().strip()
        check(file in md and svg in html and ET.fromstring(svg).find("{*}desc") is not None, file)
    for path in ("pretraining/loss", "ppo/diagnostics"):
        file = f"results/{path}.svg"
        for text, marker in ((md, f"]({file})"), (html, f'data-file="{file}"')):
            before, found, _ = text.partition(marker)
            check(found and before.count("<details") == before.count("</details>"), f"inline {file}")
    prompt, answer = example(data)
    text = prompt + answer
    trace = read("results/qwen/boundaries.json")
    check(
        trace["seed"] == data["example"]["seed"]
        and trace["sha256"] == hashlib.sha256(text.encode()).hexdigest(),
        "trace source",
    )
    check((trace["prompt_bytes"], trace["answer_bytes"]) == (len(prompt), len(answer)), "trace lengths")
    rows = prompt.splitlines(keepends=True)
    grid = list(range(len("".join(rows[:4])), len("".join(rows[:13]))))
    check(len(grid) == 108, "grid bytes")
    for key, counts in [
        ("gpt2-pre.pt", (330, 51)),
        ("hnet-pre.pt", (358, 44)),
        ("hybrid-pre.pt", (360, 48)),
    ]:
        record = trace["models"][key]
        starts = record["starts"]
        check(starts == sorted(set(starts)) and starts[0] == 0 and starts[-1] < len(text), key)
        check(record["forced"] == ([] if key == "gpt2-pre.pt" else grid), key)
        check(set(record["forced"]) <= set(starts), key)
        check(
            (record["prompt_units"], record["answer_units"])
            == counts
            == (sum(i < len(prompt) for i in starts), sum(i >= len(prompt) for i in starts)),
            key,
        )
    start = prompt.index(".....@...._")
    check(
        [i - start for i in trace["models"]["gpt2-pre.pt"]["starts"] if start <= i < start + 11]
        == [0, 10],
        "map BPE",
    )
    for name in ("GPT-2", "H-Net", "Hybrid"):
        rows = data["qwen_early"].get(name, data["qwen"][name])
        check([r["n"] for r in rows] == [30, 100], name)
    check("200 карт" in md and "155/200" in md and "144/200" in md, "validation explanation")
    print("Verified eight figures, validation results and three boundary traces.")


def check_sampling(rows):
    trials = load_trials()
    check(list(GOALS) == list(GOAL_IDS), "sampling goal order")
    overlap = 0
    for name, trial in trials.items():
        first, last = map(int, trial["maps"].split("-"))
        count = int(trial["games"])
        wins = {g: int(trial[g]) for g in GOALS}
        check(count == last - first + 1 and sum(wins.values()) == int(trial["wins"]), name)
        check(all(0 <= n <= count // len(GOALS) for n in wins.values()), name)
        if name.startswith("heldout_"):
            short = trials[name.replace("heldout_", "eval_")]
            check(short["checkpoint"] == trial["checkpoint"], name)
        if name in rows:
            overlap += 1
            check(set(rows[name]) == set(range(first, last + 1)), name)
            solved = Counter(g["goal"] for g in rows[name].values() if g["success"] == "1")
            check(solved == Counter(wins), name)
    check(overlap == 24, "coverage of sampling trials in the main game tables")
    a, b = trials["varg_all_nu35"], trials["varg_prog"]
    for column in ("train_rows", "epochs", "updates", "maps", "temperature", "slots"):
        check(a[column] == b[column], f"matched subsets: {column}")
    print(f"Sampling: {len(trials)} evaluations, {overlap} cross-checked against the main tables.")


def check_teacher_progress(rows):
    # Intermediate achievements on the same twelve maps with a long goal.
    targets = {"make_stone_pickaxe", "collect_iron"}
    progress = ("COLLECT_WOOD", "PLACE_TABLE", "COLLECT_STONE")
    maps = []
    for run, counts, solved in (
        ("zero_shot_v2_qwen3_8b", (12, 3, 2), (0, 0)),
        ("zero_shot_v2_gptoss20b_low", (12, 12, 9), (5, 3)),
    ):
        games = [g for g in rows[run].values() if g["goal"] in targets]
        maps.append({(g["seed"], g["goal"]) for g in games})
        badges = Counter(a for game in games for a in set(game["achievements"].split("|")))
        check(tuple(badges[a] for a in progress) == counts, run)
        wins = Counter(g["goal"] for g in games if g["success"] == "1")
        check((wins["make_stone_pickaxe"], wins["collect_iron"]) == solved, run)
    check(len(maps[0]) == 12 and maps[0] == maps[1], "teacher long-goal maps")


def main():
    check_links()
    rows = outcomes()
    check_sampling(rows)
    check_teacher_progress(rows)
    data = read("results/metrics.json")
    check_figures(data)
    checked = set()

    def compare(run, metrics, seeds=None):
        subset = sorted(rows[run]) if seeds is None else list(seeds)
        games = [rows[run][seed] for seed in subset]
        solved = [int(g["seed"]) for g in games if g["success"] == "1"]
        badges = Counter(a for g in games for a in set(g["achievements"].split("|")) if a)
        check(len(games) == metrics["n"] and solved == metrics["wins"], run)
        check(sum(int(g["steps"]) for g in games) == metrics["steps"], run)
        check(Counter(g["stop"] for g in games) == metrics["stops"], run)
        check([badges[a] for a in data["achievements"]] == metrics["achievements"], run)
        for goal, by_goal in zip(GOAL_IDS, metrics["goals"], strict=True):
            group = [g for g in games if g["goal"] == goal]
            check([sum(int(g["success"]) for g in group), len(group)] == by_goal[:2], (run, goal))
            check(
                [sum(g["stop"] == k for g in group) for k in ("death", "step_limit")] == by_goal[3:],
                (run, goal, "stops"),
            )
        checked.update((run, seed) for seed in subset)

    for name, m in data["teachers"].items():
        compare(name, m)
    for name, (validation, slug) in FINAL.items():
        val, test, held = data["students"][name]
        compare(validation, val, range(50000, 50200))
        compare("compare_test_" + slug, test, range(30000, 30030))
        compare("compare_test_" + slug, held, range(20900, 21000))
        print(f"{name}: {len(val['wins'])}/200, {len(test['wins'])}/30, {len(held['wins'])}/100")
    for key, group in (("qwen", QWEN), ("qwen_early", EARLY)):
        for name, slug in group.items():
            short, held = data[key][name]
            compare("eval_" + slug, short, range(30000, 30030))
            compare("heldout_" + slug, held, range(20900, 21000))
            print(f"{key} {name}: {len(short['wins'])}/30, {len(held['wins'])}/100")
    for group in ("qwen", "students"):
        for name, series in data[group].items():
            check(
                series[-2]["example"] and series[-2]["input_tokens"] and series[-2]["output_tokens"],
                (group, name),
            )
    check(
        data["example"]["seed"] == 30000
        and data["example"]["input"] in (ROOT / "REPORT.md").read_text(),
        "source map",
    )
    check(
        data["example"]["input"].splitlines()[8] == ".....@...._"
        and data["example"]["input"].splitlines()[6][5] == "T",
        "map geometry",
    )
    report = (ROOT / "REPORT.md").read_text()
    results = re.search(r"^## 6\. .*?^## 7\. ", report, re.MULTILINE | re.DOTALL)
    check(results is not None, "GPT-OSS results section")
    check("H-Net" not in results[0], "GPT-OSS policy selection")
    prompts = {
        p.stem: json.loads(p.read_text()).get("system_prompt")
        for p in (ROOT / "configs/teachers").glob("*.json")
        if p.stem != "allocation"
    }
    v1 = prompts["zero_shot"]
    v2 = prompts["zero_shot_v2_qwen3_8b"]
    check(v1 == prompts["zero_shot_gptoss20b_low"], "base prompts")
    check(v2 == prompts["zero_shot_v2_gptoss20b_low"] == prompts["dataset_gptoss"], "collection prompt")
    check(
        v1.replace("needs wood)", "needs 2 wood)").replace(
            "A crafting table costs wood", "A crafting table costs 2 wood"
        )
        == v2,
        "exact v2 change",
    )
    for file, entry in read("configs/qwen_release.json").items():
        check(
            any(
                read("configs/evaluation/eval_" + slug + ".json")["ckpt"] == entry["path"]
                and read("configs/evaluation/heldout_" + slug + ".json")["ckpt"] == entry["path"]
                for slug in QWEN.values()
            ),
            file,
        )
    for name, m in data["additional"].items():
        if isinstance(m, list):
            compare(name, m[0], range(30000, 30030))
            compare(name, m[1], range(20900, 21000))
        else:
            compare(name, m)
    check(len(checked) == 11190 == sum(map(len, rows.values())), "episode coverage")
    for name in ("ppo5_gpt2", "ppo5_hnet", "ppo5_hybrid", "ppo5_hybrid_ratio"):
        cfg = read(f"configs/ppo/{name}.json")
        logs = [
            json.loads(line)
            for line in (ROOT / f"logs/ppo/{name}/updates.jsonl").read_text().splitlines()
        ]
        check(len(logs) == 24 and logs[-1]["env_steps"] == cfg["budget"] == 24576, name)
        check(logs[-1]["episodes"] == len(read(f"logs/ppo/{name}/episodes.json")), name)
    check(
        read("configs/ppo/ppo5_hybrid.json")["ckpt"]
        == read("configs/ppo/ppo5_hybrid_ratio.json")["ckpt"],
        "Qwen hybrid start",
    )
    for name in ("compare_ppo_gpt2", "compare_ppo_hybrid", "compare_ppo_hybrid_ratio"):
        cfg = read(f"configs/ppo/{name}.json")
        logs = [
            json.loads(line)
            for line in (ROOT / f"logs/ppo/{name}/updates.jsonl").read_text().splitlines()
        ]
        check(len(logs) == 14 and logs[-1]["env_steps"] == cfg["budget"] == 229376, name)
        check(
            sum(row["upd_episodes"] for row in logs) == len(read(f"logs/ppo/{name}/episodes.json")), name
        )
    base = read("configs/ppo/compare_ppo_hybrid.json")
    ratio = read("configs/ppo/compare_ppo_hybrid_ratio.json")
    check(base["ckpt"] == ratio["ckpt"] and base["seed"] == ratio["seed"], "hybrid initialization")
    check(base["lam"] == 0 and ratio["lam"] == 0.03 and ratio["ratio_N"] == 4, "ratio loss")
    print(f"Verified {len(checked)} games, {len(rows)} runs and all seven reported PPO logs.")


if __name__ == "__main__":
    main()
