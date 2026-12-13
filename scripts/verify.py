"""Check the published numbers against per-episode CSVs and training logs, offline."""

from collections import Counter, defaultdict
import csv
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from urllib.parse import urlsplit

from audit import FINAL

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
    check(len(re.findall(r"^\|(?:---\|)+$", md, re.M)) == page.tables, "Markdown tables")
    check(md.count("<details") == md.count("</details>") and "</pre>" not in md, "Markdown sections")
    check(md.count("```text") == (ROOT / "report.html").read_text().count("<pre>"), "Markdown examples")
    for path, n in [("ppo/comparison", 6), ("zero_shot/achievements", 67)]:
        file = f"results/{path}.svg"
        check(file in md and len(ET.parse(ROOT / file).findall(".//{*}rect")) == 2 * n + 1, file)
    for doc in ("README.md", "REPORT.md", "ARTIFACTS.md", "results/README.md", "report.html"):
        source = ROOT / doc
        links = page.links if doc.endswith("html") else re.findall(r"\]\(([^)]+)\)", source.read_text())
        for href in links:
            url = urlsplit(href)
            if url.scheme:
                continue
            target = source.parent / url.path if url.path else source
            check(target.exists(), f"{doc} -> {href}")
            if url.fragment:
                check(
                    url.fragment in page.ids
                    if target.suffix == ".html"
                    else f'id="{url.fragment}"' in target.read_text(),
                    href,
                )
    print(f"Report: {page.tables} tables. Local links resolved.")


def outcomes():
    rows = defaultdict(dict)
    for stage, count in (
        ("zero_shot", 120),
        ("collection", 2000),
        ("pretraining", 990),
        ("ppo", 990),
        ("ablation_studies", 6700),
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


def main():
    check_links()
    rows = outcomes()
    data = read("results/metrics.json")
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
        checked.update((run, seed) for seed in subset)

    for name, m in data["teachers"].items():
        compare(name, m)
    for name, (validation, slug) in FINAL.items():
        val, test, held = data["students"][name]
        compare(validation, val, range(50000, 50200))
        compare("compare_test_" + slug, test, range(30000, 30030))
        compare("compare_test_" + slug, held, range(20900, 21000))
        print(f"{name}: {len(val['wins'])}/200, {len(test['wins'])}/30, {len(held['wins'])}/100")
    for name, slug in zip(
        FINAL,
        [
            "pre_gpt2_v2",
            "post5_gpt2",
            "pre_hnet_v2s2",
            "pre_hybrid_v2s2",
            "post5_hybrid",
            "post5_hybrid_ratio",
        ],
    ):
        compare("eval_" + slug, data["qwen"][name][0])
        compare("heldout_" + slug, data["qwen"][name][1])
    for name, m in data["additional"].items():
        if isinstance(m, list):
            compare(name, m[0], range(30000, 30030))
            compare(name, m[1], range(20900, 21000))
        else:
            compare(name, m)
    check(len(checked) == 10800, "episode coverage")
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
    print(f"Verified {len(checked)} games, {len(rows)} runs and all three main PPO logs.")


if __name__ == "__main__":
    main()
