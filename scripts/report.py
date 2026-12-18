"""Refresh result figures and render the current README as a self-contained HTML report."""
import base64
import hashlib
import json
import mimetypes
import re
from pathlib import Path

from markdown_it import MarkdownIt
from training_curves import main as build_training_curves
from report_figures import render
from report_views import flow, update_table, write_summary

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text())


def embed_image(match):
    path = match[1]
    mime = mimetypes.guess_type(path)[0]
    encoded = base64.b64encode((ROOT / path).read_bytes()).decode()
    return f'data-file="{path}" src="data:{mime};base64,{encoded}"'


def main():
    data = read("results/metrics.json")
    render(data)
    build_training_curves()
    counts = [
        read(f"results/collection/{name}_filter.json")["kept_train"] for name in ("gptoss", "qwen")
    ]
    tables = flow(data, counts)
    write_summary(tables)
    overview = [["Карты", "Ученик", "8 эпох", "16 эпох", "После PPO", "Δ побед"]]
    for index, size in [(-1, 100), (-2, 30)]:
        for label, key, model, after in [
            ("GPT-2", "gpt2_f", "GPT-2", "GPT-2 + PPO"),
            ("Гибрид", "hybrid_f_grid", "Hybrid", "Hybrid + PPO"),
            ("Гибрид с ratio loss", "hybrid_f_grid", "Hybrid", "Hybrid + PPO + ratio"),
        ]:
            runs = [
                data["additional"]["compare_test_stage1_" + key][index],
                data["students"][model][index],
                data["students"][after][index],
            ]
            assert all(run["n"] == size for run in runs)
            scores = [len(run["wins"]) for run in runs]
            overview.append([str(size), label, *map(str, scores), f"{scores[2] - scores[1]:+d}"])
    update_table("README.md", "overview", overview)

    source = (ROOT / "README.md").read_bytes()
    body = MarkdownIt("commonmark", {"html": True}).enable("table").render(source.decode())
    body = re.sub(r'src="(results/[^"]+)"', embed_image, body)
    template = (ROOT / "scripts/report_template.html").read_text()
    html = template.replace("{{digest}}", hashlib.sha256(source).hexdigest()).replace("{{body}}", body)
    (ROOT / "report.html").write_text(html)


if __name__ == "__main__":
    main()
