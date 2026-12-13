"""Generate the GitHub reading view, charts and README from the same data as the offline report."""

import re
from html import escape, unescape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHART = "results/ppo/comparison.svg"
BADGES = "results/zero_shot/achievements.svg"


def wins(s):
    return len(s["wins"])


def flow(data, counts):
    """Report each stage separately. Only policy evaluations have matching before/after maps."""
    t, s, q, ab = (data[key] for key in ("teachers", "students", "qwen", "additional"))

    def fraction(run):
        return f"{wins(run)}/{run['n']}"

    teacher = [["Учитель", "Исходный промпт", "Уточнённая цена верстака", "Сбор", "Обучающих ходов"]]
    for name, old, updated, collection, n in [
        ("Qwen3-8B", "zero_shot", "zero_shot_v2_qwen3_8b", "dataset", counts[1]),
        (
            "GPT-OSS-20B",
            "zero_shot_gptoss20b_low",
            "zero_shot_v2_gptoss20b_low",
            "dataset_gptoss",
            counts[0],
        ),
    ]:
        teacher.append(
            [
                name,
                fraction(t[old]),
                fraction(t[updated]),
                fraction(t[collection])
                + (" с подсказкой" if collection == "dataset" else " без подсказки"),
                f"{n:,}".replace(",", " "),
            ]
        )
    stages = [
        [
            "Демонстрации",
            "Ученик",
            "8 эпох · 30 карт",
            "16 эпох · 30 карт",
            "8 эпох · 100 карт",
            "16 эпох · 100 карт",
        ]
    ]
    for label, model in [("GPT-2", "GPT-2"), ("H-Net", "H-Net"), ("Гибрид", "Hybrid")]:
        early = data["qwen_early"].get(model, q[model])
        late = q[model] if model != "GPT-2" else None
        stages.append(
            [
                "Qwen",
                label,
                fraction(early[0]),
                fraction(late[0]) if late else "—",
                fraction(early[1]),
                fraction(late[1]) if late else "—",
            ]
        )
    for label, key, model in [("GPT-2", "gpt2_f", "GPT-2"), ("Гибрид", "hybrid_f_grid", "Hybrid")]:
        first = ab["compare_test_stage1_" + key]
        stages.append(
            [
                "GPT-OSS",
                label,
                fraction(first[0]),
                fraction(s[model][1]),
                fraction(first[1]),
                fraction(s[model][2]),
            ]
        )
    changes = [["Демонстрации", "Ученик", "30 карт", "100 карт", "Δ на 100, п.п."]]
    for name, group in [("Qwen", q), ("GPT-OSS", s)]:
        for label, key, after in [
            ("GPT-2", "GPT-2", "GPT-2 + PPO"),
            ("H-Net", "H-Net", "H-Net + PPO"),
            ("Гибрид", "Hybrid", "Hybrid + PPO"),
            ("Гибрид с ratio loss", "Hybrid", "Hybrid + PPO + ratio"),
        ]:
            if after not in group:
                continue
            before, post = group[key], group[after]

            def pair(i, before=before, post=post):
                assert before[i]["n"] == post[i]["n"]
                return f"{wins(before[i])} → {wins(post[i])}"

            changes.append([name, label, pair(-2), pair(-1), f"{wins(post[-1]) - wins(before[-1]):+d}"])
    return teacher, stages, changes


def update_table(path, slug, rows):
    start, end = f"<!-- {slug} -->", f"<!-- /{slug} -->"
    before, tail = (ROOT / path).read_text().split(start)
    _, after = tail.split(end)
    lines = ["| " + " | ".join(row) + " |" for row in rows]
    lines.insert(1, "|" + "---|" * len(rows[0]))
    (ROOT / path).write_text(before + start + "\n\n" + "\n".join(lines) + "\n\n" + end + after)


def write_summary(tables):
    for slug, rows in zip(("teachers", "stages", "changes"), tables, strict=True):
        update_table("README.md", slug, rows)


def chart_file(path, title, height, parts):
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="{height}" viewBox="0 0 900 {height}" role="img">',
        f"<title>{escape(title)}</title>",
        '<rect width="100%" height="100%" rx="12" fill="#f3f7f6"/>',
        '<g font-family="Arial, sans-serif" font-size="16" fill="#18363c">',
        f'<text x="22" y="34" font-size="21" font-weight="bold">{escape(title)}</text>',
        *parts,
        "</g></svg>",
    ]
    (ROOT / path).write_text("\n".join(svg) + "\n")


def track(y, x, w, value, n, color):
    return (
        f'<rect x="{x}" y="{y - 13}" width="{w}" height="15" rx="3" fill="#dbe4e4"/>'
        f'<rect x="{x}" y="{y - 13}" width="{w * value / n:.2f}" height="15" rx="3" fill="{color}"/>'
    )


def charts(data):
    bars = []
    for i, (name, model) in enumerate(
        [("GPT-2", "GPT-2"), ("Гибрид", "Hybrid"), ("Гибрид с ratio loss", "Hybrid + PPO + ratio")]
    ):
        y = 105 + i * 64
        before = wins(data["students"][model.split(" +")[0]][-1])
        after = wins(data["students"][model if "ratio" in model else model + " + PPO"][-1])
        color = "#ae522a" if "ratio" in model else "#007765"
        bars += [
            f'<text x="22" y="{y}" font-weight="bold">{name}</text>',
            track(y - 11, 225, 506, before, 100, "#577083"),
            track(y + 10, 225, 506, after, 100, color),
            f'<text x="746" y="{y - 11}">{before}%</text>',
            f'<text x="746" y="{y + 10}">{after}%</text>',
            f'<text x="876" y="{y}" font-weight="bold" text-anchor="end">{after - before:+d} п.п.</text>',
        ]
    bars.append(
        '<text x="22" y="61" font-size="15">В каждой паре верхняя полоса показывает результат до PPO, нижняя — после.</text>'
    )
    chart_file(CHART, "Как изменился результат на 100 картах после PPO · GPT-OSS", 270, bars)
    t = data["teachers"]
    for path, model, zkey, dkey in [
        (BADGES, "GPT-OSS-20B · уточнённый промпт", "zero_shot_v2_gptoss20b_low", "dataset_gptoss"),
        (
            "results/zero_shot/qwen.svg",
            "Qwen3-8B · при сборе использовался планировщик",
            "zero_shot",
            "dataset",
        ),
    ]:
        badge_chart(data["achievements"], t[zkey], t[dkey], path, model)


def badge_chart(names, zero, corpus, path, model):
    rows = [
        '<g font-weight="bold"><text x="22" y="69">Достижение</text><text x="328" y="69">Получено / пропущено</text><text x="620" y="69">Zero-shot</text><text x="770" y="69">Сбор</text></g>'
    ]
    ordered = sorted(
        zip(names, zero["achievements"], corpus["achievements"], strict=True),
        key=lambda row: (-row[1], -row[2]),
    )
    for i, (name, z, c) in enumerate(ordered):
        y = 105 + i * 31
        rows.extend(
            [
                f'<text x="22" y="{y}" font-size="14">{escape(name)}</text>',
                track(y, 328, 267, z, 30, "#007765"),
                f'<text x="620" y="{y}">{z}/30 · {100 * z / 30:.1f}%</text>'.replace(".", ","),
                f'<text x="770" y="{y}">{c}/1000 · {c / 10:.1f}%</text>'.replace(".", ","),
            ]
        )
    chart_file(
        path,
        model,
        105 + 31 * len(names),
        rows,
    )


def github_view(html):
    """Preserve text, tables and disclosure widgets. Replace CSS-dependent bars with SVG."""
    body = html.split("<body>")[1].split("</body>")[0]
    body = re.sub(r"<nav>.*?</nav>", "", body, flags=re.DOTALL)
    body = re.sub(r'<div class="kicker">.*?</div>', "", body)
    body = re.sub(
        r'<figure data-file="([^"]+)" data-alt="([^"]+)" class="plot">.*?</figure>',
        lambda m: f"\n\n![{m[2]}]({m[1]})\n\n",
        body,
        flags=re.DOTALL,
    )
    body = re.sub(
        r"<figure>.*?</figure>",
        f"\n\n![Успех до и после PPO на 100 картах]({CHART})\n\n",
        body,
        flags=re.DOTALL,
    )
    body = re.sub(
        r'<div class="scroll" data-series="qwen"><div class="ach">.*?</details>',
        "\n\n![67 достижений Qwen](results/zero_shot/qwen.svg)\n\n</details>",
        body,
        flags=re.DOTALL,
    )
    body = re.sub(
        r'<div class="scroll"><div class="ach">.*?</details>',
        f"\n\n![Все 67 достижений и их частоты]({BADGES})\n\n</details>",
        body,
        flags=re.DOTALL,
    )
    body = body.replace('<h3 id="validation">', "<h3>")
    body = re.sub(r"</?(?:main|header|footer|section)\b[^>]*>", "\n", body)
    body = re.sub(r'<div class="scroll">(<table>.*?</table>)</div>', r"\1", body, flags=re.DOTALL)
    body = re.sub(r'<div class="call">(.*?)</div>', r"\n\n> \1\n\n", body)
    body = re.sub(
        r"<h([1-4])>(.*?)</h\1>", lambda m: "\n\n" + "#" * int(m[1]) + " " + m[2] + "\n\n", body
    )
    body = re.sub(r"<p\b[^>]*>(.*?)</p>", r"\n\n\1\n\n", body, flags=re.DOTALL)
    body = re.sub(
        r"<pre>(.*?)</pre>",
        lambda m: "\n\n```text\n" + unescape(m[1]).strip("\n") + "\n```\n\n",
        body,
        flags=re.DOTALL,
    )
    body = re.sub(
        r"(<details(?: open)?><summary>.*?</summary>|</details>|<[uo]l>.*?</[uo]l>)",
        r"\n\n\1\n\n",
        body,
        flags=re.DOTALL,
    )

    def convert_table(m):
        rows = []
        for line in re.findall(r"<tr>(.*?)</tr>", m[0], flags=re.DOTALL):
            cells = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", line, flags=re.DOTALL)
            rows.append("| " + " | ".join(x.replace("|", "&#124;") for x in cells) + " |")
        rows.insert(1, "|" + "---|" * len(cells))
        return "\n\n" + "\n".join(rows) + "\n\n"

    body = re.sub(r"<table>.*?</table>", convert_table, body, flags=re.DOTALL)
    body = re.sub(r'<a href="([^"]+)">(.*?)</a>', r"[\2](\1)", body)
    body = body.replace(
        "Все графики и таблицы встроены в этот файл.",
        "Для чтения без интернета скачайте [автономный HTML](https://raw.githubusercontent.com/AnastasiayA26/CL-AT-Craftax/main/report.html) и откройте его в браузере.",
    )
    body = re.sub(r"\n{3,}", "\n\n", body.strip())
    title, rest = body.split("\n", 1)
    links = "[Обзор](README.md) · [Результаты по этапам](results/README.md) · [Веса и воспроизведение](ARTIFACTS.md) · [Скачать проект с HTML](https://github.com/AnastasiayA26/CL-AT-Craftax/archive/refs/heads/main.zip)"
    (ROOT / "REPORT.md").write_text(title + "\n\n" + links + "\n" + rest + "\n")
