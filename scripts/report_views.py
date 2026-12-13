"""Generate the GitHub reading view, charts and README from the same data as the offline report."""

from html import escape, unescape
from pathlib import Path
import re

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

    teacher = [["Этап", "GPT-OSS-20B", "Qwen3-8B"]]
    for label, main, other in [
        ("Zero-shot v1", "zero_shot_gptoss20b_low", "zero_shot"),
        ("Zero-shot v2", "zero_shot_v2_gptoss20b_low", "zero_shot_v2_qwen3_8b"),
        ("Сбор демонстраций", "dataset_gptoss", "dataset"),
    ]:
        teacher.append([label, fraction(t[main]), fraction(t[other])])
    teacher.extend(
        [
            ["Условия сбора", "v2 без подсказок", "v1 с планировщиком"],
            ["Ходы в обучении после отбора", *[f"{n:,}".replace(",", " ") for n in counts]],
        ]
    )
    stages = [["Модель и этап", "Валидация · 200", "Тест · 30", "Отложенные · 100"]]
    for label, key in [("GPT-2", "gpt2_f"), ("Гибрид", "hybrid_f_grid")]:
        first = [ab["varf_" + key], *ab["compare_test_stage1_" + key]]
        stages.append([label + " · 8 эпох", *map(fraction, first)])
    stages.append(["H-Net · 8 эпох", *map(fraction, s["H-Net"])])
    for key, label in [("GPT-2", "GPT-2"), ("Hybrid", "Гибрид")]:
        stages.append([label + " · 16 эпох", *map(fraction, s[key])])
    changes = [
        ["Серия", "Политика", "Тест · 30", "Отложенные · 100", "Δ на 100, п.п.", "Валидация · 200"]
    ]
    for name, group in [("GPT-OSS", s), ("Qwen", q)]:
        for label, k, after in [
            ("GPT-2", "GPT-2", "GPT-2 + PPO"),
            ("Гибрид", "Hybrid", "Hybrid + PPO"),
            ("Гибрид с ratio loss", "Hybrid", "Hybrid + PPO + ratio"),
        ]:
            before, post = group[k], group[after]

            def pair(i):
                assert before[i]["n"] == post[i]["n"]
                return f"{wins(before[i])} → {wins(post[i])}"

            changes.append(
                [
                    name,
                    label,
                    pair(-2),
                    pair(-1),
                    f"{wins(post[-1]) - wins(before[-1]):+d}",
                    pair(0) if len(before) == 3 else "—",
                ]
            )
    return teacher, stages, changes


def write_summary(tables):
    path = ROOT / "README.md"
    text = path.read_text()
    for slug, rows in zip(("teachers", "stages", "changes"), tables):
        start, end = f"<!-- {slug} -->", f"<!-- /{slug} -->"
        before, tail = text.split(start)
        _, after = tail.split(end)
        lines = ["| " + " | ".join(row) + " |" for row in rows]
        lines.insert(1, "|" + "---|" * len(rows[0]))
        text = before + start + "\n\n" + "\n".join(lines) + "\n\n" + end + after
    path.write_text(text)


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
    for i, (name, runs) in enumerate(data["students"].items()):
        v = wins(runs[-1])
        y = 73 + 36 * i
        color = "#ae522a" if "ratio" in name else "#007765" if "PPO" in name else "#577083"
        bars.extend(
            [
                f'<text x="22" y="{y}">{escape(name)}</text>',
                track(y, 247, 563, v, 100, color),
                f'<text x="875" text-anchor="end" y="{y}" font-weight="bold">{v}%</text>',
            ]
        )
    chart_file(CHART, "Выполненные задания на 100 отложенных картах · серия GPT-OSS", 282, bars)
    t = data["teachers"]
    rows = [
        '<g font-weight="bold"><text x="22" y="69">Достижение</text><text x="328" y="69">Получено / пропущено</text><text x="620" y="69">Zero-shot</text><text x="770" y="69">Сбор</text></g>'
    ]
    for i, (name, z, c) in enumerate(
        zip(
            data["achievements"],
            t["zero_shot_v2_gptoss20b_low"]["achievements"],
            t["dataset_gptoss"]["achievements"],
            strict=True,
        )
    ):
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
        BADGES,
        "GPT-OSS-20B · достижения в играх с промптом v2",
        105 + 31 * len(data["achievements"]),
        rows,
    )


def github_view(html):
    """Preserve text, tables and disclosure widgets. Replace CSS-dependent bars with SVG."""
    body = html.split("<body>")[1].split("</body>")[0]
    body = re.sub(r"<nav>.*?</nav>", "", body, flags=re.S)
    body = re.sub(r'<div class="kicker">.*?</div>', "", body)
    body = re.sub(
        r"<figure>.*?</figure>",
        f"\n\n![Успех до и после PPO на 100 картах]({CHART})\n\n",
        body,
        flags=re.S,
    )
    body = re.sub(
        r'<div class="scroll"><div class="ach">.*?</details>',
        f"\n\n![Все 67 достижений и их частоты]({BADGES})\n\n</details>",
        body,
        flags=re.S,
    )
    body = re.sub(r"</?(?:main|header|footer|section)\b[^>]*>", "\n", body)
    body = re.sub(r'<div class="scroll">(<table>.*?</table>)</div>', r"\1", body, flags=re.S)
    body = re.sub(r'<div class="call">(.*?)</div>', r"\n\n> \1\n\n", body)
    body = re.sub(
        r"<h([1-4])>(.*?)</h\1>", lambda m: "\n\n" + "#" * int(m[1]) + " " + m[2] + "\n\n", body
    )
    body = re.sub(r"<p\b[^>]*>(.*?)</p>", r"\n\n\1\n\n", body, flags=re.S)
    body = re.sub(
        r"<pre>(.*?)</pre>",
        lambda m: "\n\n```text\n" + unescape(m[1]).strip("\n") + "\n```\n\n",
        body,
        flags=re.S,
    )
    body = re.sub(
        r"(<details(?: open)?><summary>.*?</summary>|</details>|<[uo]l>.*?</[uo]l>)",
        r"\n\n\1\n\n",
        body,
        flags=re.S,
    )

    def convert_table(m):
        rows = []
        for line in re.findall(r"<tr>(.*?)</tr>", m[0], flags=re.S):
            cells = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", line, flags=re.S)
            rows.append("| " + " | ".join(x.replace("|", "&#124;") for x in cells) + " |")
        rows.insert(1, "|" + "---|" * len(cells))
        return "\n\n" + "\n".join(rows) + "\n\n"

    body = re.sub(r"<table>.*?</table>", convert_table, body, flags=re.S)
    body = re.sub(r'<a href="([^"]+)">(.*?)</a>', r"[\2](\1)", body)
    body = body.replace(
        "Все графики и таблицы встроены в этот файл.",
        "Для чтения без интернета скачайте [автономный HTML](https://raw.githubusercontent.com/AnastasiayA26/CL-AT-Craftax/main/report.html) и откройте его в браузере.",
    )
    body = re.sub(r"\n{3,}", "\n\n", body.strip())
    title, rest = body.split("\n", 1)
    links = "[Обзор](README.md) · [Результаты по этапам](results/README.md) · [Веса и воспроизведение](ARTIFACTS.md) · [Скачать проект с HTML](https://github.com/AnastasiayA26/CL-AT-Craftax/archive/refs/heads/main.zip)"
    (ROOT / "REPORT.md").write_text(title + "\n\n" + links + "\n" + rest + "\n")
