"""Generate README tables and the epoch comparison."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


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
    _, stages, changes = tables
    update_table("README.md", "changes", changes)
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 610" width="1100" height="610">',
        '<title>Победы после 8 и 16 эпох предобучения</title>',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="Arial, sans-serif" fill="#162d44" font-size="21">',
    ]
    colors = ("#395bab", "#047966")
    for x, label in [(28, "Данные"), (165, "Ученик"), (300, "30 карт"), (708, "100 карт")]:
        svg.append(f'<text x="{x}" y="104" font-weight="bold">{label}</text>')
    for x, color, label in zip((28, 220), colors, ("8 эпох", "16 эпох")):
        svg.append(f'<rect x="{x}" y="27" width="32" height="18" rx="4" fill="{color}"/>')
        svg.append(f'<text x="{x+44}" y="44">{label}</text>')
    for i, (teacher, model, *scores) in enumerate(stages[1:]):
        y = 159 + 85*i
        if i % 2 == 0:
            svg.append(f'<rect y="{y-41}" width="1100" height="82" fill="#f3f6fa"/>')
        svg.append(f'<text x="28" y="{y+7}">{teacher}</text>')
        svg.append(f'<text x="165" y="{y+7}" font-weight="bold">{model}</text>')
        for j, score in enumerate(scores):
            x = 300 if j < 2 else 708
            cy = y - 14 + (j%2)*28
            color = colors[j%2]
            if score == "—":
                svg.append(f'<text x="{x}" y="{cy+6}" fill="#536579" font-size="18">Нет оценки</text>')
                continue
            wins_count, total = map(int, score.split("/"))
            width = round(280*wins_count/total)
            svg.append(f'<rect x="{x}" y="{cy-9}" width="280" height="18" rx="4" fill="#dfe6ef"/>')
            svg.append(f'<rect x="{x}" y="{cy-9}" width="{width}" height="18" rx="4" fill="{color}"/>')
            svg.append(f'<text x="{x+292}" y="{cy+7}" fill="{color}" font-size="19">{score}</text>')
    svg.append('<text x="28" y="582" font-size="19">Для GPT-2 на данных Qwen после 16 эпох отдельная игровая оценка отсутствует.</text>')
    svg.append("</g></svg>")
    (ROOT / "results/pretraining/epochs.svg").write_text("\n".join(svg) + "\n")
