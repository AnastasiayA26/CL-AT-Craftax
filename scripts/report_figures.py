"""Generate the same standalone SVGs for GitHub and the offline HTML report."""

import json
from html import escape
from pathlib import Path
from statistics import mean

from trace_boundaries import example

ROOT = Path(__file__).resolve().parents[1]
INK = "#151416"
MUTED = "#535155"
RED = "#ed3034"
WINE = "#841b24"
GRID = "#a3a1a3"
RULE = "#d9d7da"
WIDTH = 900


def txt(x, y, value, size=17, color=INK, bold=False, align="start"):
    return (
        f'<text x="{x:g}" y="{y:g}" text-anchor="{align}" font-size="{size}" '
        f'font-weight="{700 if bold else 400}" fill="{color}">{escape(str(value))}</text>'
    )


def center(y, label, size=16, color=MUTED, bold=False):
    return txt(WIDTH / 2, y, label, size, color, bold, "middle")


def box(x, y, w, h, color):
    return f'<rect x="{x:g}" y="{y:g}" width="{w:.3f}" height="{h:g}" fill="{color}"/>'


def line(x1, y1, x2, y2, color=INK, width=1.3, dash=""):
    pattern = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" '
        f'stroke="{color}" stroke-width="{width}"{pattern}/>'
    )


def figure(path, title, desc, height, marks, *, heading=True):
    content = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" height="{height}" role="img">',
        f"<title>{escape(title)}</title><desc>{escape(desc)}</desc>",
        box(0, 0, WIDTH, height, "#fff"),
        '<g font-family="DejaVu Sans Mono, Menlo, Liberation Mono, Consolas, monospace">',
    ]
    if heading:
        content.append(center(38, title, 22, INK, True))
    svg = "\n".join([*content, *marks, "</g></svg>"])
    (ROOT / path).write_text(svg + "\n")
    return f'<figure data-file="{path}" data-alt="{escape(title)}" class="plot">{svg}</figure>'


def boundaries(data):
    trace = json.loads((ROOT / "results/qwen/boundaries.json").read_text())
    text = "".join(example(data))
    samples = [
        ("Инструкция", "Goal: Place a crafting table."),
        ("Карта", ".....@...._"),
        ("Инвентарь", "wood 0, stone 0, coal 0, iron 0"),
        ("Состояние", "Health 9, food 9, drink 9, energy 9"),
        ("Рассуждение", "The nearest tree is 1 step north"),
        ("Действие", "<action>UP</action>"),
    ]
    items = [center(68, "Серия Qwen  ·  Карта 30000  ·  Точки между словами обозначают пробелы", 15)]
    for x, label, col in [
        (85, "Словарь BPE", MUTED),
        (288, "Выбор модели", RED),
        (486, "Заданные границы клеток", WINE),
    ]:
        items.extend([line(x, 89, x, 107, col, 3), txt(x + 12, 104, label, 16)])
    for i, (name, fragment) in enumerate(samples):
        begin = text.index(fragment)
        end = begin + len(fragment)
        top = 143 + 144 * i
        items.extend([line(26, top - 20, 874, top - 20, RULE, 1), txt(26, top + 6, name, 18, INK, True)])
        for j, (key, label) in enumerate(
            [("gpt2-pre.pt", "GPT-2"), ("hnet-pre.pt", "H-Net"), ("hybrid-pre.pt", "Гибрид")]
        ):
            row = trace["models"][key]
            starts = set(row["starts"])
            forced = set(row["forced"])
            y = top + 35 + j * 33
            items.append(txt(26, y + 4, label, 16, MUTED))
            # Excerpt edges are not necessarily token boundaries.
            pitch = 20
            for pos in range(begin, end):
                left = 150 + (pos - begin) * pitch
                if pos in starts:
                    col = WINE if pos in forced else MUTED if j == 0 else RED
                    items.append(line(left, y - 14, left, y + 9, col, 2.3))
                ch = text[pos]
                if ch == " ":
                    items.append(f'<circle cx="{left + pitch / 2}" cy="{y - 2}" r="2" fill="#969296"/>')
                else:
                    items.append(txt(left + pitch / 2, y + 5, ch, 19, INK, False, "middle"))
    return figure(
        "results/qwen/token-boundaries.svg",
        "Границы токенов и чанков на одном игровом ходу",
        "Черта отмечает начало фрагмента, средняя точка обозначает пробел. На строке карты GPT-2 использует два токена. У H-Net и гибрида границы всех одиннадцати клеток заданы явно.",
        993,
        items,
    )


def bar_axis(x, top, bottom, width, ticks, unit=""):
    marks = []
    for value in ticks:
        pos = x + value * width / ticks[-1]
        marks.append(line(pos, top, pos, bottom, GRID if value else INK, 1, "5 4" if value else ""))
        marks.append(txt(pos, bottom + 22, f"{value}{unit}", 14, INK, False, "middle"))
    marks.append(line(x, bottom, x + width, bottom))
    return marks


def lengths(data):
    items = [center(67, "Среднее за ход до PPO на 30 картах. У входа и ответа разные шкалы.", 15)]
    scales = [
        (205, "Вход", "input", [0, 100, 200, 300, 400]),
        (561, "Ответ", "output", [0, 20, 40, 60, 80]),
    ]
    width = 250
    for x, label, _, ticks in scales:
        items.append(txt(x + width / 2, 107, label, 18, INK, True, "middle"))
        items.extend(bar_axis(x, 124, 392, width, ticks))
    for group, top, title, models in [
        ("qwen", 151, "Qwen", ["GPT-2", "H-Net", "Hybrid"]),
        ("students", 312, "GPT-OSS", ["GPT-2", "Hybrid"]),
    ]:
        items.append(txt(23, top + 5, title, 16, INK, True))
        for j, name in enumerate(models):
            d = data[group][name][-2]
            y = top + 48 * j
            items.append(txt(184, y + 5, "Гибрид" if name == "Hybrid" else name, 16, INK, False, "end"))
            for x, _, key, ticks in scales:
                col = "tokens" if name == "GPT-2" else "chunks"
                avg = d[key + "_" + col] / d["steps"]
                assert 0 <= avg <= ticks[-1]
                items.extend(
                    [
                        box(x, y - 9, width * avg / ticks[-1], 18, RED if col == "tokens" else WINE),
                        txt(x + width + 60, y + 5, f"{avg:.1f}".replace(".", ","), 16, INK, True, "end"),
                    ]
                )
    items.append(line(23, 279, 874, 279, RULE, 1))
    for x, label, color in [(200, "BPE-токены GPT-2", RED), (462, "Чанки H-Net и гибрида", WINE)]:
        items.extend([line(x, 454, x + 32, 454, color, 8), txt(x + 43, 459, label, 16)])
    return figure(
        "results/pretraining/tokens.svg",
        "Сколько позиций обрабатывала центральная сеть",
        "Раздельная шкала для входа и ответа. Показаны средние по игровым ходам в каждой серии.",
        485,
        items,
    )


def goals(data):
    rows = [("До PPO", "Hybrid"), ("PPO", "Hybrid + PPO"), ("PPO + ratio loss", "Hybrid + PPO + ratio")]
    marks = [center(69, "Гибрид на данных GPT-OSS  ·  100 отложенных карт  ·  20 попыток на цель", 15)]
    for i, (label, _) in enumerate(rows):
        marks.append(txt(302 + i * 178, 116, label, 16, INK, True, "middle"))
    marks.append(txt(817, 116, "Прирост", 16, INK, True, "middle"))
    for j, title in enumerate(["Верстак", "Деревянная кирка", "Камень", "Каменная кирка", "Железо"]):
        y = 154 + j * 53
        marks.append(txt(24, y + 6, title, 17))
        numbers = []
        for i, (_, key) in enumerate(rows):
            val, total, *_ = data["students"][key][-1]["goals"][j]
            assert total == 20
            numbers.append(val)
            x = 302 + i * 178
            ratio = val / total
            color = "#" + "".join(
                f"{round(a + (b - a) * ratio):02x}" for a, b in zip((255, 245, 244), (123, 13, 30))
            )
            marks.extend(
                [
                    box(x - 86, y - 24, 172, 47, color),
                    txt(x, y + 7, val, 20, "#fff" if ratio >= 0.6 else "#11070a", True, "middle"),
                ]
            )
        delta = numbers[1] - numbers[0]
        marks.append(txt(817, y + 6, f"{delta:+d}" if delta else "0", 19, INK, True, "middle"))
    marks.append(
        center(426, "В ячейках указано число побед. Справа показан прирост после обычного PPO.", 15)
    )
    return figure(
        "results/ppo/hybrid-goals.svg",
        "Какие задания дали гибриду 22 дополнительные победы",
        "Разница после PPO по пяти целям равна 0, −1, +8, +9 и +6 побед.",
        449,
        marks,
    )


def comparison(students):
    rows = [
        ("GPT-2", "GPT-2", "GPT-2 + PPO"),
        ("Гибрид", "Hybrid", "Hybrid + PPO"),
        ("Гибрид с ratio loss", "Hybrid", "Hybrid + PPO + ratio"),
    ]
    x, width = 231, 478
    items = [
        center(68, "Демонстрации GPT-OSS  ·  Доля выполненных заданий на 100 отложенных картах", 15)
    ]
    for left, label, color in [(316, "До PPO", RED), (471, "После PPO", WINE)]:
        items.extend([line(left, 101, left + 35, 101, color, 8), txt(left + 47, 106, label, 16)])
    items.extend(bar_axis(x, 129, 376, width, [0, 20, 40, 60, 80, 100], "%"))
    for i, (name, before, after) in enumerate(rows):
        y = 169 + i * 83
        items.append(txt(22, y + 5, name, 16, INK, True))
        values = []
        for key, dy, color in [(before, -12, RED), (after, 12, WINE)]:
            run = students[key][-1]
            assert run["n"] == 100
            value = len(run["wins"])
            values.append(value)
            items.extend(
                [
                    box(x, y + dy - 9, width, 18, "#efedef"),
                    box(x, y + dy - 9, width * value / 100, 18, color),
                    txt(x + width + 55, y + dy + 6, f"{value}%", 16, INK, False, "end"),
                ]
            )
        items.append(txt(877, y + 6, f"{values[1] - values[0]:+d} п.п.", 17, INK, True, "end"))
    return figure(
        "results/ppo/comparison.svg",
        "Результаты до и после PPO",
        "Успех GPT-2 и двух вариантов гибрида на одних и тех же 100 картах. Справа указана разница в процентных пунктах.",
        425,
        items,
    )


def badge_chart(names, zero, corpus, path, title, note):
    assert (zero["n"], corpus["n"]) == (30, 1000)
    items = [
        center(68, note, 15),
        txt(20, 109, "Достижение", 16, INK, True),
        txt(379, 109, "Получено / пропущено", 15, INK, True, "middle"),
        txt(623, 109, "Zero-shot", 16, INK, True, "middle"),
        txt(805, 109, "Сбор", 16, INK, True, "middle"),
        line(20, 124, 880, 124, INK),
    ]
    ordered = sorted(
        zip(names, zero["achievements"], corpus["achievements"], strict=True),
        key=lambda row: (-row[1], -row[2]),
    )
    for i, (name, z, c) in enumerate(ordered):
        y = 151 + i * 30
        if i and i % 5 == 0:
            items.append(line(20, y - 20, 880, y - 20, RULE, 1, "4 4"))
        items.extend(
            [
                txt(20, y, name, 14),
                box(232, y - 13, 294, 14, "#e5e3e5"),
                box(232, y - 13, 294 * z / 30, 14, RED),
                txt(694, y, f"{z}/30 · {100 * z / 30:.1f}%".replace(".", ","), 15, INK, False, "end"),
                txt(880, y, f"{c}/1000 · {c / 10:.1f}%".replace(".", ","), 15, INK, False, "end"),
            ]
        )
    return figure(
        path,
        title,
        "Для каждого из 67 достижений показана доля игр с ним и без него на 30 картах. Справа приведены частоты при сборе 1 000 игр.",
        155 + 30 * len(names),
        items,
    )


def panel(top, title, series, ticks, xlabel, ylabel, split, *, selected=(), legend_left=False):
    """Use one full-width axis per metric. Preserve the observed x positions, including warm-up."""
    x, width, height = 98, 764, 302
    bottom = top + height
    count = len(series[0][1])
    low, high = ticks[0], ticks[-1]

    def px(i):
        return x + width * i / (count - 1)

    def py(v):
        return top + height * (high - v) / (high - low)

    items = [
        center(top - 26, title, 21, INK, True),
        txt(x + width / 2, bottom + 56, xlabel, 16, INK, True, "middle"),
        f'<g transform="translate(24 {top + height / 2}) rotate(-90)">'
        + txt(0, 0, ylabel, 16, INK, True, "middle")
        + "</g>",
    ]
    for tick in ticks:
        yy = py(tick)
        if tick != low:
            items.append(line(x, yy, x + width, yy, GRID, 1, "5 4"))
        label = f"{tick:.2f}" if high - low < 0.1 else str(tick)
        items.append(txt(x - 10, yy + 5, label.replace(".", ","), 15, INK, False, "end"))
    for i in range(count):
        if i:
            items.append(line(px(i), top, px(i), bottom, GRID, 1, "5 4"))
        items.append(txt(px(i), bottom + 23, i + 1, 15, INK, False, "middle"))
    items.append(line(px(split - 0.5), top, px(split - 0.5), bottom, MUTED, 1.8, "9 4 2 4"))

    # Draw both translucent areas first so neither fill obscures the other line.
    curves = []
    for _, values, color in series:
        assert len(values) == count
        first = next(i for i, v in enumerate(values) if v is not None)
        assert all(low <= v <= high for v in values[first:])
        points = " ".join(f"{px(i):.2f},{py(values[i]):.2f}" for i in range(first, count))
        items.append(
            f'<polygon points="{px(first):.2f},{bottom} {points} {px(count - 1):.2f},{bottom}" '
            f'fill="{color}" fill-opacity="{0.18 if low == 0 else 0.09}"/>'
        )
        curves.append(
            f'<polyline points="{points}" stroke="{color}" stroke-width="2.1" stroke-linejoin="round" fill="none"/>'
        )
    items.extend(curves)
    for i in selected:
        _, values, color = series[1]
        items.append(
            f'<circle cx="{px(i):.2f}" cy="{py(values[i]):.2f}" r="5" stroke="{color}" fill="white" stroke-width="2.2"/>'
        )
    items.extend([line(x, top, x, bottom), line(x, bottom, x + width, bottom)])

    legend_width = 61 + 9.2 * max(len(label) for label, _, _ in series)
    left = x + 12 if legend_left else x + width - legend_width - 12
    items.append(
        f'<rect x="{left}" y="{top + 11}" width="{legend_width}" height="56" rx="3" '
        'fill="white" fill-opacity="0.94" stroke="#525054" stroke-width="1.2"/>'
    )
    for i, (label, _, color) in enumerate(series):
        y = top + 28 + i * 22
        items.extend([line(left + 10, y, left + 40, y, color, 2.2), txt(left + 49, y + 5, label, 15)])
    return items


def records(path):
    return [json.loads(row) for row in (ROOT / path).read_text().splitlines()]


def losses():
    items = []
    for top, model, unit, keys, ticks in [
        (66, "GPT-2", "BPE-токен", ["gpt2_f", "gpt2_f_s2"], [0, 0.2, 0.4, 0.6, 0.8, 1, 1.2]),
        (512, "Гибрид", "байт", ["hybrid_f_grid", "hybrid_f_s2"], [0, 0.1, 0.2, 0.3, 0.4]),
    ]:
        train, val, selected = [], [], []
        for key in keys:
            log = records(f"logs/pretraining/{key}.jsonl")
            train.extend(
                mean(r["resp_ce"] for r in log if r.get("epoch") == epoch) for epoch in range(8)
            )
            values = [r["val"]["resp_ce"] for r in log if "val" in r]
            selected.append(len(val) + values.index(min(values)))
            val.extend(values)
        items.extend(
            panel(
                top,
                f"{model} · Предобучение на данных GPT-OSS",
                [("Обучение", train, RED), ("Валидация", val, WINE)],
                ticks,
                "Эпоха",
                f"Ошибка на {unit}",
                8,
                selected=selected,
            )
        )
    items.extend(
        [
            center(910, "После 8-й эпохи я перезапустила оптимизатор. Линия отмечает смену этапа.", 15),
            center(933, "Кружки показывают, на какой эпохе ошибка на валидации была минимальной.", 15),
        ]
    )
    return figure(
        "results/pretraining/loss.svg",
        "Ошибка GPT-2 и гибрида при предобучении на данных GPT-OSS",
        "Обучение усреднено по записанным батчам, валидация измерена в конце эпохи. Лучшие веса второго этапа выбраны на 15-й и 16-й эпохах.",
        958,
        items,
        heading=False,
    )


def ppo():
    runs = [
        (label, records(f"logs/ppo/compare_ppo_{name}/updates.jsonl"), color)
        for label, name, color in [
            ("Обычный PPO", "hybrid", RED),
            ("PPO с ratio loss", "hybrid_ratio", WINE),
        ]
    ]
    items = []
    for top, title, key, unit, ticks in [
        (
            66,
            "Гибрид · Качество прогноза критика",
            "ev",
            "Объяснённая дисперсия",
            [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
        ),
        (
            512,
            "Гибрид · Средний размер чанка",
            "bpc",
            "Байт на чанк",
            [3.17, 3.18, 3.19, 3.20, 3.21, 3.22, 3.23, 3.24, 3.25],
        ),
    ]:
        series = [
            (label, [None if key == "bpc" and r["warmup"] else r[key] for r in log], color)
            for label, log, color in runs
        ]
        items.extend(
            panel(
                top,
                title,
                series,
                ticks,
                "Обновление PPO (16 384 шага)",
                unit,
                2,
                legend_left=key == "ev",
            )
        )
    items.extend(
        [
            center(
                910, "Размер чанка измерялся с третьего обновления. До этого обучался только критик.", 15
            ),
            center(
                933,
                "Для размера чанка я увеличила шкалу, чтобы показать разницу в сотых долях байта.",
                15,
            ),
        ]
    )
    return figure(
        "results/ppo/diagnostics.svg",
        "Критик и сжатие у гибрида во время PPO",
        "Сравнение двух вариантов PPO на данных GPT-OSS. Данные о сжатии доступны с третьего обновления. Каждое обновление охватывает 16 384 шага. На нижнем графике шкала от 3,17 до 3,25 байта.",
        958,
        items,
        heading=False,
    )


def render(data):
    t = data["teachers"]
    return {
        "boundaries": boundaries(data),
        "lengths": lengths(data),
        "heatmap": goals(data),
        "loss_curves": losses(),
        "ppo_curves": ppo(),
        "chart": comparison(data["students"]),
        "achievement_chart": badge_chart(
            data["achievements"],
            t["zero_shot_v2_gptoss20b_low"],
            t["dataset_gptoss"],
            "results/zero_shot/achievements.svg",
            "GPT-OSS-20B · Достижения в Craftax",
            "Уточнённый промпт  ·  30 игр в zero-shot и 1 000 игр при сборе без подсказок",
        ),
        "qchart": badge_chart(
            data["achievements"],
            t["zero_shot"],
            t["dataset"],
            "results/zero_shot/qwen.svg",
            "Qwen3-8B · Достижения в Craftax",
            "30 игр с исходным промптом и 1 000 игр с подсказкой планировщика при сборе",
        ),
    }
