"""Generate matching SVGs for the Markdown report and the standalone HTML."""

import json
from html import escape
from pathlib import Path
from statistics import mean

from trace_boundaries import example

ROOT = Path(__file__).resolve().parents[1]
INK = "#14363c"
MUTED = "#456069"
GREEN = "#007766"
BLUE = "#375f95"
RUST = "#a74b29"
LINE = "#d7e3e3"


def txt(x, y, value, size=17, color=INK, bold=False, align="start"):
    return (
        f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" '
        f'font-weight="{700 if bold else 400}" fill="{color}">{escape(str(value))}</text>'
    )


def box(x, y, w, h, color, radius=4):
    return f'<rect x="{x}" y="{y}" width="{w:.3f}" height="{h}" rx="{radius}" fill="{color}"/>'


def figure(path, title, desc, height, marks):
    content = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 {height}" width="900" height="{height}" role="img">',
        f"<title>{escape(title)}</title><desc>{escape(desc)}</desc>",
        box(0, 0, 900, height, "#f5f8f7", 12),
        '<g font-family="Arial, Helvetica, sans-serif">',
        txt(24, 36, title, 23, INK, True),
        *marks,
        "</g></svg>",
    ]
    svg = "\n".join(content)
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
    items = [txt(24, 63, "Один вход и один ответ   /   карта 30000   /   серия Qwen", 17, MUTED)]
    for x, label, col in [
        (24, "Словарь BPE", BLUE),
        (245, "Выбор модели", GREEN),
        (488, "Обязательные границы карты", RUST),
    ]:
        items.extend([box(x, 85, 12, 12, col, 2), txt(x + 20, 97, label, 16, MUTED)])
    for i, (name, fragment) in enumerate(samples):
        begin = text.index(fragment)
        end = begin + len(fragment)
        top = 135 + 144 * i
        items.extend([box(24, top - 20, 852, 1, LINE, 0), txt(24, top + 6, name, 18, INK, True)])
        for j, (key, label) in enumerate(
            [("gpt2-pre.pt", "GPT-2"), ("hnet-pre.pt", "H-Net"), ("hybrid-pre.pt", "Гибрид")]
        ):
            row = trace["models"][key]
            starts = set(row["starts"])
            forced = set(row["forced"])
            y = top + 35 + j * 33
            items.append(txt(24, y + 4, label, 17, MUTED))
            # Excerpt edges are not necessarily token boundaries. Only a genuine start gets a tick.
            pitch = 20 if len(fragment) < 35 else 19
            for pos in range(begin, end):
                left = 150 + (pos - begin) * pitch
                if pos in starts:
                    col = RUST if pos in forced else BLUE if j == 0 else GREEN
                    items.append(box(left - 1, y - 14, 2, 23, col, 1))
                ch = text[pos]
                if ch == " ":
                    items.append(f'<circle cx="{left + pitch / 2}" cy="{y - 2}" r="2" fill="#809499"/>')
                else:
                    items.append(txt(left + pitch / 2, y + 5, ch, 19, INK, False, "middle"))
    return figure(
        "results/qwen/token-boundaries.svg",
        "Где начинается новый токен или чанк",
        "Черта отмечает начало фрагмента, средняя точка обозначает пробел. На строке карты GPT-2 использует два токена. У H-Net и гибрида границы всех одиннадцати клеток заданы явно.",
        987,
        items,
    )


def lengths(data):
    items = [
        txt(
            24,
            63,
            "На один ход в 30 играх. Для GPT-2 считаю BPE-токены, для остальных моделей — чанки.",
            17,
            MUTED,
        )
    ]
    for x, label in [(240, "Вход"), (565, "Ответ")]:
        items.append(txt(x, 101, label, 17, INK, True))
    for group, top, title, models in [
        ("qwen", 136, "Qwen", ["GPT-2", "H-Net", "Hybrid"]),
        ("students", 286, "GPT-OSS", ["GPT-2", "Hybrid"]),
    ]:
        items.extend([box(24, top - 19, 852, 1, LINE, 0), txt(24, top + 5, title, 18, INK, True)])
        for j, name in enumerate(models):
            d = data[group][name][-2]
            y = top + 34 + 34 * j
            items.append(txt(24, y, "Гибрид" if name == "Hybrid" else name))
            for x, key, maxval in [(240, "input", 400), (565, "output", 70)]:
                col = "tokens" if name == "GPT-2" else "chunks"
                avg = d[key + "_" + col] / d["steps"]
                items.extend(
                    [
                        box(x, y - 13, 226, 14, "#dfe8e7"),
                        box(x, y - 13, 226 * avg / maxval, 14, BLUE if col == "tokens" else GREEN),
                        txt(x + 290, y, f"{avg:.1f}".replace(".", ","), 17, INK, True, "end"),
                    ]
                )
    items.append(
        txt(
            24,
            401,
            "Шкала входа 0–400 позиций, ответа 0–70. Байты и суммарные длины приведены в таблицах.",
            16,
            MUTED,
        )
    )
    return figure(
        "results/pretraining/tokens.svg",
        "Длина последовательности для центральной сети до PPO",
        "Раздельная шкала для входа и ответа. Показаны средние по игровым ходам в каждой серии.",
        425,
        items,
    )


def goals(data):
    rows = [("До PPO", "Hybrid"), ("PPO", "Hybrid + PPO"), ("PPO + ratio loss", "Hybrid + PPO + ratio")]
    marks = [
        txt(
            24,
            65,
            "Гибрид на демонстрациях GPT-OSS   /   100 отложенных карт   /   20 попыток на цель",
            17,
            MUTED,
        )
    ]
    for i, (label, key) in enumerate(rows):
        marks.append(txt(318 + i * 173, 110, label, 17, INK, True, "middle"))
    marks.append(txt(813, 110, "PPO − до", 16, MUTED, True, "middle"))
    for j, title in enumerate(["Верстак", "Деревянная кирка", "Камень", "Каменная кирка", "Железо"]):
        y = 146 + j * 49
        marks.append(txt(24, y + 6, title, 18))
        numbers = []
        for i, (_, key) in enumerate(rows):
            val, total, *_ = data["students"][key][-1]["goals"][j]
            assert total == 20
            numbers.append(val)
            x = 318 + i * 173
            ratio = val / total
            color = "#" + "".join(
                f"{round(a + (b - a) * ratio):02x}" for a, b in zip((236, 245, 243), (0, 100, 86))
            )
            marks.extend(
                [
                    box(x - 82, y - 21, 164, 42, color, 5),
                    txt(x, y + 7, val, 20, "#fff" if ratio >= 0.65 else "#08282e", True, "middle"),
                ]
            )
        delta = numbers[1] - numbers[0]
        marks.append(
            txt(
                813,
                y + 6,
                f"{delta:+d}" if delta else "0",
                19,
                GREEN if delta > 0 else RUST if delta < 0 else MUTED,
                True,
                "middle",
            )
        )
    marks.append(
        txt(
            24,
            393,
            "Чем темнее ячейка, тем больше побед. Справа — изменение после обычного PPO.",
            16,
            MUTED,
        )
    )
    return figure(
        "results/ppo/hybrid-goals.svg",
        "Где гибрид получил 22 дополнительные победы",
        "Разница после PPO по пяти целям равна 0, −1, +8, +9 и +6 побед.",
        418,
        marks,
    )


def panel(x, top, title, series, low, high, ticks, labels, split, selected=None):
    """Fixed domain within each panel, using update or epoch numbers on the x axis."""
    width, height = 324, 175
    count = len(series[0][0])

    def px(i):
        return x + width * i / (count - 1)

    def py(v):
        return top + height * (high - v) / (high - low)

    items = [txt(x - 36, top - 25, title, 18, INK, True)]
    for tick in ticks:
        yy = py(tick)
        items.extend(
            [
                box(x, yy, width, 1, LINE, 0),
                txt(x - 9, yy + 5, str(tick).replace(".", ","), 14, MUTED, False, "end"),
            ]
        )
    if split:
        items.append(
            f'<line x1="{px(split - 0.5)}" x2="{px(split - 0.5)}" y1="{top}" y2="{top + height}" stroke="#859b9e" stroke-dasharray="4 4"/>'
        )
    for num in labels:
        items.append(txt(px(num - 1), top + height + 23, num, 14, MUTED, False, "middle"))
    for idx, (values, color) in enumerate(series):
        assert len(values) == count
        coords = [(px(i), py(v)) for i, v in enumerate(values) if v is not None]
        assert all(low <= v <= high for v in values if v is not None)
        points = " ".join(f"{a:.2f},{b:.2f}" for a, b in coords)
        items.append(
            f'<polyline points="{points}" stroke="{color}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" fill="none"/>'
        )
        for i, v in enumerate(values):
            if v is None:
                continue
            if idx == 0:
                items.append(f'<circle cx="{px(i)}" cy="{py(v)}" r="3.3" fill="{color}"/>')
            else:
                items.append(box(px(i) - 3, py(v) - 3, 6, 6, color, 0))
            if idx == 1 and selected and i in selected:
                items.append(
                    f'<circle cx="{px(i)}" cy="{py(v)}" r="7" stroke="{color}" fill="none" stroke-width="2"/>'
                )
    return items


def records(path):
    return [json.loads(row) for row in (ROOT / path).read_text().splitlines()]


def losses():
    items = [
        txt(
            24,
            65,
            "Средняя ошибка предсказания ответа по эпохам. У каждой модели своя шкала.",
            17,
            MUTED,
        ),
        txt(24, 98, "●  Обучение", 17, BLUE, True),
        txt(207, 98, "■  Валидация", 17, GREEN, True),
        txt(420, 98, "Кольцо отмечает минимум на каждом этапе", 16, MUTED),
    ]
    for x, title, keys, limit, ticks in [
        (74, "GPT-2   /   ошибка на BPE-токен", ["gpt2_f", "gpt2_f_s2"], 1.2, [0, 0.3, 0.6, 0.9, 1.2]),
        (
            522,
            "Гибрид   /   ошибка на байт",
            ["hybrid_f_grid", "hybrid_f_s2"],
            0.4,
            [0, 0.1, 0.2, 0.3, 0.4],
        ),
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
                x,
                162,
                title,
                [(train, BLUE), (val, GREEN)],
                0,
                limit,
                ticks,
                [1, 4, 8, 12, 16],
                8,
                selected,
            )
        )
    items.append(
        txt(24, 401, "Эпохи 1–8 и 9–16. После восьмой эпохи я заново запустила оптимизатор.", 16, MUTED)
    )
    return figure(
        "results/pretraining/loss.svg",
        "Как менялась ошибка на данных GPT-OSS",
        "Обучение усреднено по записанным батчам, валидация измерена в конце эпохи. Лучшие веса второго этапа выбраны на 15-й и 16-й эпохах.",
        424,
        items,
    )


def ppo():
    runs = [
        (records(f"logs/ppo/compare_ppo_{name}/updates.jsonl"), color)
        for name, color in [("hybrid", GREEN), ("hybrid_ratio", RUST)]
    ]
    items = [
        txt(24, 65, "●  Обычный PPO", 17, GREEN, True),
        txt(262, 65, "■  PPO с ratio loss", 17, RUST, True),
        txt(541, 65, "14 обновлений по 16 384 шага", 17, MUTED),
    ]
    for x, title, key, low, high, ticks in [
        (74, "Доля объяснённой дисперсии критика", "ev", 0, 0.7, [0, 0.2, 0.4, 0.6]),
        (522, "Байт на чанк", "bpc", 3.15, 3.30, [3.15, 3.2, 3.25, 3.3]),
    ]:
        lines = [
            ([None if key == "bpc" and r["warmup"] else r[key] for r in log], col) for log, col in runs
        ]
        items.extend(panel(x, 132, title, lines, low, high, ticks, [1, 3, 6, 10, 14], 2))
    items.append(
        txt(
            24,
            369,
            "Первые два обновления обучали только критика. Размер чанков в них не измерялся.",
            16,
            MUTED,
        )
    )
    return figure(
        "results/ppo/diagnostics.svg",
        "Как менялись критик и сжатие у гибрида",
        "Сравнение двух вариантов PPO на данных GPT-OSS. Данные о сжатии доступны с третьего обновления.",
        393,
        items,
    )


def render(data):
    return {
        "boundaries": boundaries(data),
        "lengths": lengths(data),
        "heatmap": goals(data),
        "loss_curves": losses(),
        "ppo_curves": ppo(),
    }
