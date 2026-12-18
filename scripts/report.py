"""Render the offline report from the checked-in evidence. Standard library only."""

import json
from html import escape
from math import comb
from pathlib import Path
from string import Template

from goal_rates import goal_tables
from reward_analysis import reward_rows
from training_curves import main as build_training_curves
from report_figures import render
from report_views import flow, github_view, update_table, write_summary
from sampling import FILTERS, load_trials

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text())


def integer(n):
    return f"{n:,}".replace(",", " ")


def decimal(n, places=1):
    return f"{n:.{places}f}".replace(".", ",")


def rate(n, total):
    return f"{integer(n)}/{integer(total)} · {decimal(100 * n / total)}%" if total else "—"


def score(series):
    return rate(len(series["wins"]), series["n"])


def table(headers, rows):
    items = ['<div class="scroll"><table><thead><tr>']
    items.extend(f'<th scope="col">{escape(h)}</th>' for h in headers)
    items.append("</tr></thead><tbody>")
    for row in rows:
        assert len(row) == len(headers)
        items.append(f'<tr><th scope="row">{escape(str(row[0]))}</th>')
        items.extend(f"<td>{escape(str(x))}</td>" for x in row[1:])
        items.append("</tr>")
    items.append("</tbody></table></div>")
    return "".join(items)


def comparison(data):
    rows = []
    for label, series in data.items():
        rows.append([label, *map(score, series)])
    return table(["Модель", "Валидация · 200", "Тест · 30", "Отложенные · 100"], rows)


def achievement_table(achievements, series):
    return table(
        ["Достижение", *series],
        [
            [name, *[rate(d["achievements"][i], d["n"]) for d in series.values()]]
            for i, name in enumerate(achievements)
        ],
    )


def policy_name(name):
    if name.endswith("_ratio"):
        return "Гибрид + ratio loss"
    if "gpt2" in name:
        return "GPT-2"
    return "H-Net" if "hnet" in name else "Гибрид"


def training_name(name):
    if name == "hybrid_f_plain":
        return "Гибрид, свободные границы"
    if name == "hybrid_f_grid_pickaxe2":
        return "Гибрид, кирка ×2"
    stage = "II" if name.endswith("s2") else "I"
    return f"{policy_name(name)}, этап {stage}"


def prep_table(names):
    rows = []
    for name in names:
        info = read("results/pretraining/training.json")[name]
        log = (ROOT / f"logs/pretraining/{name}.jsonl").read_text().splitlines()
        val = [x["val"] for x in map(json.loads, log) if "val" in x]
        best = min(val, key=lambda x: x["resp_ce"])
        rows.append(
            [
                training_name(name),
                integer(info["params_total"]),
                integer(info["n_train"]),
                integer(info["bytes_seen"]),
                integer(info["updates"]),
                decimal(info["train_time_s"] / 3600, 2),
                best["epoch"] + 1,
                decimal(best["resp_ce"], 5),
            ]
        )
    return table(
        [
            "Модель",
            "Параметров",
            "Примеров",
            "Байты",
            "Обновления",
            "Часы",
            "Лучшая эпоха",
            "CE ответа",
        ],
        rows,
    )


def ppo_table():
    rows = []
    for name in ("compare_ppo_gpt2", "compare_ppo_hybrid", "compare_ppo_hybrid_ratio"):
        records = list(
            map(json.loads, (ROOT / f"logs/ppo/{name}/updates.jsonl").read_text().splitlines())
        )
        end = records[-1]
        assert len(records) == 14 and end["env_steps"] == 229376
        assert sum(x["upd_episodes"] for x in records) == len(read(f"logs/ppo/{name}/episodes.json"))
        rows.append(
            [
                policy_name(name),
                integer(end["episodes"]),
                integer(sum(x["minibatches"] for x in records)),
                decimal(end["time"] / 3600, 2),
                decimal(end["ev"], 3),
                decimal(end["bpc"], 3) if end["bpc"] else "—",
            ]
        )
    return table(
        ["Модель", "Завершено игр", "Обновления политики", "Часы", "EV критика", "Байт / чанк"], rows
    )


def paired_p(positive, negative):
    """Two-sided exact McNemar test, conditional on discordant pairs."""
    n = positive + negative
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(positive, negative) + 1)) / 2**n)


def validation_rows(studies):
    rows = [["Ученик", "8 эпох", "После двух этапов", "После PPO", "Δ от PPO"]]
    for label, base, first, final in [
        ("GPT-2", "GPT-2", "varf_gpt2_f", "GPT-2 + PPO"),
        ("Гибрид", "Hybrid", "varf_hybrid_f_grid", "Hybrid + PPO"),
        ("Гибрид с ratio loss", "Hybrid", "varf_hybrid_f_grid", "Hybrid + PPO + ratio"),
    ]:
        pre = studies["students"][base][0]
        post = studies["students"][final][0]
        start = studies["additional"][first]
        assert start["n"] == pre["n"] == post["n"] == 200
        change = len(post["wins"]) - len(pre["wins"])
        rows.append(
            [
                label,
                *[score(x) for x in (start, pre, post)],
                f"{change / 2:+.1f} п.п.".replace(".", ",", 1),
            ]
        )
    return rows


def compare_pairs(series):
    rows = []
    for a, b in [
        ("GPT-2", "GPT-2 + PPO"),
        ("Hybrid", "Hybrid + PPO"),
        ("Hybrid", "Hybrid + PPO + ratio"),
        ("Hybrid + PPO", "Hybrid + PPO + ratio"),
        ("GPT-2 + PPO", "Hybrid + PPO"),
    ]:
        first = set(series[a][2]["wins"])
        last = set(series[b][2]["wins"])
        prob = paired_p(len(last - first), len(first - last))
        rows.append(
            [
                a + " → " + b,
                len(last - first),
                len(first - last),
                len(first & last),
                100 - len(first | last),
                f"{len(last) - len(first):+d}",
                decimal(prob, 6 if prob < 0.001 else 3),
            ]
        )
    return table(
        ["Переход", "Новые победы", "Потери", "Обе выиграли", "Обе проиграли", "Δ, п.п.", "p"],
        rows,
    )


def sequence_table(students):
    rows = []
    for name, series in students.items():
        d = series[-2]

        def avg(k, record=d):
            return decimal(record[k] / record["steps"]) if record.get(k) else "—"

        rows.append(
            [
                name,
                integer(d["steps"]),
                avg("input_tokens"),
                avg("output_tokens"),
                avg("input_chunks"),
                avg("output_chunks"),
                integer(d["input_tokens"]),
                integer(d["output_tokens"]),
            ]
        )
    return table(
        [
            "Модель",
            "Ходов",
            "Вход / ход",
            "Выход / ход",
            "Чанки входа",
            "Чанки выхода",
            "Всего вход",
            "Всего выход",
        ],
        rows,
    )


def alignment(students):
    rows = []
    for name, series in students.items():
        a, b = series[-2:]

        def total(k, first=a, second=b):
            return first.get(k, 0) + second.get(k, 0)

        rows.append(
            [
                name,
                rate(total("valid"), total("steps")),
                rate(total("explained"), total("valid")),
                rate(total("checkable"), 130),
                rate(total("grounded"), total("checkable")),
            ]
        )
    return table(
        [
            "Модель",
            "Формат",
            "Лексическое совпадение",
            "Проверяемый первый ход",
            "Без найденного противоречия",
        ],
        rows,
    )


def main():
    data = read("results/metrics.json")
    studies = {k: v for k, v in data["students"].items() if k != "H-Net"}
    teachers = data["teachers"]
    extra = data["additional"]
    goals = ["Верстак", "Деревянная кирка", "Камень", "Каменная кирка", "Железо"]
    zs = teachers["zero_shot_v2_gptoss20b_low"]
    collected = teachers["dataset_gptoss"]
    achievements = data["achievements"]
    fields = render(data)
    build_training_curves()
    for key, name, alt in [
        ("pre_qwen", "pretraining/qwen", "Предобучение учеников Qwen"),
        ("rl_qwen", "ppo/qwen", "Награда, ошибки и энтропия учеников Qwen"),
        ("rl_oss", "ppo/gpt-oss", "Награда, ошибки и энтропия учеников GPT-OSS"),
    ]:
        path = f"results/curves/{name}.svg"
        svg = (ROOT / path).read_text().strip()
        fields[key] = f'<figure data-file="{path}" data-alt="{alt}" class="plot">{svg}</figure>'
    headers = ["Цикл", "Завершённые игры", "Верстак или деревянная кирка", "Победы", "Подцели", "Ошибки формата", "Сумма", "За ход"]
    fields["rewards_oss"] = table(headers, reward_rows("compare_ppo_hybrid", {1, 2, 6, 14}))
    fields["rewards_qwen"] = table(headers, reward_rows("ppo5_hybrid", {1, 4, 10, 22, 24}))
    fields.update(goal_tables(data, goals, table))
    counts = [
        read(f"results/collection/{name}_filter.json")["kept_train"] for name in ("gptoss", "qwen")
    ]
    tables = flow(data, counts)
    for key, rows in zip(("overview", "stages", "deltas"), tables):
        fields[key] = table(rows[0], rows[1:])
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
    validation = validation_rows(data)
    update_table("README.md", "validation", validation)
    fields["validation"] = table(validation[0], validation[1:])
    early = {"GPT-2": data["qwen"]["GPT-2"], **data["qwen_early"]}
    fields["q_start"] = table(
        ["Ученик", "Параметров", "Обновлений", "30 карт", "100 карт", "Каменная кирка", "Железо"],
        [
            [
                label,
                integer(info["params_total"]),
                integer(info["updates"]),
                score(small),
                score(large),
                *[f"{g[0]}/{g[1]}" for g in large["goals"][-2:]],
            ]
            for label, key, run in [
                ("GPT-2", "GPT-2", "gpt2_v2"),
                ("H-Net", "H-Net", "hnet_v2"),
                ("Гибрид", "Hybrid", "hybrid_v2"),
            ]
            for small, large in [early[key]]
            for info in [read("results/pretraining/training.json")[run]]
        ],
    )
    fields["scores"] = comparison(studies)
    fields["paired"] = compare_pairs(studies)
    fields["teachers"] = table(
        ["Учитель", "Промпт", "Успех", "Смерть", "Лимит", "Формат", "Стол с 1 ед. дерева"],
        [
            [
                label,
                version,
                score(d),
                d["stops"]["death"],
                d["stops"]["step_limit"],
                rate(d["valid"], d["steps"]),
                f"{d['one_wood']}/{d['tables']}",
            ]
            for label, version, d in [
                ("Qwen3-8B", "v1", teachers["zero_shot"]),
                ("GPT-OSS-20B", "v1", teachers["zero_shot_gptoss20b_low"]),
                ("GPT-OSS-20B", "v2", zs),
                ("Qwen3-8B", "v2", teachers["zero_shot_v2_qwen3_8b"]),
            ]
        ],
    )
    datasets = [("Qwen с планом", teachers["dataset"]), ("GPT-OSS", collected)]
    fields["map"] = escape("\n".join(data["example"]["input"].splitlines()[4:13]))
    fields["dataset_stats"] = table(
        ["Учитель", "Успех", "Смерть", "Лимит", "Медиана ходов", "Повтор запроса", "Формат"],
        [
            [
                label,
                score(r),
                r["stops"]["death"],
                r["stops"]["step_limit"],
                integer(int(r["median"])),
                integer(r["retried"]),
                f"{integer(r['valid'])}/{integer(r['steps'])} · {decimal(100 * r['valid'] / r['steps'], 2)}%",
            ]
            for label, r in datasets
        ],
    )
    fields["quality"] = table(
        [
            "Учитель",
            "Размер выборки",
            "Формат",
            "Можно сверить с картой",
            "Без противоречий",
            "Связь с действием по словам",
        ],
        [
            [
                label,
                r["sample"],
                rate(r["sample_valid"], r["sample"]),
                rate(r["checkable"], r["sample_valid"]),
                rate(r["grounded"], r["checkable"]),
                rate(r["explained"], r["sample_valid"]),
            ]
            for label, r in datasets
        ],
    )

    q = data["qwen"]
    fields["qheld"] = achievement_table(achievements, {k: s[-1] for k, s in q.items()})
    fields["qtokens"] = sequence_table(q)
    fields["qalignment"] = alignment(q)
    fields["qexamples"] = "".join(
        f"<h4>{escape(k)}</h4><pre>{escape(v[0]['example'])}</pre>" for k, v in q.items()
    )
    fields["first_input"] = escape(data["example"]["input"])
    fields["planner"] = escape(data["planner"]["navigator_note"])
    fields["planner_answer"] = escape(data["planner"]["raw_response"])
    fields["qppo"] = table(
        ["Модель", "Обновления", "Шаги среды", "Завершено игр", "Часы"],
        [
            [
                policy_name(name),
                last["update"],
                integer(last["env_steps"]),
                last["episodes"],
                decimal(last["time"] / 3600, 2),
            ]
            for name in ("ppo5_gpt2", "ppo5_hnet", "ppo5_hybrid", "ppo5_hybrid_ratio")
            for last in [
                json.loads((ROOT / f"logs/ppo/{name}/updates.jsonl").read_text().splitlines()[-1])
            ]
        ],
    )
    fields["zero_goals"] = table(
        ["Учитель", *goals, "Итого"],
        [
            [title, *[f"{row[0]}/6" for row in teachers[key]["goals"]], score(teachers[key])]
            for title, key in [
                ("Qwen · v1", "zero_shot"),
                ("GPT-OSS · v1", "zero_shot_gptoss20b_low"),
                ("GPT-OSS · v2", "zero_shot_v2_gptoss20b_low"),
                ("Qwen · v2", "zero_shot_v2_qwen3_8b"),
            ]
        ],
    )
    fields["collection_goals"] = table(
        ["Цель", "Qwen + планировщик", "Ходов в среднем", "GPT-OSS", "Ходов в среднем"],
        [
            [goal, rate(*a[:2]), decimal(a[2]), rate(*b[:2]), decimal(b[2])]
            for goal, a, b in zip(goals, teachers["dataset"]["goals"], collected["goals"])
        ],
    )
    fields["milestones"] = table(
        ["Достижение", "Qwen · 30", "Qwen + план · 1 000", "GPT-OSS v2 · 30", "GPT-OSS · 1 000"],
        [
            [
                name,
                *[
                    rate(r["achievements"][achievements.index(key)], r["n"])
                    for r in (teachers["zero_shot"], teachers["dataset"], zs, collected)
                ],
            ]
            for name, key in zip(
                ["Древесина", *goals],
                [
                    "COLLECT_WOOD",
                    "PLACE_TABLE",
                    "MAKE_WOOD_PICKAXE",
                    "COLLECT_STONE",
                    "MAKE_STONE_PICKAXE",
                    "COLLECT_IRON",
                ],
            )
        ],
    )
    for key, group, i in [
        ("qgoal", q, -1),
        ("qsmall", q, -2),
        ("by_goal", studies, -1),
        ("small", studies, -2),
        ("val_goals", studies, 0),
    ]:
        fields[key] = table(
            ["Ученик", *goals, "Всего", "Смерть", "Лимит"],
            [
                [
                    name,
                    *[f"{row[0]}/{row[1]}" for row in run["goals"]],
                    score(run),
                    run["stops"].get("death", 0),
                    run["stops"].get("step_limit", 0),
                ]
                for name, series in group.items()
                for run in [series[i]]
            ],
        )
    fields["teacher_ach"] = achievement_table(
        achievements,
        {
            "GPT-OSS v2 · 30": zs,
            "Сбор · 1 000": collected,
            "GPT-OSS v1 · 30": teachers["zero_shot_gptoss20b_low"],
            "Qwen v1 · 30": teachers["zero_shot"],
            "Qwen v2 · 30": teachers["zero_shot_v2_qwen3_8b"],
            "Qwen с подсказкой · 1 000": teachers["dataset"],
        },
    )
    fields["student_ach"] = achievement_table(achievements, {k: s[1] for k, s in studies.items()})
    fields["heldout_ach"] = achievement_table(achievements, {k: s[2] for k, s in studies.items()})
    fields["qwen_ach"] = achievement_table(achievements, {k: s[0] for k, s in data["qwen"].items()})
    fields["train"] = prep_table(
        [
            "gpt2_f",
            "hybrid_f_plain",
            "hybrid_f_grid",
            "gpt2_f_s2",
            "hybrid_f_s2",
            "hybrid_f_grid_pickaxe2",
        ]
    )
    fields["qtrain"] = prep_table(["gpt2_v2", "hnet_v2", "hnet_v2s2", "hybrid_v2", "hybrid_v2s2"])
    fields["tokens"] = sequence_table(studies)
    fields["alignment"] = alignment(studies)
    fields["ppo"] = ppo_table()
    fields["examples"] = "".join(
        f"<h4>{escape(k)}</h4><pre>{escape(s[1]['example'])}</pre>" for k, s in studies.items()
    )
    fields["qwen"] = table(
        ["Модель", "30 карт", "100 карт"], [[k, *map(score, v)] for k, v in data["qwen"].items()]
    )
    trials = load_trials()
    headings = ["Выборка GPT-2", "Примеров", "Эпох", "Побед на валидации"]
    comparisons = []
    for key, label in FILTERS.items():
        row = trials["varg_" + key]
        comparisons.append(
            [
                label,
                integer(int(row["train_rows"])),
                row["epochs"],
                rate(int(row["wins"]), int(row["games"])),
            ]
        )
    update_table("results/sampling/README.md", "filters", [headings, *comparisons])
    update_table(
        "results/README.md",
        "sweep",
        [
            ["Что меняла у GPT-2", "Валидация · 200", "Оценка"],
            *[
                [title, score(extra[key]), f"`{key}`"]
                for key, title in [
                    ("var9_base", "KL 0,05, LR 0,00002, прогрев 2"),
                    ("var9_top2", "Обновлять только два верхних блока и финальную нормализацию"),
                    ("var9_warm0", "Без прогрева критика"),
                    ("var9_lr5", "LR 0,00005"),
                    ("var9_nokl", "Без KL-штрафа, LR 0,00002, прогрев 2"),
                    ("var10_hard", "Без KL, чаще сложные цели"),
                    ("var10_act", "Без KL, PPO по токенам действия"),
                    ("var10_hardact", "Сложные цели и PPO по действию"),
                    ("var10_hardact_dp", "То же и штраф 0,5 за смерть"),
                    ("var10_hardact_lr", "Сложные цели и PPO по действию, LR 0,0001"),
                ]
            ],
        ],
    )
    fields["errors"] = "".join(
        f"<details><summary>Карта {r['seed']}, ход {r['t'] + 1}</summary>"
        f"<pre>{escape(r['input'])}</pre><pre>{escape(r['response'])}</pre></details>"
        for r in read("results/collection/error_examples.json")
        if r["seed"] in (20569, 20534, 20274)
    )
    fields["prompt"] = escape((ROOT / "results/zero_shot/prompt.txt").read_text())
    output = Template((ROOT / "scripts/report_template.html").read_text()).substitute(fields)
    github_view("\n".join(line.rstrip() for line in output.splitlines()))
    (ROOT / "report.html").write_text("\n".join(line.rstrip() for line in output.splitlines()) + "\n")


if __name__ == "__main__":
    main()
