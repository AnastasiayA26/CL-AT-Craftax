# Данные, веса и воспроизведение экспериментов

[Краткое руководство](README.md) · [Отчёт](report.html) · [Сводка метрик](results/metrics.json) · [Контрольные суммы](results/release.json)

## Демонстрации

[Датасет на Hugging Face](https://huggingface.co/datasets/fansic04/craftax-cl-at/tree/main) содержит две версии одного задания. Каждая охватывает 1 000 эпизодов на одних и тех же картах. Сохраняются и неудачные попытки. В архиве один файл JSON в gzip на эпизод. Путь указан в CSV.

| Серия | Эпизоды | Разбиение | Настройки сбора | Выборка из 200 ходов |
|---|---|---|---|---|
| Основная, GPT-OSS-20B без подсказки | [gptoss.zip](https://huggingface.co/datasets/fansic04/craftax-cl-at/blob/main/gptoss.zip) | [800 / 100 / 100](results/dataset_gptoss_split.csv) | [Протокол](runs/dataset_gptoss/config.json) | [Выборка](results/dataset_gptoss_sample.json) |
| Дополнительная, Qwen3-8B с планировщиком | [qwen.zip](https://huggingface.co/datasets/fansic04/craftax-cl-at/blob/main/qwen.zip) | [800 / 100 / 100](results/dataset_split.csv) | [Протокол](runs/dataset/config.json) | [Выборка](results/dataset_sample.json) |

Файлы с входами и целями для обучения можно восстановить через `prepare` и `prepare-qwen`. Контрольные количества строк приведены для [GPT-OSS](data_f/stats.json) и [Qwen](data_v2/stats.json). Промпты и настройки zero-shot сохранены для [GPT-OSS v1](runs/zero_shot_gptoss20b_low/config.json), [GPT-OSS v2](runs/zero_shot_v2_gptoss20b_low/config.json), [Qwen v1](runs/zero_shot/config.json) и [Qwen v2](runs/zero_shot_v2_qwen3_8b/config.json).

После подготовки обоих корпусов можно сверить все шесть JSONL и оба словаря с [контрольными суммами серверных файлов](results/prepared.sha256). Для этого выполните из корня проекта `(cd reproduction && shasum -a 256 -c ../results/prepared.sha256)`. Сводка Qwen при повторной сборке дополнена пятью счётчиками обучающих эпизодов по целям, по 160 на каждую.

## Основное сравнение

[Репозиторий моделей](https://huggingface.co/fansic04/craftax-cl-at-policies/tree/main) содержит три итоговые политики после предобучения и три после PPO. Файлы `best.pt` выбраны по валидационной потере ответа. Файлы `final.pt` соответствуют 14-му обновлению PPO. Веса учителей и промежуточные сохранения не входят в этот выпуск.

| Политика | Файл на Hugging Face | Настройки | Журнал | Оценка 30 + 100 |
|---|---|---|---|---|
| GPT-2 | [gpt2-pre.pt](https://huggingface.co/fansic04/craftax-cl-at-policies/blob/main/gpt2-pre.pt) | [Этап 1](ckpt/gpt2_f/summary.json), [этап 2](ckpt/gpt2_f_s2/summary.json) | [1](ckpt/gpt2_f/train_log.jsonl), [2](ckpt/gpt2_f_s2/train_log.jsonl) | [Команда](runs/compare_test_gpt2_pre/config.json) |
| H-Net | [hnet-pre.pt](https://huggingface.co/fansic04/craftax-cl-at-policies/blob/main/hnet-pre.pt) | [Этап 1](ckpt/hnet_f_grid/summary.json) | [Лог](ckpt/hnet_f_grid/train_log.jsonl) | [Команда](runs/compare_test_hnet_f_grid_pre/config.json) |
| Гибрид | [hybrid-pre.pt](https://huggingface.co/fansic04/craftax-cl-at-policies/blob/main/hybrid-pre.pt) | [Этап 1](ckpt/hybrid_f_grid/summary.json), [этап 2](ckpt/hybrid_f_s2/summary.json) | [1](ckpt/hybrid_f_grid/train_log.jsonl), [2](ckpt/hybrid_f_s2/train_log.jsonl) | [Команда](runs/compare_test_hybrid_pre/config.json) |
| GPT-2 + PPO | [gpt2-ppo.pt](https://huggingface.co/fansic04/craftax-cl-at-policies/blob/main/gpt2-ppo.pt) | [PPO](ckpt/compare_ppo_gpt2/config.json) | [Обновления](ckpt/compare_ppo_gpt2/ppo_log.jsonl), [игры](ckpt/compare_ppo_gpt2/train_episodes.json) | [Команда](runs/compare_test_gpt2_post/config.json) |
| Гибрид + PPO | [hybrid-ppo.pt](https://huggingface.co/fansic04/craftax-cl-at-policies/blob/main/hybrid-ppo.pt) | [PPO](ckpt/compare_ppo_hybrid/config.json) | [Обновления](ckpt/compare_ppo_hybrid/ppo_log.jsonl), [игры](ckpt/compare_ppo_hybrid/train_episodes.json) | [Команда](runs/compare_test_hybrid_post/config.json) |
| Гибрид + PPO + ratio loss | [hybrid-ppo-ratio.pt](https://huggingface.co/fansic04/craftax-cl-at-policies/blob/main/hybrid-ppo-ratio.pt) | [PPO](ckpt/compare_ppo_hybrid_ratio/config.json) | [Обновления](ckpt/compare_ppo_hybrid_ratio/ppo_log.jsonl), [игры](ckpt/compare_ppo_hybrid_ratio/train_episodes.json) | [Команда](runs/compare_test_hybrid_ratio_post/config.json) |

В ветке с регуляризатором λ = 0,03 и целевой коэффициент сжатия N = 4. Обе ветки гибрида стартуют с одной и той же политики и одинаковой инициализацией отдельного критика. Каждая получила 229 376 шагов. В [конфигурациях](ckpt/) хранятся исходные пути сервера. Скрипт запуска подставляет пути к локальным экземплярам.

## Проверка и дополнительные прогоны

В [таблице эпизодов](results/episodes.csv) поле `run` соответствует папке внутри [runs](runs/). Для запуска одной конфигурации используйте `train-one` с именем папки предобучения, `ppo-one` с именем папки PPO или `eval-one` с именем игровой оценки. С ключом `--dry-run` можно увидеть точную команду. Все команды ниже запускаются из корня проекта в окружении соответствующего этапа.

### Учителя и качество корпуса

```bash
python scripts/reproduce.py teacher zero_shot_gptoss20b_low --model-dir reproduction/gptoss
hf download Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --local-dir reproduction/qwen
python scripts/reproduce.py teacher zero_shot --model-dir reproduction/qwen
python scripts/reproduce.py teacher zero_shot_v2_qwen3_8b --model-dir reproduction/qwen
python scripts/reproduce.py teacher dataset --model-dir reproduction/qwen
```

Команда `dataset` использует финальную версию планировщика. Для анализа демонстраций Qwen следует выполнить `python scripts/artifacts.py qwen`, затем `python scripts/reproduce.py prepare-qwen`. Для новой генерации добавьте к подготовке `--fresh-data`. Протокол с прежним планировщиком использовался только при разработке.

### Границы и усиление примеров кирки

Шаги ниже предполагают, что основной корпус уже собран через `prepare`. Для аудита роутера возьмите скачанный финальный гибрид и заново получите два [сравниваемых](runs/hybrid_routing_data_f/) чекпойнта первого этапа через `train`. Вывод направляется в `reproduction/routing`.

```bash
python scripts/reproduce.py train-one hybrid_f_grid_pickaxe2
python scripts/reproduce.py eval-one varf_hybrid_f_grid_pickaxe2
python scripts/audit_hybrid_routing.py
```

В [списке окон](runs/varf_hybrid_f_grid_pickaxe2/train_windows.json) указаны позиции между верстаком и деревянной киркой. [Сэмплер](clat/pickaxe_sampling.py) повторяет подходящие строки, сохраняя число обновлений.

### Отбор демонстраций и поиск настроек PPO

В дополнительной проверке состава корпуса понадобились 360 новых эпизодов для перераспределения целей. Они не входят в опубликованные 1 000 демонстраций и не используются для основных шести политик. Для их воспроизведения запустите `python scripts/reproduce.py teacher dataset_gptoss_extra --model-dir reproduction/gptoss`. Затем выполните команды в окружении учеников.

```bash
python scripts/reproduce.py prepare-extra
for name in gpt2_g_all gpt2_g_succ gpt2_g_clean gpt2_g_wa3 gpt2_g_do gpt2_g_half gpt2_g_all_s2 gpt2_g_v2 gpt2_g_v2_s2
do
  python scripts/reproduce.py train-one "$name"
done
for name in ppo9_base ppo9_warm0 ppo9_top2 ppo9_lr5 ppo9_nokl ppo10_act_retry ppo10_hard_retry ppo10_hardact_retry ppo10_hardact_dp_retry ppo10_hardact_lr_retry
do
  python scripts/reproduce.py ppo-one "$name"
done
```

Сохранённое [распределение](runs/dataset_gptoss_v2/allocation.json) позволяет повторить выбор карт. Условия с метками `varg_*`, `var9_*` и `var10_*` в таблице эпизодов отвечают этим экспериментам. Например, `python scripts/reproduce.py eval-one var9_nokl` повторяет валидационную оценку ветки без KL-якоря. Для основных моделей обновления 6 и 10 GPT-2 можно получить из полного запуска `ppo` и оценить через `eval-one val_gpt2_ppo_length_upd6` или `eval-one val_gpt2_ppo_length_upd10`.

### Серия Qwen

После `prepare-qwen` запустите отдельный набор моделей. Прежние настройки PPO этой серии отличаются от основного сравнения. Соответствующие результаты в отчёте приведены отдельно.

```bash
for name in gpt2_v2 hnet_v2 hnet_v2s2 hybrid_v2 hybrid_v2s2
do
  python scripts/reproduce.py train-one "$name"
done
for name in ppo5_gpt2 ppo5_hybrid ppo5_hybrid_ratio
do
  python scripts/reproduce.py ppo-one "$name"
done
python scripts/reproduce.py eval-one eval_pre_hybrid_v2s2
python scripts/reproduce.py eval-one heldout_post5_hybrid
```
