# CL-AT · Динамическая токенизация в Craftax

[Отчёт](report.html) · [Две серии демонстраций](https://huggingface.co/datasets/fansic04/craftax-cl-at/tree/main) · [Веса шести политик](https://huggingface.co/fansic04/craftax-cl-at-policies/tree/main) · [Конфигурации и журналы](ARTIFACTS.md) · [Исходы игр](results/episodes.csv)

Цель эксперимента — понять, помогает ли обучаемое разбиение текста агенту выполнять инструкции, объяснять ходы и сокращать последовательность. В основной серии все три модели учились на одних демонстрациях GPT-OSS-20B без планировщика. В каждой игре агент видел цель, карту 9 × 11, легенду, инвентарь и состояние персонажа. Он генерировал объяснение и одно действие.

На 100 отложенных картах гибрид после PPO выиграл 72 игры. До PPO он выиграл 50. Добавление ratio loss снизило результат до 67 побед. На 30 картах порядок моделей изменился. Для чистого вывода о пользе токенизации нужны повторные запуски с разными инициализациями и отдельная проверка вклада координат и границ клеток.

| Модель | Валидация, 200 | Тест, 30 | Отложенные, 100 |
|---|---:|---:|---:|
| GPT-2 | 123 | 13 | 53 |
| H-Net | 95 | 14 | 51 |
| Гибрид | 116 | 23 | 50 |
| GPT-2 + PPO | 144 | 23 | 66 |
| Гибрид + PPO | 148 | 21 | 72 |
| Гибрид + PPO + ratio loss | 141 | 23 | 67 |

В ячейках — число выполненных заданий. Каждый столбец использует одинаковые для всех политик карты и цели. Валидация игры на 200 картах отделена от 100 валидационных демонстраций, используемых для выбора весов по функции потерь. Серия Qwen3-8B с подсказкой планировщика разобрана отдельно в отчёте.

## Как посмотреть и проверить результаты

Скачайте репозиторий и откройте `report.html` локально в браузере. Диаграммы построены средствами HTML и CSS. Для сборки отчёта из сохранённых показателей достаточно стандартной библиотеки Python 3.11+.

```bash
git clone https://github.com/AnastasiayA26/CL-AT-Craftax.git
cd CL-AT-Craftax
python3 scripts/report.py
```

Чтобы пересчитать метрики из 10 800 эпизодов, нужны права чтения на [закрытый датасет](https://huggingface.co/datasets/fansic04/craftax-cl-at). Первый шаг скачивает демонстрации, второй распаковывает 8 800 игровых оценок из этого репозитория. Хеши сверяются с [манифестом](results/release.json). GPU не требуется.

```bash
python3 -m pip install huggingface_hub
hf auth login
python3 scripts/artifacts.py datasets
python3 scripts/artifacts.py evidence
python3 scripts/audit.py
python3 scripts/report.py
```

Проверки охватывают идентификаторы карт, назначенные цели, правила завершения, поля демонстраций, совпадение промпта и первые наблюдения на тестах. Скрипт заново строит [метрики](results/metrics.json), [таблицу эпизодов](results/episodes.csv), разбиения и выборки ходов. В отчёте численные таблицы соединены с разбором зафиксированных экспериментов. Текст выводов относится к исходным запускам.

## Воспроизведение на GPU

Использовались Linux, Python 3.12 и RTX 4090. Для учеников и учителей нужны разные окружения. Снимки установленных пакетов [учеников](environment/main-packages.txt) и [учителей](environment/teacher-packages.txt) приводятся для сверки. Команды ниже предполагают совместимую сборку PyTorch с CUDA и запуск из корня. Веса PyTorch следует загружать только из доверенного источника.

```bash
python3.12 -m venv .venv-student
source .venv-student/bin/activate
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu132
python -m pip install transformers==4.56.2 tokenizers==0.22.2 numpy==2.0.2 einops==0.8.2 'jax[cpu]==0.6.2' flax==0.10.6 'craftax @ git+https://github.com/MichaelTMatthews/Craftax.git@d8499d3da008f21c8b67404aae72551c9b1d636a'
export JAX_PLATFORMS=cpu
python scripts/artifacts.py weights
python scripts/reproduce.py eval --saved --output reproduction/released
```

Для проверки одного гибрида достаточно `python scripts/reproduce.py eval-one compare_test_hybrid_post --saved --output reproduction/single`. Команда запускает 30 и 100 тестовых карт. Используются [точные параметры](runs/compare_test_hybrid_post/config.json) исходного прогона. Игровая оценка стохастическая, поэтому смена версий, аппаратуры или порядка батчей может изменить исходы.

### Основная серия с нуля

```bash
python scripts/artifacts.py gptoss
python scripts/reproduce.py prepare
python scripts/reproduce.py train
python scripts/reproduce.py ppo
python scripts/reproduce.py eval
```

`prepare` восстанавливает 83 984 учебных примера, используя [словарь BPE](data_g_all/bpe2048.json), построенный на учебной части корпуса. `train` запускает первый этап GPT-2 и гибрида, вариант со свободными границами, H-Net и продолжение двух основных моделей. `ppo` запускает три сравнимые политики. Для PPO из скачанных весов используйте `ppo --saved`. Новые файлы лежат под `reproduction/`. Чтобы начать отдельную серию, задайте одно и то же новое значение `--output` всем её командам. `--dry-run` выводит команды без исполнения.

### Получение демонстраций

В отдельном окружении учителя использовались vLLM 0.35.0, PyTorch 2.14.0 и Transformers 5.25.1. Версии учителей зафиксированы в командах ниже. При наличии сохранённых демонстраций этот этап можно пропустить.

```bash
python3.12 -m venv .venv-teacher
source .venv-teacher/bin/activate
python -m pip install vllm==0.35.0 transformers==5.25.1 torch==2.14.0 numpy==2.3.5 'jax[cpu]==0.6.2' flax==0.11.2 'craftax @ git+https://github.com/MichaelTMatthews/Craftax.git@d8499d3da008f21c8b67404aae72551c9b1d636a'
export JAX_PLATFORMS=cpu
hf download openai/gpt-oss-20b --revision 6cee5e81ee83917806bbde320786a8fb61efebee --local-dir reproduction/gptoss
python scripts/reproduce.py teacher zero_shot_v2_gptoss20b_low --model-dir reproduction/gptoss
python scripts/reproduce.py teacher dataset_gptoss --model-dir reproduction/gptoss
python scripts/reproduce.py prepare --fresh-data
```

[Промпт v2 и пример входа](results/prompt.txt) одинаковы по формату для двух этапов. При сборе допустимы две повторные попытки при невалидном ответе, при zero-shot повторов нет. Лимит — 300 действий, пять целей по шесть карт в тесте. В [разбиении GPT-OSS](results/dataset_gptoss_split.csv) и [разбиении Qwen](results/dataset_split.csv) совпадают seed. Объединение серий дублировало бы карты.

## Где искать реализацию

- [Наблюдения](clat/craftax_obs.py), [среда](clat/env.py), [инструкции и формат ответа](clat/text.py), [карты](clat/seeds.py).
- [Учитель](clat/teacher.py), [асинхронный сбор](clat/collect_async.py), [планировщик Qwen](clat/navigator.py), [фильтры](clat/quality.py), [подготовка корпуса](clat/prepare_data.py).
- [Архитектуры и ratio loss](clat/models.py), [предобучение](clat/train_slm.py), [генерация и логарифмы вероятностей](clat/slm.py), [PPO](clat/ppo.py), [признаки критика](clat/critic_feats.py), [оценка](clat/eval_slm.py).
- [Дополнительные эксперименты, чекпойнты и логи](ARTIFACTS.md), [версии Craftax и BALROG](source_manifest.json), [лицензии исходных проектов](environment/).

Версия для воспроизведения заменяет серверные пути к словарю, исключает диспетчер очереди и вычисляет оценку отдельного критика перед генерацией. В исходном запуске критик читал то же наблюдение после генерации до выполнения хода. Протоколы и ограничения описаны в отчёте.
