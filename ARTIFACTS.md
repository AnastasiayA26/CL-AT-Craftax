# Данные, веса и воспроизведение экспериментов

[Краткое руководство](README.md) · [Отчёт](REPORT.md) · [Сводка метрик](results/metrics.json) · [Контрольные суммы](configs/release.json)

## Демонстрации

[Датасет на Hugging Face](https://huggingface.co/datasets/fansic04/craftax-cl-at/tree/main) содержит две версии одного задания. Каждая охватывает 1 000 эпизодов на одних и тех же картах. Сохраняются и неудачные попытки. В архиве один файл JSON в gzip на эпизод. Путь указан в CSV.

| Серия | Эпизоды | Разбиение | Настройки сбора |
|---|---|---|---|
| Основная, GPT-OSS-20B без подсказки | [gptoss.zip](https://huggingface.co/datasets/fansic04/craftax-cl-at/blob/main/gptoss.zip) | [800 / 100 / 100](https://huggingface.co/datasets/fansic04/craftax-cl-at/blob/main/dataset_gptoss_split.csv) | [Протокол](configs/teachers/dataset_gptoss.json) |
| Дополнительная, Qwen3-8B с планировщиком | [qwen.zip](https://huggingface.co/datasets/fansic04/craftax-cl-at/blob/main/qwen.zip) | [800 / 100 / 100](https://huggingface.co/datasets/fansic04/craftax-cl-at/blob/main/dataset_split.csv) | [Протокол](configs/teachers/dataset.json) |

Файлы с входами и целями для обучения можно восстановить через `prepare` и `prepare-qwen`. Контрольные количества строк приведены для [GPT-OSS](results/collection/gptoss_filter.json) и [Qwen](results/collection/qwen_filter.json). Промпты и настройки zero-shot сохранены для [GPT-OSS v1](configs/teachers/zero_shot_gptoss20b_low.json), [GPT-OSS v2](configs/teachers/zero_shot_v2_gptoss20b_low.json), [Qwen v1](configs/teachers/zero_shot.json) и [Qwen v2](configs/teachers/zero_shot_v2_qwen3_8b.json).

После подготовки обоих корпусов можно сверить все шесть JSONL и оба словаря с [контрольными суммами серверных файлов](results/collection/prepared.sha256). Для этого выполните из корня проекта `(cd reproduction && shasum -a 256 -c ../results/collection/prepared.sha256)`. Сводка Qwen при повторной сборке дополнена пятью счётчиками обучающих эпизодов по целям, по 160 на каждую.

<a id="policies"></a>

## Веса учеников GPT-OSS

[Репозиторий моделей](https://huggingface.co/fansic04/craftax-cl-at-policies/tree/main) содержит три итоговые политики после предобучения и три после PPO. Файлы `best.pt` выбраны по валидационной потере ответа. Файлы `final.pt` соответствуют 14-му обновлению PPO. Веса учителей и промежуточные сохранения не входят в этот выпуск.

| Политика | Файл на Hugging Face | Настройки | Журнал | Оценка 30 + 100 |
|---|---|---|---|---|
| GPT-2 | [gpt2-pre.pt](https://huggingface.co/fansic04/craftax-cl-at-policies/blob/main/gpt2-pre.pt) | [Этап 1](configs/pretraining/gpt2_f.json), [этап 2](configs/pretraining/gpt2_f_s2.json) | [1](logs/pretraining/gpt2_f.jsonl), [2](logs/pretraining/gpt2_f_s2.jsonl) | [Оценка](configs/evaluation/compare_test_gpt2_pre.json) |
| H-Net | [hnet-pre.pt](https://huggingface.co/fansic04/craftax-cl-at-policies/blob/main/hnet-pre.pt) | [Этап 1](configs/pretraining/hnet_f_grid.json) | [Лог](logs/pretraining/hnet_f_grid.jsonl) | [Оценка](configs/evaluation/compare_test_hnet_f_grid_pre.json) |
| Гибрид | [hybrid-pre.pt](https://huggingface.co/fansic04/craftax-cl-at-policies/blob/main/hybrid-pre.pt) | [Этап 1](configs/pretraining/hybrid_f_grid.json), [этап 2](configs/pretraining/hybrid_f_s2.json) | [1](logs/pretraining/hybrid_f_grid.jsonl), [2](logs/pretraining/hybrid_f_s2.jsonl) | [Оценка](configs/evaluation/compare_test_hybrid_pre.json) |
| GPT-2 + PPO | [gpt2-ppo.pt](https://huggingface.co/fansic04/craftax-cl-at-policies/blob/main/gpt2-ppo.pt) | [PPO](configs/ppo/compare_ppo_gpt2.json) | [Обновления](logs/ppo/compare_ppo_gpt2/updates.jsonl), [игры](logs/ppo/compare_ppo_gpt2/episodes.json) | [Оценка](configs/evaluation/compare_test_gpt2_post.json) |
| Гибрид + PPO | [hybrid-ppo.pt](https://huggingface.co/fansic04/craftax-cl-at-policies/blob/main/hybrid-ppo.pt) | [PPO](configs/ppo/compare_ppo_hybrid.json) | [Обновления](logs/ppo/compare_ppo_hybrid/updates.jsonl), [игры](logs/ppo/compare_ppo_hybrid/episodes.json) | [Оценка](configs/evaluation/compare_test_hybrid_post.json) |
| Гибрид + PPO + ratio loss | [hybrid-ppo-ratio.pt](https://huggingface.co/fansic04/craftax-cl-at-policies/blob/main/hybrid-ppo-ratio.pt) | [PPO](configs/ppo/compare_ppo_hybrid_ratio.json) | [Обновления](logs/ppo/compare_ppo_hybrid_ratio/updates.jsonl), [игры](logs/ppo/compare_ppo_hybrid_ratio/episodes.json) | [Оценка](configs/evaluation/compare_test_hybrid_ratio_post.json) |

В ветке с регуляризатором λ = 0,03 и целевой коэффициент сжатия N = 4. Обе ветки гибрида стартуют с одной и той же политики и одинаковой инициализацией отдельного критика. Каждая получила 229 376 шагов. Пути в [конфигурациях](configs/) приводятся относительно каталога запуска. Скрипт загрузки помещает опубликованные веса в `artifacts/ckpt/`, а новое обучение создаёт свои файлы в `reproduction/ckpt/`.

<a id="qwen"></a>

## Веса учеников Qwen

[Семь итоговых политик](https://huggingface.co/fansic04/craftax-cl-at-qwen-policies/tree/main) обучены на 26 321 примере. При сборе учитель получал совет планировщика. При оценке ученики играли самостоятельно. У двух наборов весов совпадают некоторые имена файлов, поэтому для каждого я использую свой каталог и [контрольные суммы серии Qwen](configs/qwen_release.json).

| Политика | Файл | Настройки | Журнал | 30 карт | 100 карт |
|---|---|---|---|---|---|
| GPT-2 | [gpt2-pre.pt](https://huggingface.co/fansic04/craftax-cl-at-qwen-policies/blob/main/gpt2-pre.pt) | [gpt2_v2](configs/pretraining/gpt2_v2.json) | [Лог](logs/pretraining/gpt2_v2.jsonl) | [Оценка](configs/evaluation/eval_pre_gpt2_v2.json) | [Оценка](configs/evaluation/heldout_pre_gpt2_v2.json) |
| GPT-2 + PPO | [gpt2-ppo.pt](https://huggingface.co/fansic04/craftax-cl-at-qwen-policies/blob/main/gpt2-ppo.pt) | [ppo5_gpt2](configs/ppo/ppo5_gpt2.json) | [Лог](logs/ppo/ppo5_gpt2/updates.jsonl) | [Оценка](configs/evaluation/eval_post5_gpt2.json) | [Оценка](configs/evaluation/heldout_post5_gpt2.json) |
| H-Net | [hnet-pre.pt](https://huggingface.co/fansic04/craftax-cl-at-qwen-policies/blob/main/hnet-pre.pt) | [hnet_v2s2](configs/pretraining/hnet_v2s2.json) | [Лог](logs/pretraining/hnet_v2s2.jsonl) | [Оценка](configs/evaluation/eval_pre_hnet_v2s2.json) | [Оценка](configs/evaluation/heldout_pre_hnet_v2s2.json) |
| H-Net + PPO | [hnet-ppo.pt](https://huggingface.co/fansic04/craftax-cl-at-qwen-policies/blob/main/hnet-ppo.pt) | [ppo5_hnet](configs/ppo/ppo5_hnet.json) | [Лог](logs/ppo/ppo5_hnet/updates.jsonl) | [Оценка](configs/evaluation/eval_post5_hnet.json) | [Оценка](configs/evaluation/heldout_post5_hnet.json) |
| Гибрид | [hybrid-pre.pt](https://huggingface.co/fansic04/craftax-cl-at-qwen-policies/blob/main/hybrid-pre.pt) | [hybrid_v2s2](configs/pretraining/hybrid_v2s2.json) | [Лог](logs/pretraining/hybrid_v2s2.jsonl) | [Оценка](configs/evaluation/eval_pre_hybrid_v2s2.json) | [Оценка](configs/evaluation/heldout_pre_hybrid_v2s2.json) |
| Гибрид + PPO | [hybrid-ppo.pt](https://huggingface.co/fansic04/craftax-cl-at-qwen-policies/blob/main/hybrid-ppo.pt) | [ppo5_hybrid](configs/ppo/ppo5_hybrid.json) | [Лог](logs/ppo/ppo5_hybrid/updates.jsonl) | [Оценка](configs/evaluation/eval_post5_hybrid.json) | [Оценка](configs/evaluation/heldout_post5_hybrid.json) |
| Гибрид + PPO + ratio loss | [hybrid-ppo-ratio.pt](https://huggingface.co/fansic04/craftax-cl-at-qwen-policies/blob/main/hybrid-ppo-ratio.pt) | [ppo5_hybrid_ratio](configs/ppo/ppo5_hybrid_ratio.json) | [Лог](logs/ppo/ppo5_hybrid_ratio/updates.jsonl) | [Оценка](configs/evaluation/eval_post5_hybrid_ratio.json) | [Оценка](configs/evaluation/heldout_post5_hybrid_ratio.json) |

Для H-Net и гибрида это веса после двух этапов. Первые восемь эпох можно проверить по журналам [H-Net](logs/pretraining/hnet_v2.jsonl) и [гибрида](logs/pretraining/hybrid_v2.jsonl). После установки окружения ученика отдельную оценку можно повторить так.

```bash
python scripts/artifacts.py qwen-weights
python scripts/evaluate.py heldout_post5_hnet --saved
```

### Границы токенов на одном ходе

Для [рисунка с разбиением текста](results/qwen/token-boundaries.svg) я взяла начальное наблюдение на карте 30000 и ответ GPT-2 до PPO из [сводки результатов](results/metrics.json). Для каждой модели использованы её веса до PPO. Это один и тот же английский текст, включая перевод строки после входа. В [записи границ](results/qwen/boundaries.json) позиции отсчитываются от нуля. В поле `starts` находятся все начала фрагментов, в `forced` — подмножество обязательных границ карты.

Для повторного расчёта в окружении ученика после загрузки весов Qwen выполните `python scripts/trace_boundaries.py`, затем `python scripts/report.py`. Первый скрипт работает на CPU в FP32 и сверяет SHA-256 весов. Для иллюстрации я использовала PyTorch 2.8.0, Transformers 4.56.2 и Tokenizers 0.22.2. Из-за округления позиции у порога 0,5 могут отличаться от расчёта в BF16 на GPU. Для обычной сборки отчёта достаточно сохранённой записи границ.

<a id="audit"></a>

## Проверка результатов без обучения

**Краткая проверка** работает на Python 3.11+ без дополнительных библиотек. Выполняйте команды из корня проекта.

```bash
python3 scripts/report.py
python3 scripts/verify.py
```

В [сравнение выборок](results/sampling/README.md) вошли и предварительные опыты. Показатели по пяти целям для 62 оценок хранятся в [trials.csv](results/sampling/trials.csv). Для 24 из них скрипт проверки сверяет победы с таблицами игр. Для остальных доступны сводные показатели. Чтобы заново извлечь их из исходного архива экспериментов, используйте `python3 scripts/sampling.py PATH_TO_ARCHIVE`. Архив с каталогами `runs/` и `ckpt/` в поставку не входит.

**Пересчёт основной серии и сравнений** объединяет 2 000 демонстраций, 8 800 игр из архивов и 390 дополнительных оценок Qwen из [компактных записей по каждой карте](results/qwen/). Для демонстраций требуется доступ на чтение к закрытому датасету. Оценочные архивы извлекаются по запросу из [сохранённой версии Git](https://github.com/AnastasiayA26/CL-AT-Craftax/tree/460c43edd92e222842c0a031a3492ab378e857aa/evidence). В неглубокой копии Git скрипт скачает этот коммит из `origin` без переключения ветки. При установке из ZIP можно вручную поместить три файла из этой версии в `artifacts/evidence/`.

```bash
python3 -m pip install huggingface_hub
hf auth login
python3 scripts/artifacts.py datasets
python3 scripts/artifacts.py evidence
python3 scripts/audit.py
python3 scripts/report.py
python3 scripts/verify.py
```

Скрипт сверяет контрольные суммы перед распаковкой. Полные выборки по 200 ходов, CSV с разбиением и единая таблица из 11 190 строк создаются локально в `artifacts/audit/`. В каталоге [results](results/README.md) обновляются результаты по этапам, три примера ошибок и сводные метрики. Численные таблицы строятся заново, интерпретация в тексте отчёта относится к исходному эксперименту.

## Запуск моделей на GPU

Оригинальные эксперименты выполнялись на Linux с Python 3.12 и RTX 4090. Для учителей и учеников использовались отдельные окружения. Версии пакетов зафиксированы в [снимке окружения учеников](configs/environment/main-packages.txt) и [снимке окружения учителей](configs/environment/teacher-packages.txt). [Версии Craftax и BALROG](configs/environment/sources.json) указаны отдельно.

### Оценить опубликованные веса

В [requirements.txt](requirements.txt) указана сборка PyTorch для CUDA 13.2. Скачивайте файлы PyTorch только из доверенного источника.

```bash
python3.12 -m venv .venv-student
source .venv-student/bin/activate
python -m pip install -r requirements.txt
export JAX_PLATFORMS=cpu
python scripts/artifacts.py weights
python scripts/evaluate.py compare_test_hybrid_post --saved --output reproduction/single
```

Последняя команда запускает гибрид после обычного PPO на 30 и 100 картах. Чтобы оценить шесть опубликованных политик серии GPT-OSS, выполните `python scripts/evaluate.py --saved --output reproduction/released`. Агент выбирает действия стохастически. Аппаратура и порядок формирования батчей могут повлиять на результат.

### Обучить учеников с нуля

```bash
python scripts/artifacts.py gptoss
python scripts/reproduce.py prepare
python scripts/train.py
python scripts/train_ppo.py
python scripts/evaluate.py
```

Подготовка основного корпуса восстанавливает 83 984 учебных строки с [фиксированным словарём](src/tokenization/gptoss.json). Сценарий предобучения включает GPT-2, гибрид, контроль со свободными границами, H-Net и продолжение двух основных моделей. Затем идут три прогона PPO. Чтобы начать дообучение из опубликованных весов, используйте `python scripts/train_ppo.py --saved`.

Каждый скрипт принимает имя одного запуска из соответствующей папки [configs](configs/) без расширения. Опция `--dry-run` выводит команду и гиперпараметры без запуска. Для новой серии укажите один новый каталог `--output` на всех этапах. Скрипты сохраняют результаты в `reproduction/` по умолчанию и отделяют их от [исходных журналов](logs/).

При подготовке проекта к воспроизведению серверные пути к словарям заменены на локальные, диспетчер очереди исключён. В исходных экспериментах отдельный критик читал наблюдение после генерации ответа до шага среды. В опубликованной реализации он получает то же наблюдение до генерации.

### Собрать демонстрации самостоятельно

Если используются опубликованные демонстрации, этот этап можно пропустить. Для повторного сбора запустите в отдельном терминале окружение учителя.

```bash
python3.12 -m venv .venv-teacher
source .venv-teacher/bin/activate
python -m pip install -r configs/environment/requirements-teacher.txt
export JAX_PLATFORMS=cpu
hf download openai/gpt-oss-20b --revision 6cee5e81ee83917806bbde320786a8fb61efebee --local-dir reproduction/gptoss
python scripts/collect_data.py zero_shot_v2_gptoss20b_low --model-dir reproduction/gptoss
python scripts/collect_data.py dataset_gptoss --model-dir reproduction/gptoss
python scripts/reproduce.py prepare --fresh-data
```

В обеих командах используется [промпт v2](results/zero_shot/prompt.txt). В zero-shot у учителя одна попытка. При сборе допустимы ещё две попытки при невалидном ответе. Максимальная длина игры составляет 300 ходов.

## Дополнительные эксперименты

В [таблицах исходов](results/README.md) имя `run` соответствует конфигурации в [evaluation](configs/evaluation/) или [teachers](configs/teachers/). Для запуска исполняйте команды в окружении соответствующего этапа.

### Учителя и качество корпуса

```bash
python scripts/collect_data.py zero_shot_gptoss20b_low --model-dir reproduction/gptoss
hf download Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --local-dir reproduction/qwen
python scripts/collect_data.py zero_shot --model-dir reproduction/qwen
python scripts/collect_data.py zero_shot_v2_qwen3_8b --model-dir reproduction/qwen
python scripts/collect_data.py dataset --model-dir reproduction/qwen
```

Команда `dataset` использует финальную версию планировщика. Для анализа демонстраций Qwen следует выполнить `python scripts/artifacts.py qwen`, затем `python scripts/reproduce.py prepare-qwen`. Для новой генерации добавьте к подготовке `--fresh-data`. Протокол с прежним планировщиком использовался только при разработке.

### Границы и усиление примеров кирки

Шаги ниже предполагают, что основной корпус уже собран через `prepare`. Для аудита роутера возьмите скачанный финальный гибрид и заново получите два [сравниваемых](results/ablation_studies/routing/) чекпойнта первого этапа через `python scripts/train.py`. Вывод направляется в `reproduction/routing`.

```bash
python scripts/train.py hybrid_f_grid_pickaxe2
python scripts/evaluate.py varf_hybrid_f_grid_pickaxe2
python scripts/audit_hybrid_routing.py
```

В [списке окон](configs/pretraining/pickaxe_windows.json) указаны позиции между верстаком и деревянной киркой. [Сэмплер](src/training/pickaxe_sampling.py) повторяет подходящие строки, сохраняя число обновлений.

### Отбор демонстраций и поиск настроек PPO

В дополнительной проверке состава корпуса понадобились 360 новых эпизодов для перераспределения целей. Они не входят в опубликованные 1 000 демонстраций и не используются для основных шести политик. Для их воспроизведения запустите `python scripts/collect_data.py dataset_gptoss_extra --model-dir reproduction/gptoss`. Затем выполните команды в окружении учеников.

```bash
python scripts/reproduce.py prepare-extra
for name in gpt2_g_all gpt2_g_succ gpt2_g_clean gpt2_g_wa3 gpt2_g_do gpt2_g_half gpt2_g_all_s2 gpt2_g_v2 gpt2_g_v2_s2
do
  python scripts/train.py "$name"
done
for name in ppo9_base ppo9_warm0 ppo9_top2 ppo9_lr5 ppo9_nokl ppo10_act_retry ppo10_hard_retry ppo10_hardact_retry ppo10_hardact_dp_retry ppo10_hardact_lr_retry
do
  python scripts/train_ppo.py "$name"
done
```

Сохранённое [распределение](configs/teachers/allocation.json) позволяет повторить выбор карт. Условия с метками `varg_*`, `var9_*` и `var10_*` в таблице эпизодов отвечают этим экспериментам. Например, `python scripts/evaluate.py var9_nokl` повторяет валидационную оценку ветки без KL-якоря. Для основных моделей обновления 6 и 10 GPT-2 можно получить из полного запуска `python scripts/train_ppo.py` и оценить через `python scripts/evaluate.py val_gpt2_ppo_length_upd6` или `python scripts/evaluate.py val_gpt2_ppo_length_upd10`.

### Серия Qwen

После `prepare-qwen` запустите отдельный набор моделей. В цикле оценки ниже уберите `--saved`, если проверяете заново обученные веса. Для оценки опубликованных моделей достаточно скачать их через `python scripts/artifacts.py qwen-weights` и выполнить только последний цикл.

```bash
for name in gpt2_v2 hnet_v2 hnet_v2s2 hybrid_v2 hybrid_v2s2
do
  python scripts/train.py "$name"
done
for name in ppo5_gpt2 ppo5_hnet ppo5_hybrid ppo5_hybrid_ratio
do
  python scripts/train_ppo.py "$name"
done
for model in pre_gpt2_v2 post5_gpt2 pre_hnet_v2s2 post5_hnet pre_hybrid_v2s2 post5_hybrid post5_hybrid_ratio
do
  python scripts/evaluate.py "eval_${model}" --saved
  python scripts/evaluate.py "heldout_${model}" --saved
done
```
