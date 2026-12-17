# Фиксированная и динамическая токенизация в Craftax

[Обзор](README.md) · [Результаты по этапам](results/README.md) · [Веса и воспроизведение](ARTIFACTS.md) · [Скачать проект с HTML](https://github.com/AnastasiayA26/CL-AT-Craftax/archive/refs/heads/main.zip)

[Успех по пяти задачам](#успех-по-пяти-задачам) · [Разбор графиков](TRAINING.md) · [Кривые обучения](#кривые-обучения) · [Динамика PPO](#динамика-ppo) · [Сравнение на 100 картах](#итоговая-проверка-на-30-и-100-картах)

Одну и ту же строку карты <code>.....@...._</code> GPT-2 из серии Qwen разбивает на два токена, а в гибриде под каждую из 11 клеток отведён отдельный фрагмент. За пределами карты гибрид сам учится выбирать границы. Я сравнила GPT-2, H-Net и гибрид GPT-2 + H-Net по трём критериям — доле выполненных заданий, согласованности объяснений с наблюдением и действием, а также длине последовательностей.

В основной серии на демонстрациях GPT-OSS гибрид выполнил 50 из 100 заданий до PPO и 72 после. У GPT-2 результат вырос с 53 до 66. Из 22 дополнительных побед гибрида 17 пришлись на добычу камня и изготовление каменной кирки. На 30 картах после PPO впереди оказалась GPT-2. Устойчивого преимущества динамической токенизации эти результаты не показывают.

## Успех по пяти задачам

Для каждой цели считаю долю успешных игр среди тех, где её выдали как инструкцию. Если агент добыл камень по пути к железу, эта попытка относится только к железу. В ней успех засчитывается при добыче железа.

У каждой модели 100 одинаковых отложенных карт (seed 20900–20999), по 20 на цель. В ячейках показаны доли успеха до и после PPO, в скобках — изменение в процентных пунктах. Одна игра меняет результат на 5 п. п. Оба варианта PPO для гибрида стартовали с одних весов внутри серии.

### Ученики GPT-OSS

| Цель | GPT-2 + PPO | Hybrid + PPO | Hybrid + PPO + ratio |
|---|---|---|---|
| Верстак | 95% → 95% (0) | 95% → 95% (0) | 95% → 95% (0) |
| Деревянная кирка | 90% → 95% (+5) | 100% → 95% (-5) | 100% → 95% (-5) |
| Камень | 30% → 45% (+15) | 15% → 55% (+40) | 15% → 65% (+50) |
| Каменная кирка | 35% → 70% (+35) | 25% → 70% (+45) | 25% → 60% (+35) |
| Железо | 15% → 25% (+10) | 15% → 45% (+30) | 15% → 20% (+5) |

У гибрида с обычным PPO наибольший прирост приходится на каменную кирку (5 → 14 побед) и добычу камня (3 → 11). На железе даже лучший результат этой серии составляет 9 из 20. Дополнительный ratio loss даёт две победы сверх обычного PPO на камне, но на железе теряет пять.

### Ученики Qwen с планировщиком при сборе

| Цель | GPT-2 + PPO | H-Net + PPO | Hybrid + PPO | Hybrid + PPO + ratio |
|---|---|---|---|---|
| Верстак | 95% → 95% (0) | 95% → 95% (0) | 95% → 95% (0) | 95% → 95% (0) |
| Деревянная кирка | 95% → 95% (0) | 100% → 100% (0) | 100% → 100% (0) | 100% → 95% (-5) |
| Камень | 85% → 80% (-5) | 95% → 90% (-5) | 85% → 80% (-5) | 85% → 90% (+5) |
| Каменная кирка | 65% → 80% (+15) | 75% → 65% (-10) | 45% → 50% (+5) | 45% → 30% (-15) |
| Железо | 30% → 25% (-5) | 25% → 30% (+5) | 20% → 40% (+20) | 20% → 20% (0) |

У гибрида после обычного PPO число побед на железе выросло с 4 до 8. На камне он потерял одну победу и компенсировал её на каменной кирке. У GPT-2 общий прирост всего в одну игру скрывает три дополнительные победы на каменной кирке и две потери на других задачах.

Общая доля побед здесь равна среднему пяти долей, поскольку число попыток одинаково. Она скрывает различия между задачами. Выборки малы, поэтому разницу в одну-две игры стоит перепроверить на дополнительных картах и при повторном обучении.

## 1. Выбор модели-учителя

Каждый эпизод начинается с пустым инвентарём. Агент получает одну из пяти целей. Самая короткая задача — поставить верстак. Для самой длинной нужно собрать древесину, поставить верстак, изготовить деревянную кирку, добыть камень, сделать каменную кирку и добыть железо. Эпизод заканчивается при выполнении задания, гибели персонажа или через 300 ходов.

В Craftax-Symbolic-v1 девять уровней по 48 × 48 клеток. Агент видит окно 9 × 11 вокруг персонажа. На каждом ходу модель объясняет решение по-английски в теге <code>&lt;reasoning&gt;</code> и выбирает одно действие в <code>&lt;action&gt;</code>. Ответ записывается до выполнения действия.

### Какие модели обучались

Qwen3-8B и GPT-OSS-20B генерировали демонстрации с фиксированными весами. У них менялись инструкции и условия сбора. Все кривые обучения ниже относятся к маленьким ученикам. На первом этапе они предсказывали ответ учителя по наблюдению до хода. На втором этапе ученики сами выбирали действия в Craftax и получали награду. Нового обучения при подготовке отчёта не проводилось.

### Zero-shot Qwen3-8B

Сначала я запустила <code>Qwen/Qwen3-8B</code> без дообучения и подсказок на 30 разных картах, по шесть на цель. С адаптированным промптом BALROG модель выполнила 8 заданий. Шесть побед пришлись на верстак, по одной — на деревянную кирку и добычу камня. В 17 эпизодах персонаж погиб.

В 12 играх на каменную кирку и железо Qwen ни разу не завершил цепочку. Чтобы получить примеры последних шагов, для первого сбора я добавила планировщик. Затем проверила, сможет ли более крупная модель пройти всю цепочку без подсказок.

#### Где именно ошибалась Qwen

На карте 30029 с промптом v1 персонаж стоял перед железом без кирки. Начиная с 121-го хода Qwen выбрала DO 119 раз подряд. В объяснении она верно указала, что железо прямо перед ней, но пропустила требование к инструменту. Для железа нужна каменная кирка. Даже после предупреждения о четырёх одинаковых действиях команда повторялась. До гибели персонаж открыл только достижение за древесину.

На карте 30009 модель повторила LEFT 235 раз подряд без новых достижений. С уточнённым рецептом верстака на той же карте серия LEFT достигла 239 ходов. Число повторов само по себе не доказывает неподвижность. Эти эпизоды показывают, почему уточнения одного рецепта могло не хватить для длинной цепочки. Проверить вклад памяти можно, сообщая, изменились ли координаты и инвентарь после последнего действия, и сравнивая на тех же картах долю повторов без прогресса.

Формат проверяется на каждом ходу, а успех — один раз за игру. С промптом v1 у Qwen было 226 некорректных ответов из 6 016, с v2 — 188 из 6 036. При этом число побед изменилось с 8 до 7 за 30 попыток. Команда DO допустима синтаксически даже без нужного инструмента. При шести играх на задачу одна попытка меняет её оценку на 16,7 п. п.

### GPT-OSS-20B и уточнение рецепта верстака

На тех же картах <code>openai/gpt-oss-20b</code> один раз добыл железо, но выиграл всего 4 игры из 30. Почти половина ходов (3 202 из 6 652) пришлась на <code>PLACE_TABLE</code>. В 3 194 таких попытках у агента была ровно одна единица древесины.

В исходном промпте v1 было сказано <code>A crafting table costs wood</code>. Для верстака нужны две единицы древесины. Когда у агента была только одна единица, инвентарь после попытки оставался прежним. Модель повторяла то же действие.

> <b>Промпт v2.</b> В описании действия я заменила <code>needs wood</code> на <code>needs 2 wood</code>, в правилах — <code>costs wood</code> на <code>costs 2 wood</code>. Все четыре запуска проходили на одних и тех же картах без планировщика и повторных попыток.

| Учитель | Верстак | Деревянная кирка | Камень | Каменная кирка | Железо | Итого |
|---|---|---|---|---|---|---|
| Qwen · v1 | 6/6 | 1/6 | 1/6 | 0/6 | 0/6 | 8/30 · 26,7% |
| GPT-OSS · v1 | 1/6 | 2/6 | 0/6 | 0/6 | 1/6 | 4/30 · 13,3% |
| GPT-OSS · v2 | 6/6 | 5/6 | 2/6 | 5/6 | 3/6 | 21/30 · 70,0% |
| Qwen · v2 | 6/6 | 1/6 | 0/6 | 0/6 | 0/6 | 7/30 · 23,3% |

### Выбор учителя для длинных заданий

После уточнения рецепта у Qwen было 7 побед из 30. Когда требовалось поставить верстак, модель справилась во всех шести играх. Трудности начались там, где верстак был промежуточной целью. В заданиях на каменную кирку и железо агент добыл дерево во всех 12 эпизодах, поставил верстак в трёх и добрался до камня в двух. До конца цепочки он не дошёл ни разу.

У GPT-OSS число попыток поставить верстак с одной единицей древесины сократилось с 3 194 до пяти, а число побед выросло с 4 до 21. На всех 12 картах с длинными заданиями модель поставила верстак. В пяти играх она выполнила задание на каменную кирку и в трёх — на железо.

Для основного набора я выбрала GPT-OSS с промптом v2. Он давал полные примеры длинных заданий и получал одинаковые инструкции в zero-shot и при сборе. Из 1 000 игр 710 закончились успехом, включая 152 задания на каменную кирку и 82 на железо. Серию Qwen с планировщиком рассматриваю отдельно, поскольку подсказка меняла условия сбора.

При выборе промпта результаты на этих 30 картах уже были известны. Поэтому для основного сравнения учеников я использовала 100 других, заранее отложенных карт.

<details><summary>Исходы эпизодов, формат ответа и параметры генерации</summary>

| Учитель | Промпт | Успех | Смерть | Лимит | Формат | Стол с 1 ед. дерева |
|---|---|---|---|---|---|---|
| Qwen3-8B | v1 | 8/30 · 26,7% | 17 | 5 | 5 790/6 016 · 96,2% | 85/141 |
| GPT-OSS-20B | v1 | 4/30 · 13,3% | 21 | 5 | 6 180/6 652 · 92,9% | 3194/3202 |
| GPT-OSS-20B | v2 | 21/30 · 70,0% | 7 | 2 | 2 699/3 432 · 78,6% | 5/62 |
| Qwen3-8B | v2 | 7/30 · 23,3% | 17 | 6 | 5 848/6 036 · 96,9% | 107/148 |

Последний столбец показывает число попыток поставить верстак с одной единицей древесины относительно всех попыток. В zero-shot температура равна 0. На каждом ходу у модели одна попытка. При ошибке формата агент пропускает ход (NOOP).

После правки промпта GPT-OSS чаще достигал цели, хотя доля корректно оформленных ответов снизилась с 92,9% до 78,6% (2 699 из 3 432). У GPT-OSS общий лимит на анализ и ответ составлял 1 024 токена при уровне рассуждения low. У Qwen режим thinking отключён, лимит ответа — 160 токенов. Разные условия генерации мешают выделить влияние размера модели.

</details>

<details><summary>Полный промпт v2 и наблюдение на старте игры 30000</summary>

```text
You are an agent playing Craftax. The following are the only valid actions you can take in the game, followed by a short description of each action:

NOOP: do nothing,
LEFT: move west (or turn west if blocked),
RIGHT: move east (or turn east if blocked),
UP: move north (or turn north if blocked),
DOWN: move south (or turn south if blocked),
DO: multiuse action to collect material, drink from water, eat, open a chest and hit the creature in front,
SLEEP: sleep when energy level is below maximum,
PLACE_STONE: place a stone in front,
PLACE_TABLE: place a crafting table in front (needs 2 wood),
PLACE_FURNACE: place a furnace in front (needs stone, near a table),
PLACE_PLANT: place a sapling in front on grass,
MAKE_WOOD_PICKAXE: craft a wood pickaxe with a nearby table and wood in inventory,
MAKE_STONE_PICKAXE: craft a stone pickaxe with a nearby table, wood, and stone in inventory,
MAKE_IRON_PICKAXE: craft an iron pickaxe with a nearby table and furnace, wood, stone, coal, and iron in inventory,
MAKE_WOOD_SWORD: craft a wood sword with a nearby table and wood in inventory,
MAKE_STONE_SWORD: craft a stone sword with a nearby table, wood, and stone in inventory,
MAKE_IRON_SWORD: craft an iron sword with a nearby table and furnace, wood, stone, coal, and iron in inventory,
REST: rest to recover health,
DESCEND: go down a ladder you stand on,
ASCEND: go up a ladder you stand on,
MAKE_DIAMOND_PICKAXE: craft a diamond pickaxe with a nearby table, wood and diamonds,
MAKE_DIAMOND_SWORD: craft a diamond sword with a nearby table, wood and diamonds,
MAKE_IRON_ARMOUR: craft iron armour with a nearby table and furnace, iron and coal,
MAKE_DIAMOND_ARMOUR: craft diamond armour with a nearby table and diamonds,
SHOOT_ARROW: shoot an arrow with a bow,
MAKE_ARROW: craft arrows with a nearby table, wood and stone,
CAST_FIREBALL: cast a learned fireball,
CAST_ICEBALL: cast a learned iceball,
PLACE_TORCH: place a torch in front,
DRINK_POTION_RED: drink a red potion,
DRINK_POTION_GREEN: drink a green potion,
DRINK_POTION_BLUE: drink a blue potion,
DRINK_POTION_PINK: drink a pink potion,
DRINK_POTION_CYAN: drink a cyan potion,
DRINK_POTION_YELLOW: drink a yellow potion,
READ_BOOK: read a book to learn a spell,
ENCHANT_SWORD: enchant your sword at an enchantment table,
ENCHANT_ARMOUR: enchant your armour at an enchantment table,
MAKE_TORCH: craft torches with a nearby table, wood and coal,
LEVEL_UP_DEXTERITY: spend XP on dexterity,
LEVEL_UP_STRENGTH: spend XP on strength,
LEVEL_UP_INTELLIGENCE: spend XP on intelligence,
ENCHANT_BOW: enchant your bow at an enchantment table.

These are the game achievements you can get:
1. Collect Wood
2. Place Table
3. Eat Cow
4. Collect Sapling
5. Collect Drink
6. Make Wood Pickaxe
7. Make Wood Sword
8. Place Plant
9. Defeat Zombie
10. Collect Stone
11. Place Stone
12. Eat Plant
13. Defeat Skeleton
14. Make Stone Pickaxe
15. Make Stone Sword
16. Wake Up
17. Place Furnace
18. Collect Coal
19. Collect Iron
20. Collect Diamond
21. Make Iron Pickaxe
22. Make Iron Sword
23. Make Arrow
24. Make Torch
25. Place Torch
26. Make Diamond Sword
27. Make Iron Armour
28. Make Diamond Armour
29. Enter Gnomish Mines
30. Enter Dungeon
31. Enter Sewers
32. Enter Vault
33. Enter Troll Mines
34. Enter Fire Realm
35. Enter Ice Realm
36. Enter Graveyard
37. Defeat Gnome Warrior
38. Defeat Gnome Archer
39. Defeat Orc Solider
40. Defeat Orc Mage
41. Defeat Lizard
42. Defeat Kobold
43. Defeat Troll
44. Defeat Deep Thing
45. Defeat Pigman
46. Defeat Fire Elemental
47. Defeat Frost Troll
48. Defeat Ice Elemental
49. Damage Necromancer
50. Defeat Necromancer
51. Eat Bat
52. Eat Snail
53. Find Bow
54. Fire Bow
55. Collect Sapphire
56. Learn Fireball
57. Cast Fireball
58. Learn Iceball
59. Cast Iceball
60. Collect Ruby
61. Make Diamond Pickaxe
62. Open Chest
63. Drink Potion
64. Enchant Sword
65. Enchant Armour
66. Defeat Knight
67. Defeat Archer

Game rules you must respect: moving into a tree, stone, table, water or lava does not move you but turns you to face it. DO acts on the cell you are facing. DO on a tree gives 1 wood. A crafting table costs 2 wood and must be placed on a free cell in front of you. Crafting requires a table within one cell (diagonals count). A wood pickaxe costs 1 wood; a stone pickaxe costs 1 wood and 1 stone. Stone and coal need a wood pickaxe; iron needs a stone pickaxe. Never walk into lava.
Survival: health, food, drink and energy range from 0 to 9; if food, drink or energy reaches 0 you lose health and at health 0 you die. Drink by facing water and pressing DO; eat by hitting a cow with DO until it is eaten. Sleep when energy is low and you are safe. Zombies (melee) and skeletons (arrows) attack you: when one is next to you, face it and press DO repeatedly to kill it, or walk away from it. If an action did not change your inventory or position the last few times, it does not work here: do something else.

In a moment I will present your current observation: the instruction for this episode, a local map, a legend, your inventory and HUD. Your goal is to complete the instruction as quickly as possible while staying alive.

PLAY!

You are playing Craftax. Choose one action for this turn.
Goal: Place a crafting table.

Local map (9 rows by 11 columns; north is up, east is right):
.T.....T...
..TT......S
..TT.T.T.TS
....T.....S
.....@...._
T........._
:.T......S_
::.T.....__
:~~::.::SS_

Legend: @ = you, standing on grass; . = grass; T = tree; S = stone; _ = path; : = sand; ~ = water.
Visible items: none. Visible creatures and projectiles: none. All cells are lit.

Inventory:
  Resources: wood 0, stone 0, coal 0, iron 0, diamond 0, sapphire 0, ruby 0.
  Supplies: saplings 0, torches 0, arrows 0, books 0.
  Potions: red 0, green 0, blue 0, pink 0, cyan 0, yellow 0.
  Equipment: no pickaxe, sword, bow or armour. No equipment enchantments.

HUD:
  Health 9, food 9, drink 9, energy 9, mana 9, XP 0.
  Dexterity 1, strength 1, intelligence 1. Facing north.
  Floor 0, daylight 0.8. Awake and not resting.
  Learned spells: none. Floor cleared: yes. Boss vulnerable: no.

Language observation:
You see:
- tree 2 steps north
- stone 1 step north and 5 steps east
- water 4 steps south and 3 steps west
You face grass at your front (north).
Alerts: none.

Explain your next move in English, then give exactly one Craftax action.
Use this format:
<reasoning>your reason for this move</reasoning>
<action>ACTION_NAME</action>
```

</details>

## 2. Сбор и отбор демонстраций

Оба учителя сыграли по 1 000 эпизодов на одних и тех же картах, по 200 на каждую цель. Средняя длина эпизода учитывает все исходы, включая гибель персонажа и исчерпание лимита ходов.

| Цель | Qwen + планировщик | Ходов в среднем | GPT-OSS | Ходов в среднем |
|---|---|---|---|---|
| Верстак | 200/200 · 100,0% | 6,9 | 199/200 · 99,5% | 11,1 |
| Деревянная кирка | 199/200 · 99,5% | 13,8 | 194/200 · 97,0% | 28,5 |
| Камень | 193/200 · 96,5% | 39,7 | 83/200 · 41,5% | 182,8 |
| Каменная кирка | 193/200 · 96,5% | 43,8 | 152/200 · 76,0% | 124,1 |
| Железо | 166/200 · 83,0% | 113,3 | 82/200 · 41,0% | 198,7 |

### Роль планировщика в серии Qwen

Планировщик искал путь к ресурсу по видимой части карты, запоминал пройденные клетки, учитывал инвентарь и направление взгляда. Перед каждым ходом Qwen получал маршрут и рекомендацию. Среда выполняла действие из ответа модели.

На карте 20900 дерево находится вплотную к персонажу справа. Персонаж смотрит на север, поэтому сначала должен повернуться. Ниже приведены подсказка и ответ Qwen.

```text
To place a crafting table I need 2 wood in total and have 0. The tree is adjacent to the east; pressing RIGHT turns me to face it (it blocks movement) so I can then collect wood.
```

```text
<reasoning>The tree is adjacent to the east, and facing it allows me to collect wood, which is necessary to place a crafting table.</reasoning>
<action>RIGHT</action>
```

В 34 326 из 43 506 ходов (78,9%) Qwen выбрал предложенное действие. Если персонаж бодрствовал, а действие расходилось с рекомендацией, я исключала этот ход из обучения. Ученики не видели саму подсказку, но по отобранным примерам во многом перенимали стратегию планировщика. Результат 951/1 000 относится к Qwen с планировщиком.

Первоначально планировщик обходил камень и пропускал руду за ним. После того как я разрешила прокладывать путь с добычей камня, число выполненных заданий на железо выросло со 100 до 166 из 200. В датасет вошла вторая версия всех 200 эпизодов.

### Повторные запросы и соблюдение формата

GPT-OSS получал промпт v2 без подсказок. Если ответ не удавалось разобрать, модель получала ещё две попытки при температуре 0,7. Для обучения использовался финальный ответ с объяснением и действием. Внутренний анализ модели в целевой текст не входил.

У Qwen допускалось до четырёх повторов при ошибке формата или прямом упоминании подсказки. В таблице формат оценивается по последней попытке. Это важно при сравнении с zero-shot, где повторов не было.

| Учитель | Успех | Смерть | Лимит | Медиана ходов | Повтор запроса | Формат |
|---|---|---|---|---|---|---|
| Qwen с планом | 951/1 000 · 95,1% | 16 | 33 | 18 | 4 568 | 43 506/43 506 · 100,00% |
| GPT-OSS | 710/1 000 · 71,0% | 179 | 111 | 65 | 22 113 | 108 649/109 042 · 99,64% |

У GPT-OSS задание на верстак занимало в среднем 11 ходов, на камень — 183, на железо — 199. При равном числе эпизодов длинные задания преобладали в обучающих примерах. У Qwen с планировщиком эти эпизоды короче, зато чаще содержат последние шаги к цели.

### Частота достижений и выполнение инструкции

SR достижения — доля эпизодов, в которых агент открыл его хотя бы раз. Например, на карте 20903 гибрид до PPO добыл дерево на третьем ходу, поставил верстак на 13-м, сделал деревянную кирку на 17-м, добыл камень на 162-м и изготовил каменную кирку на 172-м. Эпизод дал пять достижений и одну выполненную инструкцию.

| Достижение | Qwen · 30 | Qwen + план · 1 000 | GPT-OSS v2 · 30 | GPT-OSS · 1 000 |
|---|---|---|---|---|
| Древесина | 26/30 · 86,7% | 999/1 000 · 99,9% | 29/30 · 96,7% | 984/1 000 · 98,4% |
| Верстак | 14/30 · 46,7% | 986/1 000 · 98,6% | 28/30 · 93,3% | 952/1 000 · 95,2% |
| Деревянная кирка | 4/30 · 13,3% | 785/1 000 · 78,5% | 18/30 · 60,0% | 666/1 000 · 66,6% |
| Камень | 2/30 · 6,7% | 582/1 000 · 58,2% | 11/30 · 36,7% | 406/1 000 · 40,6% |
| Каменная кирка | 0/30 · 0,0% | 385/1 000 · 38,5% | 9/30 · 30,0% | 298/1 000 · 29,8% |
| Железо | 0/30 · 0,0% | 166/1 000 · 16,6% | 3/30 · 10,0% | 82/1 000 · 8,2% |

Верстак был конечной целью лишь в шести эпизодах из 30. С учётом промежуточных шагов GPT-OSS поставил его в 28 эпизодах. В приложении приведены все 67 достижений, включая нулевые значения.

### Проверка рассуждений учителя

До фильтрации я случайно выбрала по 200 ходов из каждой серии. Автоматическая проверка сопоставляла упомянутые в тексте расстояния, направления и ресурсы с наблюдением. Отдельно проверялось, есть ли в объяснении глагол или направление, соответствующее выбранному действию.

| Учитель | Размер выборки | Формат | Можно сверить с картой | Без противоречий | Связь с действием по словам |
|---|---|---|---|---|---|
| Qwen с планом | 200 | 200/200 · 100,0% | 141/200 · 70,5% | 126/141 · 89,4% | 200/200 · 100,0% |
| GPT-OSS | 200 | 200/200 · 100,0% | 80/200 · 40,0% | 78/80 · 97,5% | 194/200 · 97,0% |

У GPT-OSS правила смогли проверить только 80 ответов из 200. В 78 из них противоречий не нашлось. О качестве остальных 120 ответов эта оценка ничего не говорит. При просмотре отдельных ходов нашлись ошибки и у учителей, и у самой проверки.

<ul><li>Qwen указал на камень на одну клетку ниже и правее персонажа. Там было дерево.</li>
<li>GPT-OSS описал камень в четырёх клетках к северу и трёх к востоку. На карте там был песок.</li>
<li>В другом ответе GPT-OSS собирался идти на запад, но выбрал <code>RIGHT</code>.</li>
<li>В одном случае проверка ошибочно отнесла к железу координаты коровы из соседнего предложения. На карте в этой точке действительно была корова.</li></ul>

<details><summary>Наблюдения и исходные ответы GPT-OSS в этих примерах</summary>

<details><summary>Карта 20569, ход 285</summary>

```text
You are playing Craftax. Choose one action for this turn.
Goal: Collect iron.

Local map (9 rows by 11 columns; north is up, east is right):
~~~::....._
~~:c.....__
~~c......__
~::.....___
:..T.@.__SS
......_SSLS
.TB..__SSLL
...._SS___L
.T.SSSSS___

Legend: @ = you, standing on grass; ~ = water; : = sand; . = grass; _ = path; c = cow; T = tree; S = stone; L = lava; B = crafting table.
Visible items: none. Visible creatures and projectiles: cow 3 north 2 west, cow 2 north 3 west. All cells are lit.

Inventory:
  Resources: wood 0, stone 7, coal 1, iron 0, diamond 0, sapphire 0, ruby 0.
  Supplies: saplings 1, torches 0, arrows 0, books 0.
  Potions: red 0, green 0, blue 0, pink 0, cyan 0, yellow 0.
  Equipment: stone pickaxe. no sword, bow or armour. No equipment enchantments.

HUD:
  Health 4, food 6, drink 0, energy 0, mana 9, XP 0.
  Dexterity 1, strength 1, intelligence 1. Facing north.
  Floor 0, daylight 0.6. Awake and not resting.
  Learned spells: none. Floor cleared: yes. Boss vulnerable: no.

Explain your next move in English, then give exactly one Craftax action.
Use this format:
<reasoning>your reason for this move</reasoning>
<action>ACTION_NAME</action>
```

```text
<reasoning>We need iron ore. The nearest stone is 1 step south and 2 steps east, but that is stone, not iron. The only other resource we have is coal, but we need iron ore. The map shows a crafting table 2 steps south and 3 steps west, but that is not iron. We should move towards the stone to mine it for more stone, then look for iron ore. However, we already have 7 stone, enough. We should move towards the cow to get food and then look for iron ore. The cow is 3 steps north and 2 steps west. We can move north to get closer to the cow and potentially find iron ore nearby. So we move north.
</reasoning>
<action>UP</action>
```

</details>

<details><summary>Карта 20274, ход 102</summary>

```text
You are playing Craftax. Choose one action for this turn.
Goal: Collect iron.

Local map (9 rows by 11 columns; north is up, east is right):
LSSS...::~~
LSSS...::~~
SSSc....:~~
SSS.....::~
SS..T@..::~
SI.TT....::
S.........:
S.c........
S..T.......

Legend: @ = you, standing on grass; L = lava; S = stone; . = grass; : = sand; ~ = water; c = cow; T = tree; I = iron.
Visible items: none. Visible creatures and projectiles: cow 2 north 2 west, cow 3 south 3 west. All cells are lit.

Inventory:
  Resources: wood 3, stone 0, coal 0, iron 0, diamond 0, sapphire 0, ruby 0.
  Supplies: saplings 0, torches 0, arrows 0, books 0.
  Potions: red 0, green 0, blue 0, pink 0, cyan 0, yellow 0.
  Equipment: wooden pickaxe. no sword, bow or armour. No equipment enchantments.

HUD:
  Health 9, food 6, drink 5, energy 6, mana 9, XP 0.
  Dexterity 1, strength 1, intelligence 1. Facing south.
  Floor 0, daylight 0.9. Awake and not resting.
  Learned spells: none. Floor cleared: yes. Boss vulnerable: no.

Explain your next move in English, then give exactly one Craftax action.
Use this format:
<reasoning>your reason for this move</reasoning>
<action>ACTION_NAME</action>
```

```text
<reasoning>We need iron, but we lack a stone pickaxe. The nearest stone block is to the west. We can turn west and walk to it to mine stone with our wood pickaxe, then later craft a stone pickaxe to mine the iron.</reasoning>
<action>RIGHT</action>
```

</details>

<details><summary>Карта 20534, ход 52</summary>

```text
You are playing Craftax. Choose one action for this turn.
Goal: Collect iron.

Local map (9 rows by 11 columns; north is up, east is right):
~~::::::::S
~~:::....:S
::::.......
::.........
:..B.@.....
........T..
......TTT..
...........
._.........

Legend: @ = you, standing on grass; ~ = water; : = sand; S = stone; . = grass; B = crafting table; T = tree; _ = path.
Visible items: none. Visible creatures and projectiles: none. All cells are lit.

Inventory:
  Resources: wood 0, stone 0, coal 0, iron 0, diamond 0, sapphire 0, ruby 0.
  Supplies: saplings 0, torches 0, arrows 0, books 0.
  Potions: red 0, green 0, blue 0, pink 0, cyan 0, yellow 0.
  Equipment: wooden pickaxe. no sword, bow or armour. No equipment enchantments.

HUD:
  Health 9, food 8, drink 7, energy 8, mana 9, XP 0.
  Dexterity 1, strength 1, intelligence 1. Facing south.
  Floor 0, daylight 1.0. Awake and not resting.
  Learned spells: none. Floor cleared: yes. Boss vulnerable: no.

Explain your next move in English, then give exactly one Craftax action.
Use this format:
<reasoning>your reason for this move</reasoning>
<action>ACTION_NAME</action>
```

```text
<reasoning>We need stone to craft a stone pickaxe, which is required to mine coal and iron. The nearest stone is 4 tiles north and 3 tiles east. We are facing south, so the first step is to move north.</reasoning>
<action>UP</action>
```

</details>

</details>

### Фильтрация обучающих примеров

<b>GPT-OSS.</b> Из 109 042 ходов исключены 393 ответа с ошибкой формата, 3 438 с противоречиями или совпадениями с шаблоном и 1 315 длиннее 600 байт. Фильтр различал намерение накопить две единицы древесины и утверждение, что они уже есть. Из 103 896 оставшихся пар 83 984 вошли в обучение, 10 028 в валидацию и 9 884 в тест.

<b>Qwen.</b> Из 43 506 ходов исключены 7 768 расхождений с рекомендацией, 1 278 упоминаний подсказки и 2 249 противоречий или совпадений с шаблоном. В обучение вошла 26 321 пара, в валидацию 2 924, в тест 2 966. В обеих сериях сохранены исходные формулировки ответов учителя.

### Разбиение данных и игровая валидация на 200 картах

В обеих сериях разбиение по картам одинаковое. Для обучения использованы демонстрации на 800 картах. Ещё на 100 картах я выбирала веса по минимальной ошибке предсказания ответа учителя. Последние 100 карт отложены для итоговой игры агента, по 20 на цель.

Ошибка предсказания показывает, насколько точно ученик повторяет учителя. В игре неверный ход меняет все последующие наблюдения. Чтобы оценить последствия таких ошибок, для серии GPT-OSS я выделила ещё <b>200 карт вне демонстраций</b>, по 40 на цель. На них сравнивала фильтры, способы разбиения карты и длительность PPO.

Эти 200 карт использовались для подбора настроек. Итоговые результаты приведены отдельно на 30 картах из zero-shot и на 100 отложенных картах. До и после PPO каждая модель играла на одних и тех же картах.

### Вклад проигранных эпизодов

На одних победах GPT-OSS модель GPT-2 выполнила 50 заданий из 200. После возврата проверенных ходов из всех игр результат вырос до 123. Одновременно выборка увеличилась с 29 207 до 85 058 примеров, а число обновлений почти утроилось.

Чтобы отделить влияние отбора от объёма данных, я сравнила две выборки по 35 273 хода. В каждом запуске было 8 816 обновлений. При случайном отборе GPT-2 выиграла <b>81 игру из 200</b>. На победах и фрагментах проигрышей до последнего полезного достижения — <b>119 из 200</b>. Из 38 дополнительных побед 30 пришлись на камень и каменную кирку.

Даже если агент погиб в поисках железа, путь до добычи камня остаётся полезным примером. В основной серии обе модели получили проверенные ходы из всех игр с общим лимитом ответа в 600 байт. [Варианты отбора и результаты](https://github.com/AnastasiayA26/CL-AT-Craftax/blob/main/results/sampling/README.md).

## 3. Предобучение малых языковых моделей

Все модели обучались с нуля. На вход поступал английский текст, составленный до выполнения хода. Он содержал цель, символьную карту с легендой, инвентарь и состояние персонажа. Модель должна была продолжить текст рассуждением и действием учителя. В основном сравнении внутри каждой серии ученики видели одни и те же примеры.

### Архитектуры

<ul><li><b>GPT-2.</b> Шесть слоёв, ширина 256, восемь голов внимания. Токенизатор BPE обучен на байтах тренировочного корпуса. Модель предсказывает следующий токен из фиксированного словаря размером 2 048.</li>
<li><b>H-Net.</b> Энкодер Mamba-2 строит представление каждого байта. Роутер определяет границы фрагментов (чанков), центральная сеть обрабатывает чанки, декодер генерирует ответ по байтам. CUDA-расширение не собралось, поэтому я реализовала модель на PyTorch с алгоритмом SSD.</li>
<li><b>Гибрид GPT-2 + H-Net.</b> Чанки обрабатывают блоки GPT-2. Байтовый вход, роутер и декодер устроены как у H-Net. Так можно сравнить два способа разбиения текста при сходном устройстве центральной сети.</li></ul>

### Разбиение карты на клетки

Для выбора хода важно расстояние от персонажа <code>@</code> до ресурса. Я сравнила свободное разбиение карты с вариантом, где каждая клетка образует отдельный чанк и получает координаты строки и столбца. Вне карты роутер по-прежнему выбирает границы сам.

### Границы на одном и том же входе

Чтобы исключить разницу в игровых ходах, я подала всем трём ученикам Qwen до PPO начальное наблюдение с карты 30000 и один ответ GPT-2. Черта отмечает начало токена или чанка, <code>·</code> обозначает пробел, обычная точка на карте — траву.

![Границы токенов и чанков на одном игровом ходу](results/qwen/token-boundaries.svg)

В строке <code>.....@...._</code> GPT-2 выделила два токена. В первый вошли десять символов вместе с персонажем, во второй — последний символ. У H-Net и гибрида все 11 границ клеток заданы в коде. Зато в инструкции H-Net объединила <code>crafting table</code> в один чанк, а гибрид разделил даже слово <code>table</code>.

<details><summary>Подсчёт границ на карте 30000</summary>

Полный текст обработан с опубликованными весами серии Qwen на CPU в FP32. Фрагменты на рисунке могут начинаться внутри чанка. В подсчёт входит перевод строки после входа, завершающий токен ответа исключён. GPT-2 использовала 330 токенов на входе и 51 на выходе. У H-Net на этих участках начинались 358 и 44 чанка, у гибрида — 360 и 48. На 99 клеток карты и девять переводов строки приходится 108 обязательных границ.

[Позиции границ](https://github.com/AnastasiayA26/CL-AT-Craftax/blob/main/results/qwen/boundaries.json) · [Расчёт по весам](https://github.com/AnastasiayA26/CL-AT-Craftax/blob/main/scripts/trace_boundaries.py)

</details>

### Влияние границ и координат на игру

После восьми эпох на данных GPT-OSS гибрид со свободным разбиением выполнил 34 задания из 200 (17%), с отдельными клетками и координатами — 72 (36%). Для дальнейших опытов я выбрала второй вариант. Вклад координат и границ по отдельности оценить нельзя. Различалось и число параллельных игр при проверке (64 и 100), что при случайном выборе действий могло повлиять на отдельные исходы.

<details><summary>Роутер, степень сжатия и функция потерь</summary>

Роутер сравнивает проекции соседних векторов. При вероятности границы от 0,5 начинается новый чанк. После центральной сети модель сглаживает представления, возвращает их к позициям байтов и складывает с выходом энкодера. В самостоятельной H-Net центральная сеть использует RMSNorm, вращательные позиционные представления и SwiGLU.

На 10 028 валидационных парах после восьми эпох свободное разбиение давало в среднем 3,61 байта на чанк входа и 6,74 на чанк ответа. С отдельными клетками и координатами значения снизились до 3,12 и 4,19. Более сильное сжатие сопровождалось меньшим числом побед. После второго этапа у гибрида с координатами получилось 3,07 и 4,27 байта соответственно.

К средней кросс-энтропии ответа добавлялась кросс-энтропия входа с весом 0,1. Для байтовых моделей в функцию потерь также входил ratio loss с весом 0,03 и целью N = 4. Оптимизатор AdamW, размер батча 32, максимальная скорость обучения 0,0015, прогрев 300 шагов, затем косинусное снижение. Словарь GPT-2 основной серии зафиксирован до введения ограничения в 600 байт.

</details>

### Влияние продолжительности предобучения

После восьми эпох на данных GPT-OSS гибрид отставал от GPT-2 на 41 победу из 200. Обе модели продолжили обучение ещё восемь эпох на тех же примерах. Для второго этапа я выбрала у каждой модели чекпойнт с минимальной ошибкой на валидации.

| Демонстрации | Ученик | 8 эпох · 30 карт | 16 эпох · 30 карт | 8 эпох · 100 карт | 16 эпох · 100 карт |
|---|---|---|---|---|---|
| Qwen | GPT-2 | 25/30 | — | 74/100 | — |
| Qwen | H-Net | 21/30 | 23/30 | 68/100 | 78/100 |
| Qwen | Гибрид | 17/30 | 20/30 | 68/100 | 69/100 |
| GPT-OSS | GPT-2 | 19/30 | 13/30 | 52/100 | 53/100 |
| GPT-OSS | Гибрид | 10/30 | 23/30 | 39/100 | 50/100 |

На 200 валидационных картах отставание сократилось до семи побед. Гибрид улучшил результат с 72 до 116, GPT-2 — со 113 до 123. На 100 отложенных картах гибрид прибавил 11 побед (с 39 до 50), GPT-2 — одну (с 52 до 53).

### Кривые обучения

По горизонтали — эпоха, по вертикали — средняя ошибка предсказания ответа учителя (resp_ce). Для каждого целевого элемента берётся минус натуральный логарифм его вероятности. Например, при вероятности 0,1 ошибка равна 2,30, при 0,8 — 0,22. Сначала берётся среднее по позициям ответа в батче без дополнения до общей длины, затем по записанным батчам. Вспомогательные слагаемые за вход и границы чанков в эти линии не входят.

#### Демонстрации GPT-OSS

![Ошибка GPT-2 и гибрида при предобучении на данных GPT-OSS](results/pretraining/loss.svg)

На графиках показана средняя ошибка ответа по сохранённым обучающим батчам и ошибка на валидации в конце каждой эпохи. У GPT-2 минимум второго этапа пришёлся на 15-ю эпоху, у гибрида — на 16-ю. К концу обучения разрыв между кривыми у обеих моделей вырос. Сравнивать абсолютные значения между моделями нельзя, поскольку у GPT-2 ошибка рассчитана на BPE-токен, у гибрида — на байт.

<b>Почему первая точка Train выше Validation.</b> У GPT-2 это 1,184 и 0,850. В Train попадает каждый 50-й батч, в том числе в начале эпохи, пока модель только учится. Validation рассчитывается уже обновлённой моделью в конце эпохи на полных батчах. Для сопоставимой оценки можно в конце эпохи прогнать один чекпойнт по фиксированной части train и всей validation.

<b>Почему скачок после загрузки лучших весов.</b> Между эпохами 8 и 9 Validation у GPT-2 выросла с 0,598 до 0,708, у гибрида с 0,158 до 0,190. При загрузке тех же весов до первого обновления ожидается прежняя ошибка при одинаковом режиме проверки. Такой точки в журнале нет. Девятая точка снята спустя 2 624 обновления. AdamW и расписание скорости обучения были созданы заново. Чтобы проверить роль перезапуска, нужно замерить ошибку сразу после загрузки и сравнить с продолжением из полного состояния оптимизатора.

![Предобучение учеников Qwen](results/curves/pretraining/qwen.svg)

<b>Что видно в серии Qwen.</b> У H-Net с восьмой по шестнадцатую эпоху Train снизилась с 0,0278 до 0,0181, а Validation выросла с 0,0572 до 0,0590. Это признак возможного переобучения. У гибрида на тех же данных Validation снизилась с 0,0594 до 0,0543. Для GPT-2 есть только восемь эпох. Для выбора момента остановки стоит сопоставить ошибку действия отдельно от объяснения и долю выполненных заданий на валидационных картах.

Низкая ошибка на байт не означает, что агент хорошо играет. При предобучении модель знает правильную предыдущую часть ответа. В игре она продолжает собственный текст и может попасть в незнакомое состояние. Для сравнения токенизаторов на одном тексте можно делить сумму отрицательных логарифмов вероятностей ответа на его длину в байтах и на ln(2).

<details><summary>Параметры, вычислительные затраты и выбор весов</summary>

#### Демонстрации Qwen с планировщиком

| Модель | Параметров | Примеров | Байты | Обновления | Часы | Лучшая эпоха | CE ответа |
|---|---|---|---|---|---|---|---|
| GPT-2, этап I | 5 525 504 | 26 321 | 277 616 656 | 6 576 | 0,21 | 7 | 0,21125 |
| H-Net, этап I | 5 924 112 | 26 321 | 277 616 656 | 6 576 | 0,62 | 7 | 0,05604 |
| H-Net, этап II | 5 924 112 | 26 321 | 555 233 399 | 13 152 | 1,01 | 6 | 0,05509 |
| Гибрид, этап I | 6 563 856 | 26 321 | 277 616 656 | 6 576 | 0,63 | 7 | 0,05907 |
| Гибрид, этап II | 6 563 856 | 26 321 | 555 233 399 | 13 152 | 1,01 | 7 | 0,05352 |

#### Демонстрации GPT-OSS без планировщика

| Модель | Параметров | Примеров | Байты | Обновления | Часы | Лучшая эпоха | CE ответа |
|---|---|---|---|---|---|---|---|
| GPT-2, этап I | 5 525 504 | 83 984 | 943 535 005 | 20 992 | 0,52 | 8 | 0,59786 |
| Гибрид, свободные границы | 6 477 840 | 83 984 | 943 535 005 | 20 992 | 1,46 | 8 | 0,16578 |
| Гибрид, этап I | 6 563 856 | 83 984 | 943 535 005 | 20 992 | 1,28 | 8 | 0,15846 |
| GPT-2, этап II | 5 525 504 | 83 984 | 1 887 069 149 | 41 984 | 0,90 | 7 | 0,58809 |
| Гибрид, этап II | 6 563 856 | 83 984 | 1 887 069 149 | 41 984 | 2,65 | 8 | 0,15142 |
| Гибрид, кирка ×2 | 6 563 856 | 83 984 | 941 313 894 | 20 992 | 1,20 | 8 | 0,16945 |

Число параметров исключает вспомогательную голову. Объём текста в байтах UTF-8 учитывает повторное чтение по эпохам. Для второго этапа затраты указаны с начала обучения, лучшая эпоха — внутри этапа. Время зависит от параллельной нагрузки на сервере. CE обозначает кросс-энтропию ответа.

</details>

<details><summary>Удвоенная частота примеров изготовления деревянной кирки</summary>

На 373 картах с тремя самыми длинными заданиями нашлось 10 335 ходов от установки верстака до изготовления деревянной кирки. Я обучила ещё один гибрид с нуля, дважды за эпоху показывая эти ходы при прежнем числе обновлений. За восемь эпох он выиграл 65 игр из 200 против 72 у исходного гибрида. На деревянной кирке результат снизился с 30 до 22 из 40, ошибка ответа на валидации выросла с 0,15846 до 0,16945. Этот вариант я не стала дообучать с PPO.

</details>

## 4. Результаты на демонстрациях Qwen

### Сравнение трёх архитектур после восьми эпох

Выборка содержала 26 321 пример Qwen с планировщиком. Каждая модель получила 6 576 обновлений. При проверке ученики играли самостоятельно. Последние два столбца относятся к заданиям на 100 отложенных картах.

| Ученик | Параметров | Обновлений | 30 карт | 100 карт | Каменная кирка | Железо |
|---|---|---|---|---|---|---|
| GPT-2 | 5 525 504 | 6 576 | 25/30 · 83,3% | 74/100 · 74,0% | 13/20 | 6/20 |
| H-Net | 5 924 112 | 6 576 | 21/30 · 70,0% | 68/100 · 68,0% | 11/20 | 3/20 |
| Гибрид | 6 563 856 | 6 576 | 17/30 · 56,7% | 68/100 · 68,0% | 11/20 | 5/20 |

При равной длительности обучения лидировала GPT-2 с 74 победами из 100 против 68 у обеих байтовых моделей. Ещё восемь эпох дали H-Net десять дополнительных побед, гибриду одну. У GPT-2 ошибка на валидации выросла с 0,21125 до 0,21662, поэтому для PPO я взяла веса первого этапа. Сравнение 78 побед H-Net и 74 побед GPT-2 уже включает разницу в длительности обучения.

<details><summary>Изменения состава выборки Qwen</summary>

Зеркальные отражения карт в первой выборке улучшили результат GPT-2 с 72 до 74 побед из 100. После исправления маршрута к железу те же 74 победы получились без отражений. Добавление во вход восьми предыдущих действий дало 64 победы, дополнительные примеры выживания — 65.

В другой выборке на каждую короткую цель пришлось по 60 игр, на каменную кирку и железо — по 310. GPT-2 выиграла 79 игр из 100, H-Net — 78, гибрид — 52. GPT-2 при этом прошла два этапа вместо одного, поэтому вклад изменения пропорций в её результат остаётся неясным. Для PPO я оставила равномерную выборку.

</details>

### Результаты PPO на 100 отложенных картах

Каждый запуск получил 24 576 шагов среды. До и после PPO на каждую цель приходилось по 20 попыток.

| Ученик | Верстак | Деревянная кирка | Камень | Каменная кирка | Железо | Всего | Смерть | Лимит |
|---|---|---|---|---|---|---|---|---|
| GPT-2 | 19/20 | 19/20 | 17/20 | 13/20 | 6/20 | 74/100 · 74,0% | 16 | 10 |
| GPT-2 + PPO | 19/20 | 19/20 | 16/20 | 16/20 | 5/20 | 75/100 · 75,0% | 14 | 11 |
| H-Net | 19/20 | 20/20 | 19/20 | 15/20 | 5/20 | 78/100 · 78,0% | 13 | 9 |
| H-Net + PPO | 19/20 | 20/20 | 18/20 | 13/20 | 6/20 | 76/100 · 76,0% | 14 | 10 |
| Hybrid | 19/20 | 20/20 | 17/20 | 9/20 | 4/20 | 69/100 · 69,0% | 18 | 13 |
| Hybrid + PPO | 19/20 | 20/20 | 16/20 | 10/20 | 8/20 | 73/100 · 73,0% | 15 | 12 |
| Hybrid + PPO + ratio | 19/20 | 19/20 | 18/20 | 6/20 | 4/20 | 66/100 · 66,0% | 15 | 19 |

У H-Net результат снизился с 78 до 76 побед. На железе модель выиграла на одну игру больше, на камне — на одну меньше, на каменной кирке — на две меньше. На 30 картах разница составила одну игру (23 и 22). Этого мало для вывода об устойчивом ухудшении.

GPT-2 выиграла 75 игр вместо 74. На каменной кирке она прибавила три победы, на камне и железе потеряла по одной.

У гибрида весь прирост с 69 до 73 побед объясняется железом (с 4 до 8). С дополнительным ratio loss итог составил 66 побед. На железе агент исчерпал лимит ходов в 12 играх из 20 против четырёх при обычном PPO.

<details><summary>Результаты на 30 картах, по шесть попыток на цель</summary>

| Ученик | Верстак | Деревянная кирка | Камень | Каменная кирка | Железо | Всего | Смерть | Лимит |
|---|---|---|---|---|---|---|---|---|
| GPT-2 | 6/6 | 5/6 | 6/6 | 5/6 | 3/6 | 25/30 · 83,3% | 3 | 2 |
| GPT-2 + PPO | 6/6 | 5/6 | 4/6 | 6/6 | 1/6 | 22/30 · 73,3% | 7 | 1 |
| H-Net | 6/6 | 5/6 | 4/6 | 4/6 | 4/6 | 23/30 · 76,7% | 5 | 2 |
| H-Net + PPO | 6/6 | 5/6 | 3/6 | 6/6 | 2/6 | 22/30 · 73,3% | 4 | 4 |
| Hybrid | 6/6 | 5/6 | 3/6 | 5/6 | 1/6 | 20/30 · 66,7% | 5 | 5 |
| Hybrid + PPO | 6/6 | 4/6 | 6/6 | 3/6 | 3/6 | 22/30 · 73,3% | 6 | 2 |
| Hybrid + PPO + ratio | 6/6 | 5/6 | 5/6 | 5/6 | 1/6 | 22/30 · 73,3% | 4 | 4 |

</details>

<details><summary>Параметры PPO и число завершённых игр в серии Qwen</summary>

За цикл агент собирал по 16 ходов в 64 параллельных играх. В первых четырёх циклах из 24 обучалась только голова оценки ценности над скрытым состоянием модели. Градиент ошибки ценности не передавался в языковую модель. Коэффициент KL-штрафа за отклонение от предобученной политики равен 0,05. Награда и завершение эпизода описаны в разделе 5. Для ratio loss λ = 0,03 и N = 4. Помимо трёх запусков из задания, в этой серии я проверила PPO для самостоятельной H-Net.

| Модель | Обновления | Шаги среды | Завершено игр | Часы |
|---|---|---|---|---|
| GPT-2 | 24 | 24 576 | 284 | 0,20 |
| H-Net | 24 | 24 576 | 408 | 1,20 |
| Гибрид | 24 | 24 576 | 291 | 0,89 |
| Гибрид + ratio loss | 24 | 24 576 | 291 | 0,88 |

</details>

## 5. Эксперименты с PPO

В серии Qwen на обновление приходилось 1 024 хода. Одна попытка добыть железо занимала в среднем больше сотни ходов, поэтому в буфер попадало мало полных цепочек. Для основной серии я увеличила объём буфера до 16 384 переходов и выделила критику отдельную сеть. Одновременно изменились демонстрации и общий бюджет, так что по разнице результатов между сериями оценить вклад одного критика нельзя.

### Награда и бюджет взаимодействий

Выполнение инструкции приносит +1, каждое впервые открытое промежуточное достижение на пути к цели — ещё +0,2. Для железа поощряются древесина, верстак, деревянная кирка, камень и каменная кирка. Для верстака промежуточная награда есть только за древесину. При ошибке формата агент получает −0,1 и пропускает ход. Отдельных штрафов за смерть и время нет.

GPT-2 и обе версии гибрида получили по 229 376 шагов среды с одинаковыми целями и лимитом в 300 ходов на эпизод. У всех трёх запусков совпадала инициализация критика. Оба гибрида начинали с одного чекпойнта и обновляли одни и те же параметры, включая роутер.

<details><summary>Критик, буфер и обновление PPO</summary>

Критик — MLP 54 → 64 → 64 → 1 с Tanh. Его признаки описывают цель, инвентарь, состояние персонажа, видимые ресурсы, угрозы и долю прошедшего времени. Счётчик шагов доступен только критику. В исходных запусках оценка вызывалась после генерации ответа, но до выполнения действия. Критик получал сохранённое наблюдение без ответа модели. В опубликованном коде он оценивает то же наблюдение перед генерацией.

Один цикл охватывает по 128 шагов в 128 средах. Для каждой позиции буфера преимущество рассчитывается обратным проходом по траектории. На границе эпизода вклад следующего состояния обнуляется. Если игра продолжается за пределами буфера, используется прогноз критика для последнего состояния.

```text
δₜ = rₜ + γ (1 − doneₜ) V(sₜ₊₁) − V(sₜ)
Aₜ = δₜ + γ λ (1 − doneₜ) Aₜ₊₁
```

Для политики использованы нормированные оценки GAE с γ = 0,99 и λ = 0,95, для целевых значений критика λ = 1. В первых двух циклах из 14 обучался только критик. Далее на один буфер приходилось четыре прохода критика и до двух проходов политики. Скорости обучения — 0,001 и 0,00002 соответственно, размер мини-батча 256. Каждый цикл начинался со сбора нового опыта.

Рассуждение и действие образуют единый ответ. При сборе сохраняется сумма логарифмов вероятностей его токенов. При обновлении модель пересчитывает её на том же входе и ответе с теми же правилами генерации. Экспонента разности сумм даёт отношение вероятностей. В PPO использованы clipping с ε = 0,2 и dual clip 3 для отрицательных преимуществ. В основной серии KL-штраф отключён.

| Модель | Завершено игр | Обновления политики | Часы | EV критика | Байт / чанк |
|---|---|---|---|---|---|
| GPT-2 | 1 922 | 1 536 | 1,43 | 0,558 | — |
| Гибрид | 1 900 | 1 536 | 5,59 | 0,542 | 3,199 |
| Гибрид + ratio loss | 1 885 | 1 536 | 5,52 | 0,533 | 3,226 |

EV — доля дисперсии целевых возвратов, которую критик объясняет на последнем буфере. Размер чанка усреднён по микробатчам последнего обновления с учётом обязательных границ карты. Время из журналов зависит от параллельной нагрузки на сервере.

</details>

### Регуляризация частоты границ

При предобучении гибрида ratio loss задавал целевое сжатие в четыре байта на чанк. В обычном PPO я убрала этот член, в третьем запуске сохранила <b>0,03 × L<sub>ratio</sub></b>. Сравнение этих запусков позволяет оценить, меняются ли размер чанка и доля выполненных заданий при сохранении регуляризатора.

<details><summary>Формула ratio loss и маска</summary>

В формуле из § 2.3.2 статьи H-Net величина F обозначает фактическую долю границ, G — среднюю вероятность границы. Целевое сжатие N = 4.

```text
Lᵣₐₜᵢₒ = N / (N − 1) × [(N − 1)FG + (1 − F)(1 − G)]
```

Регуляризатор вычисляется с градиентами на текущих микробатчах входов и ответов. Маска исключает паддинг и принудительные границы карты. Коэффициент регуляризатора λ = 0,03 независим от λ = 0,95 в GAE.

</details>

### Динамика PPO

<b>Как читать четыре кривые.</b> По горизонтали показан номер цикла. Сначала агент играет с текущими весами, затем обучается на собранных ходах. Поэтому награда в точке k получена до обновления весов этого цикла. В следующем цикле используются новые ходы. Награду стремятся увеличить, ошибку прогноза критика уменьшить. Обе величины могут колебаться при смене игровых ситуаций.

В таблицах ниже разобран гибрид с обычным PPO. Завершённые игры — эпизоды, закончившиеся в пределах цикла, включая смерти и лимит. Первые две цели — верстак и деревянная кирка. Число побед берётся из завершённых игр. Сумма за буфер равна числу побед плюс 0,2 за каждую новую подцель минус 0,1 за ошибку формата. Число подцелей восстановлено из этого равенства. В сумму входят и ходы незавершённых игр. Делитель — все ходы буфера.

#### Ученики GPT-OSS · 16 384 хода за цикл

![Награда, ошибки и энтропия учеников GPT-OSS](results/curves/ppo/gpt-oss.svg)

| Цикл | Завершённые игры | Верстак или деревянная кирка | Победы | Подцели | Ошибки формата | Сумма | За ход |
|---|---|---|---|---|---|---|---|
| 1 | 111 | 88 | 101 | 465 | 54 | 188,6 | 0,01151 |
| 2 | 85 | 30 | 54 | 210 | 57 | 90,3 | 0,00551 |
| 6 | 112 | 47 | 64 | 300 | 70 | 117,0 | 0,00714 |
| 14 | 163 | 68 | 126 | 449 | 37 | 212,1 | 0,01295 |

<b>Почему сначала спад, а затем рост.</b> За первый цикл гибрид получил 101 + 0,2 × 465 − 0,1 × 54 = 188,6. В расчёте на один ход это 188,6 / 16 384 = 0,01151. Во втором цикле сумма составила 90,3, то есть 0,00551 за ход. В обоих циклах менялся только критик. Из 111 завершённых игр в первом цикле 88 приходились на две короткие цели. Во втором их было 30 из 85. Доля быстрых завершений упала, побед стало 54 вместо 101. Это объясняет часть спада. Для точного разделения причин нужны награды каждого хода с привязкой к цели и возрасту эпизода.

В 14-м цикле агент одержал 126 побед, средняя награда выросла до 0,01295. На фиксированных 100 картах успех того же гибрида вырос с 50 до 72 игр. Чтобы отделить эффект обучения от смены карт внутри буфера, стоит проверять промежуточные веса на одинаковых валидационных картах.

<b>Какую ошибку критика строить.</b> В этой серии отдельная сеть минимизирует средний квадрат разности прогноза и целевого возврата. В график идёт critic_loss. Значение vf относится к вспомогательной голове языковой модели, исключённой из функции обучения при отдельном критике. В последнем цикле у гибрида critic_loss = 0,0540, тогда как vf = 0,3133. Рост второй величины нельзя трактовать как ухудшение обучаемого критика. Для дополнительного эксперимента H-Net записано только семь циклов.

#### Ученики Qwen · 1 024 хода за цикл

![Награда, ошибки и энтропия учеников Qwen](results/curves/ppo/qwen.svg)

| Цикл | Завершённые игры | Верстак или деревянная кирка | Победы | Подцели | Ошибки формата | Сумма | За ход |
|---|---|---|---|---|---|---|---|
| 1 | 30 | 23 | 30 | 151 | 1 | 60,1 | 0,05869 |
| 4 | 15 | 7 | 14 | 44 | 10 | 21,8 | 0,02129 |
| 10 | 1 | 0 | 0 | 19 | 8 | 3,0 | 0,00293 |
| 22 | 16 | 7 | 14 | 47 | 6 | 22,8 | 0,02227 |
| 24 | 10 | 4 | 6 | 34 | 17 | 11,1 | 0,01084 |

<b>Почему у гибрида такой высокий старт.</b> В первом цикле из 64 параллельных игр завершились 30. Все они успешны, из них 23 на первые две цели. В десятом цикле завершилась всего одна попытка на железо, без победы. Агент всё же получил суммарно 3,0 за 1 024 хода с учётом подцелей и штрафов. В 22-м цикле было 14 побед, в 24-м — 6. Отсюда часть колебаний награды. При коротком буфере из 16 ходов на среду длинная игра часто пересекает границу цикла.

<b>Почему ошибка критика падает и растёт.</b> Здесь обучается голова ценности, поэтому используется vf. В первых четырёх циклах обучается только она, без ограничения изменения прогноза. У гибрида ошибка падает с 0,247 до 0,049. Дальше включается актор, а для критика берётся большая из двух квадратичных ошибок — обычной и с ограничением изменения прогноза. К десятому циклу показатель равен 0,0074, к двадцатому — 0,0397. Могли измениться разброс будущих наград и состав состояний. Для проверки нужно сопоставить дисперсию возвратов и ошибку на фиксированных состояниях.

#### Потери политики, энтропия и KL

Policy loss — среднее взятой с обратным знаком оценки выигрыша с ограничением отношения вероятностей. Преимущества нормируются для нового буфера, поэтому потери могут быть положительными, отрицательными или около нуля. Энтропия — среднее значение −Σ p ln p по позициям ответа. Она отражает неопределённость выбора текстового элемента. У GPT-2 и байтовых моделей разные словари, поэтому для сравнения поведения полезнее отдельно измерить распределение игровых команд.

KL помогает оценить, насколько изменилась политика. Для всего ответа складываются логарифмы вероятностей объяснения и действия. Если d — разность новой и старой сумм, журнал усредняет exp(min(d, 20)) − 1 − d. У GPT-2 на третьем цикле основной серии средняя оценка достигла 4 343,53 при среднем медиан мини-батчей около 0,018. Редкие большие положительные разности резко повышают среднее. Критерий остановки сравнивает среднее последних четырёх медиан с 0,5 и может пропустить такие выбросы. Следующий тест — проверить совпадение вероятностей до первого обновления, затем разобрать выбросы по длине ответа и маске. Причина конкретных выбросов пока не установлена.

#### Качество прогноза и размер чанка у гибрида GPT-OSS

Объяснённая дисперсия равна 1 − Var(возврат − прогноз) / Var(возврат). Значение около нуля означает, что разброс остатка почти равен разбросу самих возвратов. Размер чанка — число байтов, делённое на число чанков с последующим усреднением по микробатчам. В эту метрику входят обязательные границы клеток, исключённые из ratio loss. Поэтому среднее около 3,2 совместимо с ориентиром 4 на свободных позициях.

Верхний график показывает качество прогноза критика. На нижнем размер чанка рассчитан по входу и ответу вместе, включая обязательные границы карты.

![Критик и сжатие у гибрида во время PPO](results/ppo/diagnostics.svg)

К последнему обновлению критик объяснял 54,2% дисперсии возвратов при обычном PPO и 53,3% с ratio loss. Средний размер чанка различался менее чем на 0,03 байта (3,199 и 3,226 соответственно).

## 6. Результаты на демонстрациях GPT-OSS

GPT-2 и гибрид прошли два этапа предобучения на одинаковых 83 984 примерах. До PPO у обеих версий гибрида один общий результат, поскольку они стартовали с одного чекпойнта.

### Игровая валидация на 200 картах

| Ученик | 8 эпох | После двух этапов | После PPO | Δ от PPO |
|---|---|---|---|---|
| GPT-2 | 113/200 · 56,5% | 123/200 · 61,5% | 144/200 · 72,0% | +10,5 п.п. |
| Гибрид | 72/200 · 36,0% | 116/200 · 58,0% | 148/200 · 74,0% | +16,0 п.п. |
| Гибрид с ratio loss | 72/200 · 36,0% | 116/200 · 58,0% | 141/200 · 70,5% | +12,5 п.п. |

Обычный PPO дал гибриду 32 дополнительные победы. Из них 14 пришлись на каменную кирку, десять на камень, семь на железо и одна на верстак. GPT-2 прибавила 21 победу.

<b>Два результата GPT-2 на валидации.</b> В предварительном запуске на 85 058 примерах без общего ограничения длины ответа модель получила 155/200 (77,5%). В основном сравнении с гибридом — 144/200 (72%). Помимо лимита в 600 байт изменился набор для выбора весов по ошибке ответа.

### Итоговая проверка на 30 и 100 картах

![Результаты до и после PPO](results/ppo/comparison.svg)

| Модель | Валидация · 200 | Тест · 30 | Отложенные · 100 |
|---|---|---|---|
| GPT-2 | 123/200 · 61,5% | 13/30 · 43,3% | 53/100 · 53,0% |
| GPT-2 + PPO | 144/200 · 72,0% | 23/30 · 76,7% | 66/100 · 66,0% |
| Hybrid | 116/200 · 58,0% | 23/30 · 76,7% | 50/100 · 50,0% |
| Hybrid + PPO | 148/200 · 74,0% | 21/30 · 70,0% | 72/100 · 72,0% |
| Hybrid + PPO + ratio | 141/200 · 70,5% | 23/30 · 76,7% | 67/100 · 67,0% |

### Вклад отдельных заданий в результат гибрида

![Какие задания дали гибриду 22 дополнительные победы](results/ppo/hybrid-goals.svg)

<details><summary>Результаты по пяти целям на 100 отложенных картах</summary>

| Ученик | Верстак | Деревянная кирка | Камень | Каменная кирка | Железо | Всего | Смерть | Лимит |
|---|---|---|---|---|---|---|---|---|
| GPT-2 | 19/20 | 18/20 | 6/20 | 7/20 | 3/20 | 53/100 · 53,0% | 33 | 14 |
| GPT-2 + PPO | 19/20 | 19/20 | 9/20 | 14/20 | 5/20 | 66/100 · 66,0% | 23 | 11 |
| Hybrid | 19/20 | 20/20 | 3/20 | 5/20 | 3/20 | 50/100 · 50,0% | 34 | 16 |
| Hybrid + PPO | 19/20 | 19/20 | 11/20 | 14/20 | 9/20 | 72/100 · 72,0% | 21 | 7 |
| Hybrid + PPO + ratio | 19/20 | 19/20 | 13/20 | 12/20 | 4/20 | 67/100 · 67,0% | 21 | 12 |

</details>

До PPO гибрид уже выполнял 39 из 40 заданий на верстак и деревянную кирку. На камне картина была другой. Из 20 попыток только три закончились успехом, 13 — гибелью персонажа, четыре — по лимиту ходов. После PPO агент добыл камень в 11 играх, погиб в семи и дважды исчерпал лимит.

Изменения по целям дают в сумме 22 дополнительные победы. На камне гибрид прибавил восемь, на каменной кирке девять, на железе шесть. Одну победу он потерял на деревянной кирке. При попарном сравнении карт видно, что за этим итогом стоят 26 новых успехов и четыре потери.

У GPT-2 семь из 13 дополнительных побед пришлись на каменную кирку. После PPO обе модели изготовили её в 14 играх из 20. Все шесть побед, на которые гибрид опередил GPT-2, пришлись на камень (11 против 9) и железо (9 против 5).

### Влияние ratio loss

На 100 отложенных картах гибрид с ratio loss выиграл 67 игр против 72 с обычным PPO. На камне он прибавил две победы, на каменной кирке потерял две и на железе пять. В заданиях на железо агент с регуляризатором исчерпал лимит в 300 ходов восемь раз, без него — дважды.

На 30 картах у гибрида было 23 победы до PPO, 21 после обычного PPO и 23 с регуляризатором. Из шести заданий на железо он выполнил соответственно четыре, два и три. При шести попытках на цель одна победа меняет долю успехов на 16,7 процентного пункта.

<details><summary>30 тестовых карт, по шесть заданий на цель</summary>

| Ученик | Верстак | Деревянная кирка | Камень | Каменная кирка | Железо | Всего | Смерть | Лимит |
|---|---|---|---|---|---|---|---|---|
| GPT-2 | 6/6 | 5/6 | 0/6 | 1/6 | 1/6 | 13/30 · 43,3% | 11 | 6 |
| GPT-2 + PPO | 6/6 | 5/6 | 3/6 | 6/6 | 3/6 | 23/30 · 76,7% | 5 | 2 |
| Hybrid | 6/6 | 5/6 | 3/6 | 5/6 | 4/6 | 23/30 · 76,7% | 5 | 2 |
| Hybrid + PPO | 6/6 | 5/6 | 2/6 | 6/6 | 2/6 | 21/30 · 70,0% | 7 | 2 |
| Hybrid + PPO + ratio | 6/6 | 5/6 | 4/6 | 5/6 | 3/6 | 23/30 · 76,7% | 3 | 4 |

</details>

<details><summary>200 валидационных карт, по 40 заданий на цель</summary>

| Ученик | Верстак | Деревянная кирка | Камень | Каменная кирка | Железо | Всего | Смерть | Лимит |
|---|---|---|---|---|---|---|---|---|
| GPT-2 | 37/40 | 38/40 | 19/40 | 21/40 | 8/40 | 123/200 · 61,5% | 53 | 24 |
| GPT-2 + PPO | 38/40 | 39/40 | 29/40 | 27/40 | 11/40 | 144/200 · 72,0% | 39 | 17 |
| Hybrid | 38/40 | 37/40 | 20/40 | 17/40 | 4/40 | 116/200 · 58,0% | 58 | 26 |
| Hybrid + PPO | 39/40 | 37/40 | 30/40 | 31/40 | 11/40 | 148/200 · 74,0% | 38 | 14 |
| Hybrid + PPO + ratio | 39/40 | 39/40 | 29/40 | 27/40 | 7/40 | 141/200 · 70,5% | 38 | 21 |

</details>

<details><summary>Попарное сравнение на 100 картах и точный критерий Мак-Немара</summary>

| Переход | Новые победы | Потери | Обе выиграли | Обе проиграли | Δ, п.п. | p |
|---|---|---|---|---|---|---|
| GPT-2 → GPT-2 + PPO | 17 | 4 | 49 | 30 | +13 | 0,007 |
| Hybrid → Hybrid + PPO | 26 | 4 | 46 | 24 | +22 | 0,000059 |
| Hybrid → Hybrid + PPO + ratio | 21 | 4 | 46 | 29 | +17 | 0,000911 |
| Hybrid + PPO → Hybrid + PPO + ratio | 8 | 13 | 59 | 20 | -5 | 0,383 |
| GPT-2 + PPO → Hybrid + PPO | 9 | 3 | 63 | 25 | +6 | 0,146 |

После обычного PPO исходы GPT-2 и гибрида совпали на 88 картах. Девять игр выиграл только гибрид, три — только GPT-2. Именно эти 12 несовпадающих исходов входят в расчёт двустороннего точного критерия Мак-Немара.

Для гибрида до и после PPO p = 0,000059. Для сравнения архитектур после PPO p = 0,146, для двух вариантов регуляризации p = 0,383. Сравнения разведочные, без поправки на множественные проверки. Они относятся к конкретным весам и не учитывают разброс при повторном обучении.

</details>

<details><summary>KL-штраф и длительность PPO для GPT-2</summary>

В предварительной серии GPT-2 до PPO выиграла 130 игр из 200, с KL-штрафом 146, без него 155. В основной серии без штрафа результат вырос со 123 побед до 132 после 6 обновлений, 140 после 10 и 144 после 14. [Настройки и оценки](https://github.com/AnastasiayA26/CL-AT-Craftax/blob/main/results/README.md).

</details>

## 7. Качество рассуждений и длина последовательностей

На карте 30000 нужно поставить верстак. Древесины в инвентаре нет. Дерево находится в двух клетках к северу от персонажа <code>@</code>. Первый ход к дереву — <code>UP</code>, затем его можно срубить действием <code>DO</code>.

```text
.T.....T...
..TT......S
..TT.T.T.TS
....T.....S
.....@...._
T........._
:.T......S_
::.T.....__
:~~::.::SS_
```

До PPO на этой карте H-Net из серии Qwen верно указала дерево и выбрала <code>UP</code>. GPT-2 из серии GPT-OSS сразу выбрала <code>DO</code>, хотя перед персонажем была пустая клетка. Гибрид из той же серии правильно определил расстояние и направление, но закончил объяснение словами <code>The first step is to move down.</code> и выбрал <code>DOWN</code>.

Все три агента в итоге поставили верстак. По исходу игры ошибка первого хода незаметна. Проверка по ключевым словам тоже пропускает ошибку гибрида, поскольку слово <code>down</code> совпадает с действием.

<details><summary>Полный вход и ответы учеников на первом ходу карты 30000</summary>

```text
You are playing Craftax. Choose one action for this turn.
Goal: Place a crafting table.

Local map (9 rows by 11 columns; north is up, east is right):
.T.....T...
..TT......S
..TT.T.T.TS
....T.....S
.....@...._
T........._
:.T......S_
::.T.....__
:~~::.::SS_

Legend: @ = you, standing on grass; . = grass; T = tree; S = stone; _ = path; : = sand; ~ = water.
Visible items: none. Visible creatures and projectiles: none. All cells are lit.

Inventory:
  Resources: wood 0, stone 0, coal 0, iron 0, diamond 0, sapphire 0, ruby 0.
  Supplies: saplings 0, torches 0, arrows 0, books 0.
  Potions: red 0, green 0, blue 0, pink 0, cyan 0, yellow 0.
  Equipment: no pickaxe, sword, bow or armour. No equipment enchantments.

HUD:
  Health 9, food 9, drink 9, energy 9, mana 9, XP 0.
  Dexterity 1, strength 1, intelligence 1. Facing north.
  Floor 0, daylight 0.8. Awake and not resting.
  Learned spells: none. Floor cleared: yes. Boss vulnerable: no.

Explain your next move in English, then give exactly one Craftax action.
Use this format:
<reasoning>your reason for this move</reasoning>
<action>ACTION_NAME</action>
```

### Ученики Qwen

#### GPT-2

```text
<reasoning>The nearest tree is 1 step north and 1 step west, and I need wood to place a crafting table. Moving north will allow me to get closer to the tree and start gathering resources.</reasoning>
<action>UP</action>
```

#### GPT-2 + PPO

```text
<reasoning>The nearest tree is 1 step north and 2 steps west, and I need wood to place a crafting table. Moving north will bring me closer to the tree and allow me to collect the necessary resources.</reasoning>
<action>UP</action>
```

#### H-Net

```text
<reasoning>The nearest tree is 2 steps north, and I need wood to place a crafting table. Moving north will allow me to collect the wood required.</reasoning>
<action>UP</action>
```

#### H-Net + PPO

```text
<reasoning>The nearest tree is 2 steps north, and I need wood to place a crafting table. Moving north will allow me to collect the wood required.</reasoning>
<action>UP</action>
```

#### Hybrid

```text
<reasoning>I have enough wood to place a crafting table and the grass cell north of me is free, so I place the table there to begin crafting a table.</reasoning>
<action>PLACE_TABLE</action>
```

#### Hybrid + PPO

```text
<reasoning>I have 2 wood and the grass cell north of me is free, so I place the crafting table there.</reasoning>
<action>PLACE_TABLE</action>
```

#### Hybrid + PPO + ratio

```text
<reasoning>I have enough wood to place a crafting table and the grass cell north of me is free, so I place the table there to begin crafting a table.</reasoning>
<action>PLACE_TABLE</action>
```

### Ученики GPT-OSS

#### GPT-2

```text
<reasoning>Collect wood from the tree directly north of the player by facing it and using DO.</reasoning>
<action>DO</action>
```

#### GPT-2 + PPO

```text
<reasoning>Collect wood from the tree directly north of the player by facing it and using DO.</reasoning>
<action>DO</action>
```

#### Hybrid

```text
<reasoning>We need to collect wood from the tree two steps north. Facing north, we must move north. The first step is to move down.</reasoning>
<action>DOWN</action>
```

#### Hybrid + PPO

```text
<reasoning>We need to collect wood from the tree two steps north. Facing north, we must move north. The first step is to move down.</reasoning>
<action>DOWN</action>
```

#### Hybrid + PPO + ratio

```text
<reasoning>We need to collect wood from the tree two steps north. Facing north, we must move north. The DOWN action will turn us north and move us one step north.</reasoning>
<action>UP</action>
```

</details>

### Число позиций на один ход

![Сколько позиций обрабатывала центральная сеть](results/pretraining/tokens.svg)

В разделе 3 все модели получили один текст. Здесь каждая играла самостоятельно, поэтому траектории и длительность эпизодов различаются. Для сравнения использованы средние значения за ход. В серии Qwen взяты веса GPT-2 после восьми эпох и обеих байтовых моделей после двух этапов.

На данных GPT-OSS до PPO роутер гибрида сжимал в среднем 1 134 байта входа до 370 чанков. У GPT-2 на входе было 327 BPE-токенов. Центральная сеть гибрида обрабатывала примерно на 43 позиции больше. Для ответа соотношение обратное — 57 чанков против 61 токена. При этом декодер гибрида генерировал ответ по байтам.

<details><summary>Входные и выходные токены всех моделей на 30 картах</summary>

Длины и суммы приведены в BPE-токенах для GPT-2 и в байтах для остальных моделей. Число чанков указано отдельно в среднем на ход.

#### Демонстрации Qwen

| Модель | Ходов | Вход / ход | Выход / ход | Чанки входа | Чанки выхода | Всего вход | Всего выход |
|---|---|---|---|---|---|---|---|
| GPT-2 | 2 051 | 322,5 | 48,1 | — | — | 661 522 | 98 577 |
| GPT-2 + PPO | 2 367 | 321,9 | 48,0 | — | — | 761 842 | 113 659 |
| H-Net | 2 163 | 1137,7 | 197,6 | 365,0 | 54,1 | 2 460 818 | 427 320 |
| H-Net + PPO | 2 596 | 1129,7 | 199,5 | 352,6 | 56,0 | 2 932 618 | 517 986 |
| Hybrid | 3 093 | 1129,7 | 191,6 | 369,5 | 51,0 | 3 494 145 | 592 734 |
| Hybrid + PPO | 2 741 | 1137,7 | 195,2 | 369,0 | 52,1 | 3 118 533 | 534 959 |
| Hybrid + PPO + ratio | 2 920 | 1140,6 | 198,3 | 368,4 | 53,4 | 3 330 558 | 579 149 |

#### Демонстрации GPT-OSS

| Модель | Ходов | Вход / ход | Выход / ход | Чанки входа | Чанки выхода | Всего вход | Всего выход |
|---|---|---|---|---|---|---|---|
| GPT-2 | 3 981 | 327,3 | 61,0 | — | — | 1 303 043 | 242 906 |
| GPT-2 + PPO | 2 760 | 327,1 | 65,4 | — | — | 902 905 | 180 433 |
| Hybrid | 3 418 | 1133,8 | 244,8 | 370,2 | 56,8 | 3 875 249 | 836 675 |
| Hybrid + PPO | 2 797 | 1134,6 | 250,0 | 373,9 | 60,4 | 3 173 540 | 699 254 |
| Hybrid + PPO + ratio | 3 129 | 1134,4 | 264,5 | 371,1 | 63,2 | 3 549 639 | 827 653 |

</details>

<details><summary>Проверка формата, действия и наблюдения на 30 и 100 картах</summary>

Формат проверялся на каждом ходу обоих наборов. Для корректно оформленных ответов учитывалось совпадение слов в объяснении с направлением или действием. Действия без заданного правила проходили проверку автоматически. Полное наблюдение сохранялось только для первого хода. Я сверила начальные входы с записями учителя на тех же картах. В знаменатель последнего столбца вошли ответы хотя бы с одним проверяемым утверждением.

#### Демонстрации Qwen

| Модель | Формат | Лексическое совпадение | Проверяемый первый ход | Без найденного противоречия |
|---|---|---|---|---|
| GPT-2 | 10 373/10 467 · 99,1% | 10 323/10 373 · 99,5% | 107/130 · 82,3% | 62/107 · 57,9% |
| GPT-2 + PPO | 11 120/11 239 · 98,9% | 11 060/11 120 · 99,5% | 108/130 · 83,1% | 58/108 · 53,7% |
| H-Net | 11 040/11 090 · 99,5% | 10 924/11 040 · 98,9% | 108/130 · 83,1% | 98/108 · 90,7% |
| H-Net + PPO | 11 037/11 123 · 99,2% | 10 851/11 037 · 98,3% | 104/130 · 80,0% | 97/104 · 93,3% |
| Hybrid | 13 086/13 153 · 99,5% | 12 970/13 086 · 99,1% | 105/130 · 80,8% | 102/105 · 97,1% |
| Hybrid + PPO | 12 072/12 134 · 99,5% | 11 920/12 072 · 98,7% | 103/130 · 79,2% | 100/103 · 97,1% |
| Hybrid + PPO + ratio | 13 375/13 457 · 99,4% | 13 169/13 375 · 98,5% | 107/130 · 82,3% | 100/107 · 93,5% |

#### Демонстрации GPT-OSS

| Модель | Формат | Лексическое совпадение | Проверяемый первый ход | Без найденного противоречия |
|---|---|---|---|---|
| GPT-2 | 17 271/17 386 · 99,3% | 16 820/17 271 · 97,4% | 56/130 · 43,1% | 47/56 · 83,9% |
| GPT-2 + PPO | 13 954/14 013 · 99,6% | 13 518/13 954 · 96,9% | 49/130 · 37,7% | 42/49 · 85,7% |
| Hybrid | 17 274/17 323 · 99,7% | 16 682/17 274 · 96,6% | 34/130 · 26,2% | 30/34 · 88,2% |
| Hybrid + PPO | 13 185/13 210 · 99,8% | 12 665/13 185 · 96,1% | 35/130 · 26,9% | 32/35 · 91,4% |
| Hybrid + PPO + ratio | 14 329/14 379 · 99,7% | 13 745/14 329 · 95,9% | 36/130 · 27,7% | 30/36 · 83,3% |

</details>

У гибрида из серии GPT-OSS до PPO удалось проверить 34 из 130 первых ответов, после PPO — 35. В 30 и 32 ответах соответственно правила не нашли противоречий. Проверка охватывает лишь четверть начальных ходов. Судить по ней об улучшении рассуждений за весь эпизод нельзя.

## Обсуждение результатов и выводы

После восьми эпох гибрид со свободным разбиением карты выполнил 17% заданий на валидации. С отдельными клетками и координатами — 36%, хотя сжатие стало слабее. Чтобы понять, что именно помогло агенту, в следующем опыте я бы изменяла границы и координаты по отдельности.

На равномерной выборке Qwen с планировщиком лучший результат до PPO показала H-Net после двух этапов (78/100). На тех же 100 картах в серии GPT-OSS до PPO лидировала GPT-2, после PPO — гибрид. Разница между ними составила шесть побед, а на 30 картах порядок оказался обратным. Число параметров у моделей различается, повторных запусков с другими начальными весами не было. Выделить эффект самой токенизации по этим данным нельзя.

В обеих сериях на 100 картах обычный PPO дал гибриду больше побед, чем PPO с ratio loss. В основной серии регуляризатор почти не изменил средний размер чанка. Для повторных запусков с разными начальными весами я бы выбрала обычный PPO. К проверке рассуждений стоит добавить пары наблюдений, в которых сдвинут только один объект, и сравнить, как меняются объяснение и действие.

## Приложение. Все достижения Craftax

С промптом v2 GPT-OSS открыл 12 из 67 достижений в 30 тестовых играх и 14 в 1 000 эпизодах сбора. В таблицах сохранены нулевые значения. Красная часть полосы показывает долю игр с достижением, серая — долю без него. Сумма равна 100%.

<details><summary>GPT-OSS v2 · график по всем 67 достижениям</summary>

![GPT-OSS-20B · Достижения в Craftax](results/zero_shot/achievements.svg)

</details>

<details><summary>Qwen v1 · график по всем 67 достижениям</summary>

![Qwen3-8B · Достижения в Craftax](results/zero_shot/qwen.svg)

</details>

<details><summary>Учителя · число эпизодов и SR для обоих промптов и обоих сборов</summary>

| Достижение | GPT-OSS v2 · 30 | Сбор · 1 000 | GPT-OSS v1 · 30 | Qwen v1 · 30 | Qwen v2 · 30 | Qwen с подсказкой · 1 000 |
|---|---|---|---|---|---|---|
| COLLECT_WOOD | 29/30 · 96,7% | 984/1 000 · 98,4% | 30/30 · 100,0% | 26/30 · 86,7% | 26/30 · 86,7% | 999/1 000 · 99,9% |
| PLACE_TABLE | 28/30 · 93,3% | 952/1 000 · 95,2% | 6/30 · 20,0% | 14/30 · 46,7% | 15/30 · 50,0% | 986/1 000 · 98,6% |
| EAT_COW | 2/30 · 6,7% | 83/1 000 · 8,3% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 55/1 000 · 5,5% |
| COLLECT_SAPLING | 9/30 · 30,0% | 287/1 000 · 28,7% | 2/30 · 6,7% | 3/30 · 10,0% | 2/30 · 6,7% | 6/1 000 · 0,6% |
| COLLECT_DRINK | 2/30 · 6,7% | 105/1 000 · 10,5% | 2/30 · 6,7% | 0/30 · 0,0% | 1/30 · 3,3% | 57/1 000 · 5,7% |
| MAKE_WOOD_PICKAXE | 18/30 · 60,0% | 666/1 000 · 66,6% | 5/30 · 16,7% | 4/30 · 13,3% | 4/30 · 13,3% | 785/1 000 · 78,5% |
| MAKE_WOOD_SWORD | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| PLACE_PLANT | 1/30 · 3,3% | 18/1 000 · 1,8% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| DEFEAT_ZOMBIE | 4/30 · 13,3% | 48/1 000 · 4,8% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 46/1 000 · 4,6% |
| COLLECT_STONE | 11/30 · 36,7% | 406/1 000 · 40,6% | 1/30 · 3,3% | 2/30 · 6,7% | 2/30 · 6,7% | 582/1 000 · 58,2% |
| PLACE_STONE | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| EAT_PLANT | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| DEFEAT_SKELETON | 0/30 · 0,0% | 4/1 000 · 0,4% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 13/1 000 · 1,3% |
| MAKE_STONE_PICKAXE | 9/30 · 30,0% | 298/1 000 · 29,8% | 1/30 · 3,3% | 0/30 · 0,0% | 0/30 · 0,0% | 385/1 000 · 38,5% |
| MAKE_STONE_SWORD | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| WAKE_UP | 0/30 · 0,0% | 56/1 000 · 5,6% | 1/30 · 3,3% | 0/30 · 0,0% | 0/30 · 0,0% | 12/1 000 · 1,2% |
| PLACE_FURNACE | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| COLLECT_COAL | 1/30 · 3,3% | 51/1 000 · 5,1% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 9/1 000 · 0,9% |
| COLLECT_IRON | 3/30 · 10,0% | 82/1 000 · 8,2% | 1/30 · 3,3% | 0/30 · 0,0% | 0/30 · 0,0% | 166/1 000 · 16,6% |
| COLLECT_DIAMOND | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| MAKE_IRON_PICKAXE | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| MAKE_IRON_SWORD | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| MAKE_ARROW | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| MAKE_TORCH | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| PLACE_TORCH | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| MAKE_DIAMOND_SWORD | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| MAKE_IRON_ARMOUR | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| MAKE_DIAMOND_ARMOUR | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| ENTER_GNOMISH_MINES | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| ENTER_DUNGEON | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| ENTER_SEWERS | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| ENTER_VAULT | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| ENTER_TROLL_MINES | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| ENTER_FIRE_REALM | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| ENTER_ICE_REALM | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| ENTER_GRAVEYARD | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| DEFEAT_GNOME_WARRIOR | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| DEFEAT_GNOME_ARCHER | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| DEFEAT_ORC_SOLIDER | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| DEFEAT_ORC_MAGE | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| DEFEAT_LIZARD | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| DEFEAT_KOBOLD | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| DEFEAT_TROLL | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| DEFEAT_DEEP_THING | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| DEFEAT_PIGMAN | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| DEFEAT_FIRE_ELEMENTAL | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| DEFEAT_FROST_TROLL | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| DEFEAT_ICE_ELEMENTAL | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| DAMAGE_NECROMANCER | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| DEFEAT_NECROMANCER | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| EAT_BAT | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| EAT_SNAIL | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| FIND_BOW | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| FIRE_BOW | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| COLLECT_SAPPHIRE | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| LEARN_FIREBALL | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| CAST_FIREBALL | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| LEARN_ICEBALL | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| CAST_ICEBALL | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| COLLECT_RUBY | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| MAKE_DIAMOND_PICKAXE | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| OPEN_CHEST | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| DRINK_POTION | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| ENCHANT_SWORD | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| ENCHANT_ARMOUR | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| DEFEAT_KNIGHT | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |
| DEFEAT_ARCHER | 0/30 · 0,0% | 0/1 000 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/1 000 · 0,0% |

</details>

<details><summary>Ученики Qwen · 30 карт</summary>

| Достижение | GPT-2 | GPT-2 + PPO | H-Net | H-Net + PPO | Hybrid | Hybrid + PPO | Hybrid + PPO + ratio |
|---|---|---|---|---|---|---|---|
| COLLECT_WOOD | 30/30 · 100,0% | 30/30 · 100,0% | 30/30 · 100,0% | 30/30 · 100,0% | 30/30 · 100,0% | 30/30 · 100,0% | 30/30 · 100,0% |
| PLACE_TABLE | 29/30 · 96,7% | 29/30 · 96,7% | 29/30 · 96,7% | 29/30 · 96,7% | 29/30 · 96,7% | 29/30 · 96,7% | 29/30 · 96,7% |
| EAT_COW | 2/30 · 6,7% | 3/30 · 10,0% | 2/30 · 6,7% | 1/30 · 3,3% | 3/30 · 10,0% | 4/30 · 13,3% | 4/30 · 13,3% |
| COLLECT_SAPLING | 1/30 · 3,3% | 5/30 · 16,7% | 4/30 · 13,3% | 4/30 · 13,3% | 3/30 · 10,0% | 2/30 · 6,7% | 5/30 · 16,7% |
| COLLECT_DRINK | 3/30 · 10,0% | 4/30 · 13,3% | 2/30 · 6,7% | 6/30 · 20,0% | 6/30 · 20,0% | 7/30 · 23,3% | 5/30 · 16,7% |
| MAKE_WOOD_PICKAXE | 23/30 · 76,7% | 23/30 · 76,7% | 23/30 · 76,7% | 23/30 · 76,7% | 23/30 · 76,7% | 22/30 · 73,3% | 23/30 · 76,7% |
| MAKE_WOOD_SWORD | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| PLACE_PLANT | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_ZOMBIE | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 1/30 · 3,3% | 2/30 · 6,7% | 2/30 · 6,7% | 1/30 · 3,3% |
| COLLECT_STONE | 17/30 · 56,7% | 16/30 · 53,3% | 15/30 · 50,0% | 14/30 · 46,7% | 11/30 · 36,7% | 16/30 · 53,3% | 16/30 · 53,3% |
| PLACE_STONE | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| EAT_PLANT | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_SKELETON | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| MAKE_STONE_PICKAXE | 9/30 · 30,0% | 9/30 · 30,0% | 8/30 · 26,7% | 10/30 · 33,3% | 8/30 · 26,7% | 8/30 · 26,7% | 9/30 · 30,0% |
| MAKE_STONE_SWORD | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| WAKE_UP | 0/30 · 0,0% | 1/30 · 3,3% | 2/30 · 6,7% | 4/30 · 13,3% | 3/30 · 10,0% | 3/30 · 10,0% | 1/30 · 3,3% |
| PLACE_FURNACE | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| COLLECT_COAL | 0/30 · 0,0% | 2/30 · 6,7% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| COLLECT_IRON | 3/30 · 10,0% | 1/30 · 3,3% | 4/30 · 13,3% | 2/30 · 6,7% | 1/30 · 3,3% | 3/30 · 10,0% | 1/30 · 3,3% |
| COLLECT_DIAMOND | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| MAKE_IRON_PICKAXE | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| MAKE_IRON_SWORD | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| MAKE_ARROW | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| MAKE_TORCH | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| PLACE_TORCH | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| MAKE_DIAMOND_SWORD | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| MAKE_IRON_ARMOUR | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| MAKE_DIAMOND_ARMOUR | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENTER_GNOMISH_MINES | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENTER_DUNGEON | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENTER_SEWERS | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENTER_VAULT | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENTER_TROLL_MINES | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENTER_FIRE_REALM | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENTER_ICE_REALM | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENTER_GRAVEYARD | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_GNOME_WARRIOR | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_GNOME_ARCHER | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_ORC_SOLIDER | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_ORC_MAGE | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_LIZARD | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_KOBOLD | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_TROLL | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_DEEP_THING | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_PIGMAN | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_FIRE_ELEMENTAL | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_FROST_TROLL | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_ICE_ELEMENTAL | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DAMAGE_NECROMANCER | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_NECROMANCER | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| EAT_BAT | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| EAT_SNAIL | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| FIND_BOW | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| FIRE_BOW | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| COLLECT_SAPPHIRE | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| LEARN_FIREBALL | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| CAST_FIREBALL | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| LEARN_ICEBALL | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| CAST_ICEBALL | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| COLLECT_RUBY | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| MAKE_DIAMOND_PICKAXE | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| OPEN_CHEST | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DRINK_POTION | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENCHANT_SWORD | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENCHANT_ARMOUR | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_KNIGHT | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_ARCHER | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |

</details>

<details><summary>Ученики Qwen · 100 карт</summary>

| Достижение | GPT-2 | GPT-2 + PPO | H-Net | H-Net + PPO | Hybrid | Hybrid + PPO | Hybrid + PPO + ratio |
|---|---|---|---|---|---|---|---|
| COLLECT_WOOD | 99/100 · 99,0% | 99/100 · 99,0% | 99/100 · 99,0% | 99/100 · 99,0% | 99/100 · 99,0% | 99/100 · 99,0% | 99/100 · 99,0% |
| PLACE_TABLE | 92/100 · 92,0% | 94/100 · 94,0% | 96/100 · 96,0% | 95/100 · 95,0% | 97/100 · 97,0% | 97/100 · 97,0% | 97/100 · 97,0% |
| EAT_COW | 1/100 · 1,0% | 8/100 · 8,0% | 13/100 · 13,0% | 14/100 · 14,0% | 11/100 · 11,0% | 11/100 · 11,0% | 16/100 · 16,0% |
| COLLECT_SAPLING | 21/100 · 21,0% | 19/100 · 19,0% | 11/100 · 11,0% | 10/100 · 10,0% | 17/100 · 17,0% | 20/100 · 20,0% | 16/100 · 16,0% |
| COLLECT_DRINK | 15/100 · 15,0% | 20/100 · 20,0% | 21/100 · 21,0% | 19/100 · 19,0% | 17/100 · 17,0% | 16/100 · 16,0% | 23/100 · 23,0% |
| MAKE_WOOD_PICKAXE | 72/100 · 72,0% | 75/100 · 75,0% | 77/100 · 77,0% | 75/100 · 75,0% | 78/100 · 78,0% | 77/100 · 77,0% | 77/100 · 77,0% |
| MAKE_WOOD_SWORD | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| PLACE_PLANT | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_ZOMBIE | 1/100 · 1,0% | 2/100 · 2,0% | 5/100 · 5,0% | 3/100 · 3,0% | 14/100 · 14,0% | 4/100 · 4,0% | 9/100 · 9,0% |
| COLLECT_STONE | 47/100 · 47,0% | 47/100 · 47,0% | 54/100 · 54,0% | 48/100 · 48,0% | 43/100 · 43,0% | 44/100 · 44,0% | 45/100 · 45,0% |
| PLACE_STONE | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| EAT_PLANT | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_SKELETON | 0/100 · 0,0% | 1/100 · 1,0% | 0/100 · 0,0% | 3/100 · 3,0% | 2/100 · 2,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| MAKE_STONE_PICKAXE | 24/100 · 24,0% | 27/100 · 27,0% | 28/100 · 28,0% | 25/100 · 25,0% | 19/100 · 19,0% | 23/100 · 23,0% | 16/100 · 16,0% |
| MAKE_STONE_SWORD | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| WAKE_UP | 9/100 · 9,0% | 6/100 · 6,0% | 5/100 · 5,0% | 6/100 · 6,0% | 7/100 · 7,0% | 8/100 · 8,0% | 14/100 · 14,0% |
| PLACE_FURNACE | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| COLLECT_COAL | 3/100 · 3,0% | 2/100 · 2,0% | 1/100 · 1,0% | 1/100 · 1,0% | 1/100 · 1,0% | 0/100 · 0,0% | 2/100 · 2,0% |
| COLLECT_IRON | 6/100 · 6,0% | 5/100 · 5,0% | 5/100 · 5,0% | 6/100 · 6,0% | 4/100 · 4,0% | 8/100 · 8,0% | 4/100 · 4,0% |
| COLLECT_DIAMOND | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| MAKE_IRON_PICKAXE | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| MAKE_IRON_SWORD | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| MAKE_ARROW | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| MAKE_TORCH | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| PLACE_TORCH | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| MAKE_DIAMOND_SWORD | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| MAKE_IRON_ARMOUR | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| MAKE_DIAMOND_ARMOUR | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| ENTER_GNOMISH_MINES | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| ENTER_DUNGEON | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| ENTER_SEWERS | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| ENTER_VAULT | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| ENTER_TROLL_MINES | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| ENTER_FIRE_REALM | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| ENTER_ICE_REALM | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| ENTER_GRAVEYARD | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_GNOME_WARRIOR | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_GNOME_ARCHER | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_ORC_SOLIDER | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_ORC_MAGE | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_LIZARD | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_KOBOLD | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_TROLL | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_DEEP_THING | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_PIGMAN | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_FIRE_ELEMENTAL | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_FROST_TROLL | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_ICE_ELEMENTAL | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DAMAGE_NECROMANCER | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_NECROMANCER | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| EAT_BAT | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| EAT_SNAIL | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| FIND_BOW | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| FIRE_BOW | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| COLLECT_SAPPHIRE | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| LEARN_FIREBALL | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| CAST_FIREBALL | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| LEARN_ICEBALL | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| CAST_ICEBALL | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| COLLECT_RUBY | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| MAKE_DIAMOND_PICKAXE | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| OPEN_CHEST | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DRINK_POTION | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| ENCHANT_SWORD | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| ENCHANT_ARMOUR | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_KNIGHT | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_ARCHER | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |

</details>

<details><summary>Ученики GPT-OSS · 30 карт</summary>

| Достижение | GPT-2 | GPT-2 + PPO | Hybrid | Hybrid + PPO | Hybrid + PPO + ratio |
|---|---|---|---|---|---|
| COLLECT_WOOD | 30/30 · 100,0% | 30/30 · 100,0% | 30/30 · 100,0% | 30/30 · 100,0% | 30/30 · 100,0% |
| PLACE_TABLE | 27/30 · 90,0% | 28/30 · 93,3% | 29/30 · 96,7% | 29/30 · 96,7% | 28/30 · 93,3% |
| EAT_COW | 1/30 · 3,3% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 2/30 · 6,7% |
| COLLECT_SAPLING | 14/30 · 46,7% | 8/30 · 26,7% | 13/30 · 43,3% | 10/30 · 33,3% | 13/30 · 43,3% |
| COLLECT_DRINK | 7/30 · 23,3% | 2/30 · 6,7% | 4/30 · 13,3% | 3/30 · 10,0% | 4/30 · 13,3% |
| MAKE_WOOD_PICKAXE | 13/30 · 43,3% | 22/30 · 73,3% | 19/30 · 63,3% | 20/30 · 66,7% | 22/30 · 73,3% |
| MAKE_WOOD_SWORD | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| PLACE_PLANT | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 1/30 · 3,3% | 0/30 · 0,0% |
| DEFEAT_ZOMBIE | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| COLLECT_STONE | 7/30 · 23,3% | 14/30 · 46,7% | 13/30 · 43,3% | 14/30 · 46,7% | 14/30 · 46,7% |
| PLACE_STONE | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| EAT_PLANT | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_SKELETON | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| MAKE_STONE_PICKAXE | 4/30 · 13,3% | 10/30 · 33,3% | 10/30 · 33,3% | 10/30 · 33,3% | 10/30 · 33,3% |
| MAKE_STONE_SWORD | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| WAKE_UP | 2/30 · 6,7% | 1/30 · 3,3% | 0/30 · 0,0% | 2/30 · 6,7% | 1/30 · 3,3% |
| PLACE_FURNACE | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| COLLECT_COAL | 2/30 · 6,7% | 2/30 · 6,7% | 0/30 · 0,0% | 2/30 · 6,7% | 1/30 · 3,3% |
| COLLECT_IRON | 1/30 · 3,3% | 3/30 · 10,0% | 4/30 · 13,3% | 2/30 · 6,7% | 3/30 · 10,0% |
| COLLECT_DIAMOND | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| MAKE_IRON_PICKAXE | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| MAKE_IRON_SWORD | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| MAKE_ARROW | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| MAKE_TORCH | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| PLACE_TORCH | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| MAKE_DIAMOND_SWORD | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| MAKE_IRON_ARMOUR | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| MAKE_DIAMOND_ARMOUR | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENTER_GNOMISH_MINES | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENTER_DUNGEON | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENTER_SEWERS | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENTER_VAULT | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENTER_TROLL_MINES | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENTER_FIRE_REALM | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENTER_ICE_REALM | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENTER_GRAVEYARD | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_GNOME_WARRIOR | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_GNOME_ARCHER | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_ORC_SOLIDER | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_ORC_MAGE | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_LIZARD | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_KOBOLD | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_TROLL | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_DEEP_THING | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_PIGMAN | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_FIRE_ELEMENTAL | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_FROST_TROLL | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_ICE_ELEMENTAL | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DAMAGE_NECROMANCER | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_NECROMANCER | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| EAT_BAT | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| EAT_SNAIL | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| FIND_BOW | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| FIRE_BOW | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| COLLECT_SAPPHIRE | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| LEARN_FIREBALL | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| CAST_FIREBALL | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| LEARN_ICEBALL | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| CAST_ICEBALL | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| COLLECT_RUBY | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| MAKE_DIAMOND_PICKAXE | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| OPEN_CHEST | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DRINK_POTION | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENCHANT_SWORD | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENCHANT_ARMOUR | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_KNIGHT | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_ARCHER | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |

</details>

<details><summary>Ученики GPT-OSS · 100 карт</summary>

| Достижение | GPT-2 | GPT-2 + PPO | Hybrid | Hybrid + PPO | Hybrid + PPO + ratio |
|---|---|---|---|---|---|
| COLLECT_WOOD | 98/100 · 98,0% | 98/100 · 98,0% | 100/100 · 100,0% | 99/100 · 99,0% | 99/100 · 99,0% |
| PLACE_TABLE | 95/100 · 95,0% | 96/100 · 96,0% | 93/100 · 93,0% | 97/100 · 97,0% | 98/100 · 98,0% |
| EAT_COW | 7/100 · 7,0% | 3/100 · 3,0% | 3/100 · 3,0% | 1/100 · 1,0% | 6/100 · 6,0% |
| COLLECT_SAPLING | 35/100 · 35,0% | 40/100 · 40,0% | 43/100 · 43,0% | 39/100 · 39,0% | 42/100 · 42,0% |
| COLLECT_DRINK | 15/100 · 15,0% | 12/100 · 12,0% | 19/100 · 19,0% | 18/100 · 18,0% | 13/100 · 13,0% |
| MAKE_WOOD_PICKAXE | 53/100 · 53,0% | 67/100 · 67,0% | 50/100 · 50,0% | 66/100 · 66,0% | 67/100 · 67,0% |
| MAKE_WOOD_SWORD | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| PLACE_PLANT | 1/100 · 1,0% | 1/100 · 1,0% | 0/100 · 0,0% | 2/100 · 2,0% | 0/100 · 0,0% |
| DEFEAT_ZOMBIE | 2/100 · 2,0% | 1/100 · 1,0% | 3/100 · 3,0% | 2/100 · 2,0% | 1/100 · 1,0% |
| COLLECT_STONE | 27/100 · 27,0% | 40/100 · 40,0% | 21/100 · 21,0% | 40/100 · 40,0% | 42/100 · 42,0% |
| PLACE_STONE | 0/100 · 0,0% | 3/100 · 3,0% | 0/100 · 0,0% | 1/100 · 1,0% | 0/100 · 0,0% |
| EAT_PLANT | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_SKELETON | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| MAKE_STONE_PICKAXE | 15/100 · 15,0% | 21/100 · 21,0% | 10/100 · 10,0% | 25/100 · 25,0% | 25/100 · 25,0% |
| MAKE_STONE_SWORD | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| WAKE_UP | 4/100 · 4,0% | 11/100 · 11,0% | 8/100 · 8,0% | 2/100 · 2,0% | 6/100 · 6,0% |
| PLACE_FURNACE | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| COLLECT_COAL | 3/100 · 3,0% | 5/100 · 5,0% | 0/100 · 0,0% | 4/100 · 4,0% | 3/100 · 3,0% |
| COLLECT_IRON | 3/100 · 3,0% | 5/100 · 5,0% | 3/100 · 3,0% | 9/100 · 9,0% | 4/100 · 4,0% |
| COLLECT_DIAMOND | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| MAKE_IRON_PICKAXE | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| MAKE_IRON_SWORD | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| MAKE_ARROW | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| MAKE_TORCH | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| PLACE_TORCH | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| MAKE_DIAMOND_SWORD | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| MAKE_IRON_ARMOUR | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| MAKE_DIAMOND_ARMOUR | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| ENTER_GNOMISH_MINES | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| ENTER_DUNGEON | 1/100 · 1,0% | 1/100 · 1,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| ENTER_SEWERS | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| ENTER_VAULT | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| ENTER_TROLL_MINES | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| ENTER_FIRE_REALM | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| ENTER_ICE_REALM | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| ENTER_GRAVEYARD | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_GNOME_WARRIOR | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_GNOME_ARCHER | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_ORC_SOLIDER | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_ORC_MAGE | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_LIZARD | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_KOBOLD | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_TROLL | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_DEEP_THING | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_PIGMAN | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_FIRE_ELEMENTAL | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_FROST_TROLL | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_ICE_ELEMENTAL | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DAMAGE_NECROMANCER | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_NECROMANCER | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| EAT_BAT | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| EAT_SNAIL | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| FIND_BOW | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| FIRE_BOW | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| COLLECT_SAPPHIRE | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| LEARN_FIREBALL | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| CAST_FIREBALL | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| LEARN_ICEBALL | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| CAST_ICEBALL | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| COLLECT_RUBY | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| MAKE_DIAMOND_PICKAXE | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| OPEN_CHEST | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DRINK_POTION | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| ENCHANT_SWORD | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| ENCHANT_ARMOUR | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_KNIGHT | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_ARCHER | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |

</details>

## Материалы для воспроизведения

Для чтения без интернета скачайте [автономный HTML](https://raw.githubusercontent.com/AnastasiayA26/CL-AT-Craftax/main/report.html) и откройте его в браузере. Для скачивания двух полных наборов демонстраций нужен доступ на чтение к датасету. Веса, журналы и результаты по отдельным играм доступны без входа.

[Код](https://github.com/AnastasiayA26/CL-AT-Craftax) · [Команды и соответствие весов запускам](https://github.com/AnastasiayA26/CL-AT-Craftax/blob/main/ARTIFACTS.md) · [Журналы](https://github.com/AnastasiayA26/CL-AT-Craftax/tree/main/logs) · [Результаты по играм](https://github.com/AnastasiayA26/CL-AT-Craftax/tree/main/results)

[Демонстрации и разбиение](https://huggingface.co/datasets/fansic04/craftax-cl-at/tree/main) · [Веса учеников Qwen](https://huggingface.co/fansic04/craftax-cl-at-qwen-policies/tree/main) · [Веса учеников GPT-OSS](https://huggingface.co/fansic04/craftax-cl-at-policies/tree/main) · [Промпт v2](https://github.com/AnastasiayA26/CL-AT-Craftax/blob/main/results/zero_shot/prompt.txt)
