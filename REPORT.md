# Как токенизация влияет на игру языкового агента в Craftax

[Обзор](README.md) · [Результаты по этапам](results/README.md) · [Веса и воспроизведение](ARTIFACTS.md) · [Скачать проект с HTML](https://github.com/AnastasiayA26/CL-AT-Craftax/archive/refs/heads/main.zip)

На 100 отложенных картах гибрид GPT-2 и H-Net после PPO выполнил 72 задания, GPT-2 — 66. До PPO их результаты составляли 50 и 53. Главный прирост гибрида пришёлся на добычу камня и изготовление каменной кирки.

## От выбора учителя до обучения в игре

Исследовательский вопрос — помогает ли обучаемое разбиение текста на фрагменты маленькой модели выполнять инструкции, объяснять действия и сокращать последовательность, которую обрабатывает центральный Transformer? Основное сравнение использует демонстрации GPT-OSS-20B без подсказок планировщика. Все три запрошенных варианта PPO завершены.

### 1. Учителя и сбор данных

| Этап | GPT-OSS-20B | Qwen3-8B |
|---|---|---|
| Zero-shot v1 | 4/30 | 8/30 |
| Zero-shot v2 | 21/30 | 7/30 |
| Сбор демонстраций | 710/1000 | 951/1000 |
| Условия сбора | v2 без подсказок | v1 с планировщиком |
| Ходы в обучении после отбора | 83 984 | 26 321 |

В zero-shot обе модели играли самостоятельно. В v2 добавили точную стоимость верстака — две единицы древесины. При сборе только Qwen видел подсказку планировщика. Различие между 951 и 710 победами нельзя объяснить одной лишь заменой учителя.

### 2. Предобучение на ответах GPT-OSS

| Модель и этап | Валидация · 200 | Тест · 30 | Отложенные · 100 |
|---|---|---|---|
| GPT-2 · 8 эпох | 113/200 | 19/30 | 52/100 |
| Гибрид · 8 эпох | 72/200 | 10/30 | 39/100 |
| H-Net · 8 эпох | 95/200 | 14/30 | 51/100 |
| GPT-2 · 16 эпох | 123/200 | 13/30 | 53/100 |
| Гибрид · 16 эпох | 116/200 | 23/30 | 50/100 |

Каждый этап состоял из восьми эпох. На 100 картах за второй этап гибрид прибавил 11 побед, а GPT-2 одну. Для H-Net есть только первый этап.

### 3. До и после PPO в двух сериях

Стрелка показывает число выполненных заданий до и после PPO. Изменение в процентных пунктах рассчитано на отложенных 100 картах. В серии Qwen сравнение на 200 картах отсутствует. Для H-Net из этой серии доступны результаты до PPO — 23/30 и 78/100.

| Серия | Политика | Тест · 30 | Отложенные · 100 | Δ на 100, п.п. | Валидация · 200 |
|---|---|---|---|---|---|
| GPT-OSS | GPT-2 | 13 → 23 | 53 → 66 | +13 | 123 → 144 |
| GPT-OSS | Гибрид | 23 → 21 | 50 → 72 | +22 | 116 → 148 |
| GPT-OSS | Гибрид с ratio loss | 23 → 23 | 50 → 67 | +17 | 116 → 141 |
| Qwen | GPT-2 | 25 → 22 | 74 → 75 | +1 | — |
| Qwen | Гибрид | 20 → 22 | 69 → 73 | +4 | — |
| Qwen | Гибрид с ratio loss | 20 → 22 | 69 → 66 | -3 | — |

Гибрид после обычного PPO прибавил 22 пункта в основной серии и 4 пункта в серии Qwen. В обеих сериях на 100 картах обычный PPO опередил PPO с ratio loss. Данные и настройки PPO в сериях различаются, поэтому выводы об эффекте регуляризатора делаем внутри каждой из них.

### Основная серия в цифрах

![Успех до и после PPO на 100 картах](results/ppo/comparison.svg)

| Модель | Валидация · 200 | Тест · 30 | Отложенные · 100 |
|---|---|---|---|
| GPT-2 | 123/200 · 61,5% | 13/30 · 43,3% | 53/100 · 53,0% |
| GPT-2 + PPO | 144/200 · 72,0% | 23/30 · 76,7% | 66/100 · 66,0% |
| H-Net | 95/200 · 47,5% | 14/30 · 46,7% | 51/100 · 51,0% |
| Hybrid | 116/200 · 58,0% | 23/30 · 76,7% | 50/100 · 50,0% |
| Hybrid + PPO | 148/200 · 74,0% | 21/30 · 70,0% | 72/100 · 72,0% |
| Hybrid + PPO + ratio | 141/200 · 70,5% | 23/30 · 76,7% | 67/100 · 67,0% |

В ячейках указано число выполненных заданий, число игр и доля успехов. На 30 картах у гибрида после PPO на две победы меньше. На 100 картах у него на 22 победы больше, на 200 валидационных — на 32. Все три набора приведены отдельно. Они отвечают на разные вопросы и не объединяются в один результат.

### Какие задачи стали получаться чаще

Каждая колонка ниже относится к своим 20 картам. Смерти и исчерпание лимита посчитаны по всем 100 играм соответствующей модели.

| Модель | Верстак | Деревянная кирка | Камень | Каменная кирка | Железо | Смерть | Лимит |
|---|---|---|---|---|---|---|---|
| GPT-2 | 19/20 | 18/20 | 6/20 | 7/20 | 3/20 | 33 | 14 |
| GPT-2 + PPO | 19/20 | 19/20 | 9/20 | 14/20 | 5/20 | 23 | 11 |
| H-Net | 20/20 | 19/20 | 5/20 | 5/20 | 2/20 | 37 | 12 |
| Hybrid | 19/20 | 20/20 | 3/20 | 5/20 | 3/20 | 34 | 16 |
| Hybrid + PPO | 19/20 | 19/20 | 11/20 | 14/20 | 9/20 | 21 | 7 |
| Hybrid + PPO + ratio | 19/20 | 19/20 | 13/20 | 12/20 | 4/20 | 21 | 12 |

Гибрид после PPO выиграл на восемь игр больше с целью добыть камень, на девять больше с целью сделать каменную кирку и на шесть больше с целью добыть железо. В задании на деревянную кирку он потерял одну победу. Число смертей снизилось с 34 до 21, число тайм-аутов — с 16 до 7.

Добавление ratio loss помогло в добыче камня (13 вместо 11), но при добыче железа осталось 4 победы вместо 9. Это объясняет пять потерянных побед в сумме с учётом остальных целей. Причину изменения стратегии по одним итогам игр установить нельзя.

<details><summary>Те же цели на 30 тестовых картах</summary>

| Модель | Верстак | Деревянная кирка | Камень | Каменная кирка | Железо |
|---|---|---|---|---|---|
| GPT-2 | 6/6 | 5/6 | 0/6 | 1/6 | 1/6 |
| GPT-2 + PPO | 6/6 | 5/6 | 3/6 | 6/6 | 3/6 |
| H-Net | 6/6 | 4/6 | 0/6 | 2/6 | 2/6 |
| Hybrid | 6/6 | 5/6 | 3/6 | 5/6 | 4/6 |
| Hybrid + PPO | 6/6 | 5/6 | 2/6 | 6/6 | 2/6 |
| Hybrid + PPO + ratio | 6/6 | 5/6 | 4/6 | 5/6 | 3/6 |

В каждой группе шесть игр. Один эпизод меняет оценку группы на 16,7 п.п. Например, гибрид до PPO изготовил каменную кирку в 5 из 6 заданий на малом тесте и в 5 из 20 на расширенном. Состав карт и случайность генерации влияют на ранжирование.

</details>

### Что видно из попарного сравнения

Для каждой пары сопоставлены исходы на одинаковых seed. Новая победа означает, что первую политику на этой карте постигла неудача, а вторая достигла цели.

| Переход | Выиграли новую | Потеряли победу | Обе выиграли | Обе проиграли | Δ, п.п. |
|---|---|---|---|---|---|
| GPT-2 → GPT-2 + PPO | 17 | 4 | 49 | 30 | +13 |
| Hybrid → Hybrid + PPO | 26 | 4 | 46 | 24 | +22 |
| Hybrid → Hybrid + PPO + ratio | 21 | 4 | 46 | 29 | +17 |
| Hybrid + PPO → Hybrid + PPO + ratio | 8 | 13 | 59 | 20 | -5 |
| GPT-2 + PPO → Hybrid + PPO | 9 | 3 | 63 | 25 | +6 |

В сравнении двух политик после обычного PPO исход совпал на 88 картах. Из оставшихся двенадцати на девяти выиграл только гибрид, на трёх — только GPT-2. Разница в шесть пунктов характеризует эти запуски. Повторных полных обучений с независимыми инициализациями для оценки разброса нет.

## Игровая задача и схема проверки

В полной среде Craftax-Symbolic-v1 девять этажей по 48 × 48 клеток. Каждый ход агент получает инструкцию, окно 9 × 11 вокруг персонажа, легенду, видимые объекты, инвентарь и показатели состояния. Английский ответ содержит <code>&lt;reasoning&gt;</code> и одно <code>&lt;action&gt;</code>. Невалидный ответ после доступных попыток приводит к NOOP. Игра завершается при достижении цели, гибели или после 300 действий.

У каждого эпизода одна конечная цель. Остаток от деления seed на пять задаёт её в порядке колонок таблицы выше. Новая игра начинается с пустым инвентарём. При задании на железо все промежуточные инструменты нужно получить в этом же эпизоде.

| Назначение | Seed | Карт | На цель |
|---|---|---|---|
| Обучающие демонстрации | 20000–20799 | 800 | 160 |
| Выбор весов по ошибке ответа | 20800–20899 | 100 | 20 |
| Отложенная игра и тестовые демонстрации | 20900–20999 | 100 | 20 |
| Zero-shot и тест учеников | 30000–30029 | 30 | 6 |
| Сбор опыта PPO | от 40000 | по бюджету | по seed |
| Сравнение вариантов по игре | 50000–50199 | 200 | 40 |
| Дополнительная оценка | 61000–61199 | 200 | 40 |

<strong>Успех по цели</strong> засчитывается только при выполнении выданной инструкции. <strong>SR достижения</strong> — доля всех эпизодов, где игровое событие произошло хотя бы один раз. В одной игре могут открыться несколько достижений. Например, на карте 20903 предобученный гибрид собрал древесину на ходу 3, поставил стол на 13-м, изготовил деревянную кирку на 17-м, добыл камень на 162-м и сделал каменную кирку на 172-м. Для цели это одна победа.

Декодирование учеников использует температуру 1, seed генератора 0, до 320 BPE-токенов для GPT-2 или 600 байтовых позиций для H-Net и гибрида. Оценки на 30 и 100 картах выполнялись одним запуском с 64 слотами. Валидация использовала от 64 до 100 слотов в зависимости от запуска. При батчевой генерации изменение числа слотов может изменить конкретную выборку действий.

## Выбор учителя и проверка промпта

Для каждого учителя проведено по шесть независимых игр на каждую из пяти целей, без дообучения. Исходная адаптация BALROG (v1) указывала, что для верстака нужна древесина. В v2 количество уточнено в описании действия и в правилах игры. Оба учителя получили обе версии на одинаковых картах.

| Учитель | Промпт | Успех | Смерть | Лимит | Формат | Стол с 1 ед. дерева |
|---|---|---|---|---|---|---|
| Qwen3-8B | v1 | 8/30 · 26,7% | 17 | 5 | 5 790/6 016 · 96,2% | 85/141 |
| Qwen3-8B | v2 | 7/30 · 23,3% | 17 | 6 | 5 848/6 036 · 96,9% | 107/148 |
| GPT-OSS-20B | v1 | 4/30 · 13,3% | 21 | 5 | 6 180/6 652 · 92,9% | 3194/3202 |
| GPT-OSS-20B | v2 | 21/30 · 70,0% | 7 | 2 | 2 699/3 432 · 78,6% | 5/62 |

Последний столбец показывает число попыток PLACE_TABLE с одной единицей древесины среди всех попыток поставить верстак. Формат — доля ходов с обоими тегами и допустимым действием.

В v1 GPT-OSS на 3 194 ходах пытался поставить верстак с одной единицей древесины. Это почти половина всех 6 652 действий. При неизменившемся инвентаре и жадном декодировании модель часто повторяла ошибку. В v2 таких попыток осталось пять, а успех вырос с 4 до 21 игры. У Qwen улучшения на этих картах не было. Поэтому для основного сбора выбран GPT-OSS с v2.

GPT-OSS-20B работал в режиме low с общим бюджетом 1 024 токена, включая анализ и ответ. В обучение попал текст финального ответа. Для Qwen3-8B отключён режим thinking, лимит ответа 160 токенов. Zero-shot использует температуру 0 и одну попытку. Различие бюджетов и форматов генерации ограничивает выводы о влиянии размера учителя.

<details><summary>Точный системный промпт v2 и пример сообщения для seed 30000</summary>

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

### Все 67 достижений GPT-OSS-20B

Зелёный сегмент показывает долю игр с достижением, серый — без него. Вся полоса равна 100% на 30 картах. Справа для сравнения приведён результат сбора на 1 000 картах. Нулевые строки сохранены.

<details open><summary>Достижения в zero-shot и при сборе</summary>

![Все 67 достижений и их частоты](results/zero_shot/achievements.svg)

</details>

<details><summary>Таблица по всем учителям и обеим версиям промпта</summary>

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

## Какие демонстрации использовать

На каждой из 1 000 карт GPT-OSS получил тот же промпт v2 и формат ответа, что в zero-shot. После некорректного ответа допускались ещё две попытки при температуре 0,7. Повтор понадобился на 22 113 из 109 042 ходов. Итоговый ответ имел оба тега и допустимое действие в 108 649 случаях (99,64%). При сравнении валидности с zero-shot нужно учитывать эту разницу в числе попыток.

| Цель | Zero-shot | Сбор | Среднее шагов | Смерть | Лимит |
|---|---|---|---|---|---|
| Верстак | 6/6 · 100,0% | 199/200 · 99,5% | 11,1 | 0 | 1 |
| Деревянная кирка | 5/6 · 83,3% | 194/200 · 97,0% | 28,5 | 4 | 2 |
| Камень | 2/6 · 33,3% | 83/200 · 41,5% | 182,8 | 74 | 43 |
| Каменная кирка | 5/6 · 83,3% | 152/200 · 76,0% | 124,1 | 28 | 20 |
| Железо | 3/6 · 50,0% | 82/200 · 41,0% | 198,7 | 73 | 45 |

Всего выполнено 710 из 1 000 заданий. В 179 эпизодах персонаж погиб, в 111 исчерпал лимит. Средняя длина составила 109,0 хода, медиана — 65. При равном числе эпизодов на цель длинные поиски камня и железа дали гораздо больше обучающих ходов, чем постановка верстака.

### Качество объяснений учителя

Из всех шагов до фильтрации взята равномерная резервуарная выборка из 200 ходов с seed 42. Все 200 ответов соответствовали формату. В 80 нашлись проверяемые утверждения о количестве ресурсов, положении объектов или направлении взгляда. В 78 из этих 80 правила не обнаружили противоречий. В 194 из 200 ответов лексическая проверка нашла соответствие действию. Слова направления и глаголы взаимодействия — ограниченный способ проверки. Примеры ниже показывают границы этого метода. Индекс t начинается с нуля.

<ul><li><b>20534, t = 51.</b> Учитель назвал камнем клетку в четырёх шагах к северу и трёх к востоку. На карте там песок. Это ошибка чтения наблюдения.</li>
<li><b>20274, t = 101.</b> В обосновании агент собирается идти на запад, но выдаёт RIGHT. Здесь расходятся намерение и действие.</li>
<li><b>20569, t = 284.</b> Алгоритм приписал железу координаты коровы из соседнего предложения. На карте действительно видна корова. Это ложное срабатывание проверки.</li></ul>

<details><summary>Seed 20569, t = 284</summary>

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

<details><summary>Seed 20274, t = 101</summary>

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

<details><summary>Seed 20534, t = 51</summary>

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

### Фильтрация для основного сравнения

Отдельные шаги сохранялись и из проигранных игр. Из 109 042 ходов исключены 393 невалидных ответа, 3 438 ответов по правилам проверки наблюдения или копирования примера, затем 1 315 ответов длиннее 600 байт. При очистке включён режим <code>--planning-words</code>, чтобы планы вроде «хочу накопить две древесины» реже принимались за описание текущего запаса. Ошибки эвристики всё равно возможны.

Из 103 896 оставшихся пар на обучение пришлось <b>83 984</b>, на валидацию — 10 028, на тест — 9 884. Для каждого примера использовались сохранённый до действия текст и исходный ответ учителя с обоими тегами. Алгоритм не переписывал объяснения.

### Эксперимент с отбором эпизодов

В предварительной серии GPT-2 проверялось, помогает ли оставить только успешные игры. Первые шесть строк — восемь эпох, последние две — два этапа по восемь. Здесь исходный корпус ещё без общего ограничения в 600 байт. Для выбора весов в этой серии использовалась общая очищенная валидация.

| Обучение GPT-2 | Строк train | Цель на валидации |
|---|---|---|
| Все эпизоды, допустимые шаги | 85 058 | 123/200 · 61,5% |
| Только успешные эпизоды | 29 207 | 50/200 · 25,0% |
| Успешные, без безрезультатных действий, до 400 байт | 22 245 | 42/200 · 21,0% |
| Та же очистка, тройной вес токенов действия | 22 245 | 43/200 · 21,5% |
| Та же очистка, dropout 0,1 | 22 245 | 55/200 · 27,5% |
| Та же очистка, первая половина карт | 10 184 | 44/200 · 22,0% |
| Все эпизоды, ещё 8 эпох | 85 058 | 130/200 · 65,0% |
| Перераспределение целей, два этапа | 130 714 | 112/200 · 56,0% |

Отбор побед сократил выборку с 85 058 до 29 207 ходов, а успех упал с 61,5% до 25%. Возможны два объяснения — потеря разнообразия ситуаций и меньшее число обновлений при одинаковом числе эпох. Этот эксперимент меняет оба фактора. Замена 360 эпизодов для смещения баланса в сторону камня и железа дала 56% вместо 65% после двух этапов. Для сравнения архитектур сохранены равные доли пяти целей.

## Что изменили в архитектуре

Базовый GPT-2 использует byte-level BPE со словарём из 2 048 токенов. Словарь построен на тренировочных парах до введения предела 600 байт и зафиксирован для всех основных опытов. Модель GPT-2 имеет шесть слоёв, ширину 256 и восемь голов внимания.

В байтовых моделях Mamba-2 кодирует вход. Роутер сравнивает проекции соседних векторов, определяет вероятность границы и отбирает позиции с вероятностью от 0,5. Центральная сеть обрабатывает более короткую последовательность. После сглаживания и возврата к позициям байтов к ней добавляется путь от энкодера, а декодер предсказывает следующий байт. В H-Net используются блоки с RMSNorm, вращательными позиционными представлениями и SwiGLU. В гибриде центральную часть заменяет стек GPT-2. После проблем со сборкой CUDA-расширений применена реализация на PyTorch с алгоритмом SSD.

Во всех основных запусках обучение начиналось со случайных весов. Функция потерь складывалась из средней кросс-энтропии ответа, 0,1 кросс-энтропии входа и для байтовых моделей 0,03 регуляризатора частоты границ с целью N = 4. AdamW, размер батча 32, максимальный шаг 0,0015, прогрев 300 шагов, далее косинусное снижение. Каждый этап длился восемь эпох. Для второго этапа загружались лучшие веса первого по ошибке ответа, запускались новый оптимизатор и расписание, seed менялся с 0 на 1.

### Чему научился роутер

После восьми эпох полностью обучаемое разбиение гибрида дало 34/200 (17%). В варианте Grid каждый байт девяти строк карты стал началом отдельного фрагмента, добавились позиции строки и столбца для байтов и чанков. Результат вырос до 72/200 (36%). Вне карты разбиение оставалось обучаемым. Изменились сразу два свойства, поэтому для раздельной оценки их вклада нужны независимые запуски с каждым изменением.

По 10 028 валидационным парам в первом варианте на одну границу приходилось в среднем 3,61 позиции входа и 6,74 позиции ответа. После второго этапа Grid — 3,07 и 4,27. Вход включает 1 083 024 принудительные границы. В ответах все границы обучаемые. Более сильное сжатие ответа в первом варианте совпало с худшей игрой.

Второй этап поднял результат Grid на валидации с 36% до 58%, у GPT-2 — с 56,5% до 61,5%. На 100 картах рост составил 11 и 1 п.п. соответственно. Самостоятельная H-Net прошла один этап. Для сравнения при равном числе обновлений см. строки за восемь эпох в начале отчёта. В итоговом сравнении H-Net обучалась меньше двух остальных моделей.

### Усиление демонстраций изготовления кирки

В отдельном запуске Grid с нуля удвоена частота 10 335 шагов на 373 обучающих картах между постановкой верстака и первой деревянной киркой для трёх сложных целей. Общее число обновлений сохранено. За восемь эпох результат упал с 72 до 65 побед из 200, включая падение с 30 до 22 из 40 на задаче изготовления деревянной кирки. Ошибка ответа на валидации выросла с 0,15846 до 0,16945. Этот вариант не использовался для PPO.

<details open><summary>Параметры, обучение и выбор весов</summary>

| Запуск | Параметры LM | Строк train | Байты | Обновления | Часы | Лучшая эпоха этапа | CE ответа |
|---|---|---|---|---|---|---|---|
| gpt2_f | 5 525 504 | 83 984 | 943 535 005 | 20 992 | 0,52 | 8 | 0,59786 |
| hybrid_f_plain | 6 477 840 | 83 984 | 943 535 005 | 20 992 | 1,46 | 8 | 0,16578 |
| hybrid_f_grid | 6 563 856 | 83 984 | 943 535 005 | 20 992 | 1,28 | 8 | 0,15846 |
| hnet_f_grid | 5 973 264 | 83 984 | 943 535 005 | 20 992 | 1,02 | 7 | 0,15371 |
| gpt2_f_s2 | 5 525 504 | 83 984 | 1 887 069 149 | 41 984 | 0,90 | 7 | 0,58809 |
| hybrid_f_s2 | 6 563 856 | 83 984 | 1 887 069 149 | 41 984 | 2,65 | 8 | 0,15142 |
| hybrid_f_grid_pickaxe2 | 6 563 856 | 83 984 | 941 313 894 | 20 992 | 1,20 | 8 | 0,16945 |

Показаны параметры языковой модели без вспомогательной головы. Байты — объём прочитанного исходного текста в UTF-8 с повторениями по эпохам. Для двух этапов показаны суммарные затраты запусков, включая эпохи после лучшего чекпойнта. Время из журналов включает влияние параллельной нагрузки. CE измеряется на единицу собственного алфавита, напрямую сравнивать байтовую CE и BPE CE нельзя.

</details>

<details><summary>Все 67 достижений учеников на 30 картах</summary>

| Достижение | GPT-2 | GPT-2 + PPO | H-Net | Hybrid | Hybrid + PPO | Hybrid + PPO + ratio |
|---|---|---|---|---|---|---|
| COLLECT_WOOD | 30/30 · 100,0% | 30/30 · 100,0% | 30/30 · 100,0% | 30/30 · 100,0% | 30/30 · 100,0% | 30/30 · 100,0% |
| PLACE_TABLE | 27/30 · 90,0% | 28/30 · 93,3% | 27/30 · 90,0% | 29/30 · 96,7% | 29/30 · 96,7% | 28/30 · 93,3% |
| EAT_COW | 1/30 · 3,3% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 2/30 · 6,7% |
| COLLECT_SAPLING | 14/30 · 46,7% | 8/30 · 26,7% | 14/30 · 46,7% | 13/30 · 43,3% | 10/30 · 33,3% | 13/30 · 43,3% |
| COLLECT_DRINK | 7/30 · 23,3% | 2/30 · 6,7% | 6/30 · 20,0% | 4/30 · 13,3% | 3/30 · 10,0% | 4/30 · 13,3% |
| MAKE_WOOD_PICKAXE | 13/30 · 43,3% | 22/30 · 73,3% | 14/30 · 46,7% | 19/30 · 63,3% | 20/30 · 66,7% | 22/30 · 73,3% |
| MAKE_WOOD_SWORD | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| PLACE_PLANT | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 1/30 · 3,3% | 0/30 · 0,0% |
| DEFEAT_ZOMBIE | 0/30 · 0,0% | 0/30 · 0,0% | 2/30 · 6,7% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| COLLECT_STONE | 7/30 · 23,3% | 14/30 · 46,7% | 7/30 · 23,3% | 13/30 · 43,3% | 14/30 · 46,7% | 14/30 · 46,7% |
| PLACE_STONE | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| EAT_PLANT | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_SKELETON | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| MAKE_STONE_PICKAXE | 4/30 · 13,3% | 10/30 · 33,3% | 5/30 · 16,7% | 10/30 · 33,3% | 10/30 · 33,3% | 10/30 · 33,3% |
| MAKE_STONE_SWORD | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| WAKE_UP | 2/30 · 6,7% | 1/30 · 3,3% | 2/30 · 6,7% | 0/30 · 0,0% | 2/30 · 6,7% | 1/30 · 3,3% |
| PLACE_FURNACE | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| COLLECT_COAL | 2/30 · 6,7% | 2/30 · 6,7% | 0/30 · 0,0% | 0/30 · 0,0% | 2/30 · 6,7% | 1/30 · 3,3% |
| COLLECT_IRON | 1/30 · 3,3% | 3/30 · 10,0% | 2/30 · 6,7% | 4/30 · 13,3% | 2/30 · 6,7% | 3/30 · 10,0% |
| COLLECT_DIAMOND | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| MAKE_IRON_PICKAXE | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| MAKE_IRON_SWORD | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| MAKE_ARROW | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| MAKE_TORCH | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| PLACE_TORCH | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| MAKE_DIAMOND_SWORD | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| MAKE_IRON_ARMOUR | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| MAKE_DIAMOND_ARMOUR | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENTER_GNOMISH_MINES | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENTER_DUNGEON | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENTER_SEWERS | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENTER_VAULT | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENTER_TROLL_MINES | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENTER_FIRE_REALM | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENTER_ICE_REALM | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENTER_GRAVEYARD | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_GNOME_WARRIOR | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_GNOME_ARCHER | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_ORC_SOLIDER | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_ORC_MAGE | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_LIZARD | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_KOBOLD | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_TROLL | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_DEEP_THING | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_PIGMAN | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_FIRE_ELEMENTAL | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_FROST_TROLL | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_ICE_ELEMENTAL | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DAMAGE_NECROMANCER | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_NECROMANCER | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| EAT_BAT | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| EAT_SNAIL | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| FIND_BOW | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| FIRE_BOW | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| COLLECT_SAPPHIRE | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| LEARN_FIREBALL | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| CAST_FIREBALL | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| LEARN_ICEBALL | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| CAST_ICEBALL | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| COLLECT_RUBY | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| MAKE_DIAMOND_PICKAXE | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| OPEN_CHEST | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DRINK_POTION | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENCHANT_SWORD | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENCHANT_ARMOUR | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_KNIGHT | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_ARCHER | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |

</details>

<details><summary>Все 67 достижений учеников на 100 картах</summary>

| Достижение | GPT-2 | GPT-2 + PPO | H-Net | Hybrid | Hybrid + PPO | Hybrid + PPO + ratio |
|---|---|---|---|---|---|---|
| COLLECT_WOOD | 98/100 · 98,0% | 98/100 · 98,0% | 99/100 · 99,0% | 100/100 · 100,0% | 99/100 · 99,0% | 99/100 · 99,0% |
| PLACE_TABLE | 95/100 · 95,0% | 96/100 · 96,0% | 89/100 · 89,0% | 93/100 · 93,0% | 97/100 · 97,0% | 98/100 · 98,0% |
| EAT_COW | 7/100 · 7,0% | 3/100 · 3,0% | 3/100 · 3,0% | 3/100 · 3,0% | 1/100 · 1,0% | 6/100 · 6,0% |
| COLLECT_SAPLING | 35/100 · 35,0% | 40/100 · 40,0% | 50/100 · 50,0% | 43/100 · 43,0% | 39/100 · 39,0% | 42/100 · 42,0% |
| COLLECT_DRINK | 15/100 · 15,0% | 12/100 · 12,0% | 16/100 · 16,0% | 19/100 · 19,0% | 18/100 · 18,0% | 13/100 · 13,0% |
| MAKE_WOOD_PICKAXE | 53/100 · 53,0% | 67/100 · 67,0% | 47/100 · 47,0% | 50/100 · 50,0% | 66/100 · 66,0% | 67/100 · 67,0% |
| MAKE_WOOD_SWORD | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| PLACE_PLANT | 1/100 · 1,0% | 1/100 · 1,0% | 1/100 · 1,0% | 0/100 · 0,0% | 2/100 · 2,0% | 0/100 · 0,0% |
| DEFEAT_ZOMBIE | 2/100 · 2,0% | 1/100 · 1,0% | 2/100 · 2,0% | 3/100 · 3,0% | 2/100 · 2,0% | 1/100 · 1,0% |
| COLLECT_STONE | 27/100 · 27,0% | 40/100 · 40,0% | 22/100 · 22,0% | 21/100 · 21,0% | 40/100 · 40,0% | 42/100 · 42,0% |
| PLACE_STONE | 0/100 · 0,0% | 3/100 · 3,0% | 1/100 · 1,0% | 0/100 · 0,0% | 1/100 · 1,0% | 0/100 · 0,0% |
| EAT_PLANT | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_SKELETON | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| MAKE_STONE_PICKAXE | 15/100 · 15,0% | 21/100 · 21,0% | 9/100 · 9,0% | 10/100 · 10,0% | 25/100 · 25,0% | 25/100 · 25,0% |
| MAKE_STONE_SWORD | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| WAKE_UP | 4/100 · 4,0% | 11/100 · 11,0% | 2/100 · 2,0% | 8/100 · 8,0% | 2/100 · 2,0% | 6/100 · 6,0% |
| PLACE_FURNACE | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| COLLECT_COAL | 3/100 · 3,0% | 5/100 · 5,0% | 1/100 · 1,0% | 0/100 · 0,0% | 4/100 · 4,0% | 3/100 · 3,0% |
| COLLECT_IRON | 3/100 · 3,0% | 5/100 · 5,0% | 2/100 · 2,0% | 3/100 · 3,0% | 9/100 · 9,0% | 4/100 · 4,0% |
| COLLECT_DIAMOND | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| MAKE_IRON_PICKAXE | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| MAKE_IRON_SWORD | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| MAKE_ARROW | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| MAKE_TORCH | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| PLACE_TORCH | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| MAKE_DIAMOND_SWORD | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| MAKE_IRON_ARMOUR | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| MAKE_DIAMOND_ARMOUR | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| ENTER_GNOMISH_MINES | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| ENTER_DUNGEON | 1/100 · 1,0% | 1/100 · 1,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| ENTER_SEWERS | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| ENTER_VAULT | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| ENTER_TROLL_MINES | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| ENTER_FIRE_REALM | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| ENTER_ICE_REALM | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| ENTER_GRAVEYARD | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_GNOME_WARRIOR | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_GNOME_ARCHER | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_ORC_SOLIDER | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_ORC_MAGE | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_LIZARD | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_KOBOLD | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_TROLL | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_DEEP_THING | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_PIGMAN | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_FIRE_ELEMENTAL | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_FROST_TROLL | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_ICE_ELEMENTAL | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DAMAGE_NECROMANCER | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_NECROMANCER | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| EAT_BAT | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| EAT_SNAIL | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| FIND_BOW | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| FIRE_BOW | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| COLLECT_SAPPHIRE | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| LEARN_FIREBALL | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| CAST_FIREBALL | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| LEARN_ICEBALL | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| CAST_ICEBALL | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| COLLECT_RUBY | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| MAKE_DIAMOND_PICKAXE | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| OPEN_CHEST | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DRINK_POTION | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| ENCHANT_SWORD | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| ENCHANT_ARMOUR | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_KNIGHT | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |
| DEFEAT_ARCHER | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% | 0/100 · 0,0% |

</details>

## Длина и содержание ответов

Для каждой модели суммированы реальные ходы на 30 тестовых картах. Первые две средние длины измерены в BPE-токенах для GPT-2 и в байтовых позициях для H-Net и гибрида. Две следующие колонки показывают, сколько фрагментов обрабатывает центральная сеть у байтовых моделей.

| Модель | Ходов | Вход / ход | Выход / ход | Чанки входа | Чанки выхода | Всего вход | Всего выход |
|---|---|---|---|---|---|---|---|
| GPT-2 | 3 981 | 327,3 | 61,0 | — | — | 1 303 043 | 242 906 |
| GPT-2 + PPO | 2 760 | 327,1 | 65,4 | — | — | 902 905 | 180 433 |
| H-Net | 4 913 | 1135,3 | 250,5 | 375,4 | 51,1 | 5 577 801 | 1 230 868 |
| Hybrid | 3 418 | 1133,8 | 244,8 | 370,2 | 56,8 | 3 875 249 | 836 675 |
| Hybrid + PPO | 2 797 | 1134,6 | 250,0 | 373,9 | 60,4 | 3 173 540 | 699 254 |
| Hybrid + PPO + ratio | 3 129 | 1134,4 | 264,5 | 371,1 | 63,2 | 3 549 639 | 827 653 |

У предобученного гибрида вход сокращается с 1 134 байтовых позиций до 370 внутренних фрагментов. GPT-2 получает примерно 327 входных BPE-токенов. На выходе у гибрида около 57 фрагментов против 61 токена GPT-2. Преимущество по длине входа осталось у базовой модели. Число фрагментов само по себе не измеряет время генерации, поскольку байтовый декодер всё равно генерирует отдельные байты.

### Согласованность объяснений и действий

Для каждой политики объединены 30 и 100 разных карт только при аудите текста. Формат проверяется на всех ходах. Для валидных ответов проверяются упоминание направления, глагол взаимодействия или изготовления. Для действий вне набора правил проверка по умолчанию проходит. Высокое лексическое совпадение может сохраняться даже при внутреннем противоречии.

| Модель | Формат | Лексическое совпадение | Проверяемый первый ход | Без найденного противоречия |
|---|---|---|---|---|
| GPT-2 | 17 271/17 386 · 99,3% | 16 820/17 271 · 97,4% | 56/130 · 43,1% | 47/56 · 83,9% |
| GPT-2 + PPO | 13 954/14 013 · 99,6% | 13 518/13 954 · 96,9% | 49/130 · 37,7% | 42/49 · 85,7% |
| H-Net | 18 863/18 965 · 99,5% | 18 239/18 863 · 96,7% | 42/130 · 32,3% | 35/42 · 83,3% |
| Hybrid | 17 274/17 323 · 99,7% | 16 682/17 274 · 96,6% | 34/130 · 26,2% | 30/34 · 88,2% |
| Hybrid + PPO | 13 185/13 210 · 99,8% | 12 665/13 185 · 96,1% | 35/130 · 26,9% | 32/35 · 91,4% |
| Hybrid + PPO + ratio | 14 329/14 379 · 99,7% | 13 745/14 329 · 95,9% | 36/130 · 27,7% | 30/36 · 83,3% |

Оценщик сохранял полный текст входа лишь на первом ходу. Для проверки фактов на каждом из 130 стартов текст был сопоставлен с идентичным входом учителя на том же seed. Сравнение с картой и инвентарём возможно только для части фраз, охваченных правилами. Последний столбец относится к этой части. Утверждать, что качество рассуждений выросло после PPO, по этим данным нельзя.

> <b>Разбор первого хода на карте 30000.</b> Персонаж смотрит на север. Дерево находится прямо справа, северная клетка свободна. GPT-2 выбирает DO, указав дерево к северу. Гибрид пишет, что нужно идти на север, затем выбирает DOWN. При этом слово «down» есть в тексте и лексическая проверка проходит. Для оценки такого ответа нужны одновременно карта, направление взгляда и последнее действие.

<details><summary>Полные ответы всех шести политик на одном и том же входе</summary>

```text
Goal: Place a crafting table.
.......T...
._.....T...
...........
S......TT..
S....@T....
S..........
SS........C
__S.....SSS
S___SSCSSSS
Facing north. Wood 0.
```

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

#### H-Net

```text
<reasoning>We need to collect a free cell to place a crafting table. The only tree is 2 steps north of us. Moving north will bring us closer to it.</reasoning>
<action>UP</action>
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

## Дообучение в игре с PPO

Три политики получили одинаковый бюджет в 229 376 взаимодействий, те же пять инструкций и лимит 300 действий. Два запуска гибрида начинались с одних весов <code>hybrid_f_s2/best.pt</code>. Они обновляли всю языковую модель, включая роутер. GPT-2 начинал с <code>gpt2_f_s2/best.pt</code>. Во всех трёх запусках критик инициализировался с seed 1234 и нулевым выходным слоем.

### Награда и оценка предыдущих решений

Выполнение текущей цели даёт +1. Каждое впервые открытое необходимое достижение до неё в цепочке «древесина → верстак → деревянная кирка → камень → каменная кирка → железо» даёт +0,2. Невалидный ответ даёт −0,1 и NOOP. Штрафы за смерть и длительность выключены. Такая схема поощряет промежуточный прогресс прежде, чем агент научится заканчивать длинные задания.

Ценность состояния оценивал отдельный критик MLP 54 → 64 → 64 → 1 с Tanh. Его признаки описывают цель, инвентарь, состояние персонажа, видимые ресурсы, угрозы и долю прошедшего времени. Счётчик шагов дополнительно доступен только критику. Для решения используются наблюдения до действия. В исходном запуске вызов критика шёл после генерации на сохранённом состоянии до хода. В коде для воспроизведения этот независимый вызов вынесен перед генерацией, согласно порядку из ТЗ.

Один цикл собирает 128 шагов в каждой из 128 сред. После 16 384 переходов ошибки прогноза суммируются назад по времени. При завершении эпизода вклад следующего состояния обнуляется. Если закончился только буфер, оценка продолжается с прогноза критика. Для Actor используется нормализованный GAE с γ = 0,99 и λ = 0,95. Для цели критика λ = 1.

```text
δₜ = rₜ + γ (1 − doneₜ) V(sₜ₊₁) − V(sₜ)
Aₜ = δₜ + γ λ (1 − doneₜ) Aₜ₊₁
```

На первых двух обновлениях агент играет с замороженными весами, обучается только критик. Далее критик проходит буфер четыре раза с LR 0,001, Actor — два раза с LR 0,00002. Размер мини-батча 256. После цикла буфер заменяется новым опытом. Всего 14 циклов, в том числе 12 с обновлением Actor.

### Что ограничивает PPO и что регулирует ratio loss

Всё объяснение и действие считаются одним составным ответом. Для сгенерированных токенов суммируются log-вероятности. При обучении по тем же входу и ответу пересчитывается сумма для текущих весов. Отношение вероятностей равно экспоненте разности сумм. PPO clipping с ε = 0,2 ограничивает выгоду от резких изменений. Для отрицательных преимуществ используется dual clip 3. Коэффициент штрафа KL к исходной политике в итоговых запусках равен нулю.

Третий запуск добавляет <b>0,03 × L<sub>ratio</sub></b> к минимизируемой функции потерь. При целевом сжатии N = 4 обозначим через F фактическую долю границ, через G — среднюю вероятность границы. Формула соответствует § 2.3.2 H-Net.

```text
Lᵣₐₜᵢₒ = N / (N − 1) × [(N − 1)FG + (1 − F)(1 − G)]
```

Регуляризатор вычисляется с градиентами на текущих микробатчах входов и ответов. Паддинг и принудительные позиции исключены. Цель соответствует примерно одной границе на четыре свободные позиции. При предобучении обе версии гибрида уже использовали этот регуляризатор. Сравнение проверяет эффект его <b>продолжения во время PPO</b>.

| Запуск | Завершено игр | Шаги Actor | Часы | EV критика | Байт / чанк |
|---|---|---|---|---|---|
| compare_ppo_gpt2 | 1 922 | 1 536 | 1,43 | 0,558 | — |
| compare_ppo_hybrid | 1 900 | 1 536 | 5,59 | 0,542 | 3,199 |
| compare_ppo_hybrid_ratio | 1 885 | 1 536 | 5,52 | 0,533 | 3,226 |

EV — объяснённая доля дисперсии целевых возвратов на последнем буфере, а не процент побед. Последняя колонка — среднее по микробатчам последнего обновления с учётом принудительных позиций. Время взято из журналов параллельных запусков.

В последнем цикле различие в среднем числе байтов на чанк мало. Регуляризатор дал две дополнительные победы на 30 картах, но на семь меньше на валидации и на пять меньше на 100 картах. По этим запускам нет устойчивого преимущества его добавления.

### Как выбирались настройки

До основного сравнения GPT-2 обучался на 85 058 примерах без фильтра 600 байт. В первом поиске менялся один параметр относительно исходного запуска с KL 0,05. Затем на основе победившего варианта проверялись дополнительные изменения. Сложные цели получали веса 4 для камня, 2 для каменной кирки и 4 для железа при весе 1 для остальных.

| Конфигурация GPT-2 | Имя оценки | Валидация · 200 |
|---|---|---|
| KL 0,05, LR 0,00002, прогрев 2 | var9_base | 146/200 · 73,0% |
| Обновлять только два верхних блока и финальную нормализацию | var9_top2 | 143/200 · 71,5% |
| Без прогрева критика | var9_warm0 | 149/200 · 74,5% |
| LR 0,00005 | var9_lr5 | 150/200 · 75,0% |
| Без KL-штрафа, LR 0,00002, прогрев 2 | var9_nokl | 155/200 · 77,5% |
| Без KL, чаще сложные цели | var10_hard | 150/200 · 75,0% |
| Без KL, PPO по токенам действия | var10_act | 123/200 · 61,5% |
| Сложные цели и PPO по действию | var10_hardact | 131/200 · 65,5% |
| То же и штраф 0,5 за смерть | var10_hardact_dp | 132/200 · 66,0% |
| Сложные цели и PPO по действию, LR 0,0001 | var10_hardact_lr | 19/200 · 9,5% |

Результат <b>77,5%</b> относится именно к этому подбору. На 200 картах он вырос со 130 до 155 побед, на 30 — с 20 до 23, на 100 — с 64 до 67. В основном сравнении с гибридом GPT-2 переобучен на общем отфильтрованном корпусе, его итог на валидации — 144/200. Повышение LR в пять раз при PPO по действию и усиленных сложных целях дало 19/200 против 131/200 в парном варианте с меньшим LR.

<b>Длительность обучения.</b> На основном корпусе GPT-2 до PPO, после 6, 10 и 14 обновлений получил соответственно 123, 132, 140 и 144 победы из 200. На новых картах 61000–61199 с seed генерации 1 результат GPT-2 вырос со 118 до 147 побед. Гибрид до PPO получил 110. На этих новых картах для него нет парного результата после PPO.

## Отдельная серия с Qwen3-8B

В первой серии Qwen выполнил 8 из 30 заданий самостоятельно. Для сбора демонстраций алгоритм поиска пути подсказывал действие и краткое обоснование на основе наблюдения, рецептов и памяти об уже посещённых клетках. Учитель формулировал объяснение, опираясь на видимые факты. Подсказку ученикам не передавали. Сбор отличался от zero-shot, поэтому эту серию следует интерпретировать как имитацию поведения с помощью планировщика.

Первоначальный планировщик обходил скалы и терял доступ к руде за камнем. После добавления маршрута с добычей породы заново собраны 200 заданий на железо. Число побед выросло со 100 до 166. В обновлённом наборе из 1 000 траекторий выполнено 951 задание. Из 43 506 ходов при подготовке убраны 7 768 расхождений с подсказкой в состоянии бодрствования, 1 278 упоминаний подсказки и 2 249 противоречий или совпадений с шаблоном. В обучение попала 26 321 пара.

| Модель | 30 карт | 100 карт |
|---|---|---|
| GPT-2 | 25/30 · 83,3% | 74/100 · 74,0% |
| GPT-2 + PPO | 22/30 · 73,3% | 75/100 · 75,0% |
| H-Net | 23/30 · 76,7% | 78/100 · 78,0% |
| Hybrid | 20/30 · 66,7% | 69/100 · 69,0% |
| Hybrid + PPO | 22/30 · 73,3% | 73/100 · 73,0% |
| Hybrid + PPO + ratio | 22/30 · 73,3% | 66/100 · 66,0% |

В этой серии GPT-2 обучался восемь эпох, обе байтовые модели — по два этапа. Для PPO применялись 24 576 шагов, четыре обновления прогрева, отсоединённая голова ценности и штраф KL 0,05. На 100 картах лучший результат до PPO у H-Net (78%). Переносить его на серию GPT-OSS нельзя. Различаются демонстрации, длина ответов, режим RL и длительность обучения.

<details><summary>Статистика предобучения Qwen-серии</summary>

| Запуск | Параметры LM | Строк train | Байты | Обновления | Часы | Лучшая эпоха этапа | CE ответа |
|---|---|---|---|---|---|---|---|
| gpt2_v2 | 5 525 504 | 26 321 | 277 616 656 | 6 576 | 0,21 | 7 | 0,21125 |
| hnet_v2s2 | 5 924 112 | 26 321 | 555 233 399 | 13 152 | 1,01 | 6 | 0,05509 |
| hybrid_v2s2 | 6 563 856 | 26 321 | 555 233 399 | 13 152 | 1,01 | 7 | 0,05352 |

</details>

<details><summary>Достижения учеников Qwen на 30 картах</summary>

| Достижение | GPT-2 | GPT-2 + PPO | H-Net | Hybrid | Hybrid + PPO | Hybrid + PPO + ratio |
|---|---|---|---|---|---|---|
| COLLECT_WOOD | 30/30 · 100,0% | 30/30 · 100,0% | 30/30 · 100,0% | 30/30 · 100,0% | 30/30 · 100,0% | 30/30 · 100,0% |
| PLACE_TABLE | 29/30 · 96,7% | 29/30 · 96,7% | 29/30 · 96,7% | 29/30 · 96,7% | 29/30 · 96,7% | 29/30 · 96,7% |
| EAT_COW | 2/30 · 6,7% | 3/30 · 10,0% | 2/30 · 6,7% | 3/30 · 10,0% | 4/30 · 13,3% | 4/30 · 13,3% |
| COLLECT_SAPLING | 1/30 · 3,3% | 5/30 · 16,7% | 4/30 · 13,3% | 3/30 · 10,0% | 2/30 · 6,7% | 5/30 · 16,7% |
| COLLECT_DRINK | 3/30 · 10,0% | 4/30 · 13,3% | 2/30 · 6,7% | 6/30 · 20,0% | 7/30 · 23,3% | 5/30 · 16,7% |
| MAKE_WOOD_PICKAXE | 23/30 · 76,7% | 23/30 · 76,7% | 23/30 · 76,7% | 23/30 · 76,7% | 22/30 · 73,3% | 23/30 · 76,7% |
| MAKE_WOOD_SWORD | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| PLACE_PLANT | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_ZOMBIE | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 2/30 · 6,7% | 2/30 · 6,7% | 1/30 · 3,3% |
| COLLECT_STONE | 17/30 · 56,7% | 16/30 · 53,3% | 15/30 · 50,0% | 11/30 · 36,7% | 16/30 · 53,3% | 16/30 · 53,3% |
| PLACE_STONE | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| EAT_PLANT | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_SKELETON | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| MAKE_STONE_PICKAXE | 9/30 · 30,0% | 9/30 · 30,0% | 8/30 · 26,7% | 8/30 · 26,7% | 8/30 · 26,7% | 9/30 · 30,0% |
| MAKE_STONE_SWORD | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| WAKE_UP | 0/30 · 0,0% | 1/30 · 3,3% | 2/30 · 6,7% | 3/30 · 10,0% | 3/30 · 10,0% | 1/30 · 3,3% |
| PLACE_FURNACE | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| COLLECT_COAL | 0/30 · 0,0% | 2/30 · 6,7% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| COLLECT_IRON | 3/30 · 10,0% | 1/30 · 3,3% | 4/30 · 13,3% | 1/30 · 3,3% | 3/30 · 10,0% | 1/30 · 3,3% |
| COLLECT_DIAMOND | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| MAKE_IRON_PICKAXE | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| MAKE_IRON_SWORD | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| MAKE_ARROW | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| MAKE_TORCH | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| PLACE_TORCH | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| MAKE_DIAMOND_SWORD | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| MAKE_IRON_ARMOUR | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| MAKE_DIAMOND_ARMOUR | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENTER_GNOMISH_MINES | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENTER_DUNGEON | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENTER_SEWERS | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENTER_VAULT | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENTER_TROLL_MINES | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENTER_FIRE_REALM | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENTER_ICE_REALM | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENTER_GRAVEYARD | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_GNOME_WARRIOR | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_GNOME_ARCHER | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_ORC_SOLIDER | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_ORC_MAGE | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_LIZARD | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_KOBOLD | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_TROLL | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_DEEP_THING | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_PIGMAN | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_FIRE_ELEMENTAL | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_FROST_TROLL | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_ICE_ELEMENTAL | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DAMAGE_NECROMANCER | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_NECROMANCER | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| EAT_BAT | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| EAT_SNAIL | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| FIND_BOW | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| FIRE_BOW | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| COLLECT_SAPPHIRE | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| LEARN_FIREBALL | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| CAST_FIREBALL | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| LEARN_ICEBALL | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| CAST_ICEBALL | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| COLLECT_RUBY | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| MAKE_DIAMOND_PICKAXE | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| OPEN_CHEST | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DRINK_POTION | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENCHANT_SWORD | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| ENCHANT_ARMOUR | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_KNIGHT | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |
| DEFEAT_ARCHER | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% | 0/30 · 0,0% |

</details>

## Выводы и границы интерпретации

<ol><li><b>Для гибрида оказалась важна структура карты.</b> При совместном введении границ клеток и двумерных координат успех вырос с 17% до 36%. Полностью свободное разбиение проверялось только на первом этапе и на валидации.</li>
<li><b>Наиболее заметное улучшение даёт самостоятельная практика гибрида.</b> Рост с 50 до 72 побед на 100 картах сосредоточен на трёх длинных задачах. При этом GPT-2 тоже улучшился, с 53 до 66. Архитектуры отличаются числом параметров, обработкой позиций и единицами генерации.</li>
<li><b>Выигрыш в игре не гарантирует точного объяснения.</b> Примеры с неверным направлением и ограниченное покрытие автоматических проверок требуют осторожности. Для проверки пространственного понимания полезно сравнить действия при изменении одной клетки карты и разметить случайные ходы вручную.</li>
<li><b>Оценка эффекта токенизации остаётся открытой.</b> Следующий контролируемый эксперимент — раздельно включить границы клеток и координаты, выровнять вычислительный бюджет и повторить обучение с несколькими seed. Дополнительный PPO самостоятельной H-Net остановился после 7 из 14 циклов. Этот необязательный прогон исключён из итогов.</li></ol>

## Материалы для проверки

Для чтения без интернета скачайте [автономный HTML](https://raw.githubusercontent.com/AnastasiayA26/CL-AT-Craftax/main/report.html) и откройте его в браузере. Шесть файлов с весами доступны без авторизации. Для загрузки полных демонстраций нужен доступ к закрытому датасету на Hugging Face.

[Датасеты GPT-OSS и Qwen](https://huggingface.co/datasets/fansic04/craftax-cl-at/tree/main) · [Шесть итоговых чекпойнтов](https://huggingface.co/fansic04/craftax-cl-at-policies/tree/main) · [Журналы обучения](https://github.com/AnastasiayA26/CL-AT-Craftax/tree/main/logs) · [Код и инструкции](https://github.com/AnastasiayA26/CL-AT-Craftax)

[Воспроизведение](README.md) · [Результаты по эпизодам](results/README.md) · [Сводные данные](results/metrics.json) · [Промпт](results/zero_shot/prompt.txt) · [Разбиение](https://huggingface.co/datasets/fansic04/craftax-cl-at/blob/main/dataset_gptoss_split.csv) · [Примеры ошибок](results/collection/error_examples.json) · [Датасеты, веса и журналы](ARTIFACTS.md)
