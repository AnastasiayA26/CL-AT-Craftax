# Помогает ли агенту в Craftax учиться самому разбивать текст на токены?

[Обзор](README.md) · [Результаты по этапам](results/README.md) · [Веса и воспроизведение](ARTIFACTS.md) · [Скачать проект с HTML](https://github.com/AnastasiayA26/CL-AT-Craftax/archive/refs/heads/main.zip)

Первым учителем я выбрала Qwen. Он уверенно ставил верстак, но ни разу не добыл железо. Я попробовала GPT-OSS. С теми же правилами он выиграл всего 4 игры из 30, вдвое меньше Qwen. Когда я уточнила, сколько дерева нужно для верстака, результат GPT-OSS вырос до 21 из 30.

На примерах GPT-OSS я сравнивала GPT-2 и гибрид. На 100 картах до PPO у GPT-2 было 53 победы, у гибрида 50. После PPO гибрид вышел вперёд со счётом 72 против 66. На 30 картах порядок оказался обратным. Ниже я разбираю, откуда взялась разница и что из неё можно заключить о токенизации.

## 1. С чего я начала и почему сменила учителя

Я давала агенту одну из пяти инструкций. В самой короткой нужно поставить верстак. В самой длинной нужно добыть железо, а для этого придётся собрать древесину, поставить верстак, сделать деревянную кирку, добыть камень и изготовить каменную кирку. Каждый раз игра начинается заново с пустым инвентарём. На всю цепочку есть 300 ходов. Если цель достигнута или персонаж погиб, эпизод заканчивается раньше.

В Craftax-Symbolic-v1 девять уровней по 48 × 48 клеток. На каждом ходу агент видит только окно 9 × 11 вокруг себя. Он получает цель и наблюдение, объясняет свой следующий ход по-английски внутри <code>&lt;reasoning&gt;</code> и выдаёт одно действие внутри <code>&lt;action&gt;</code>. Я записывала ответ до того, как среда выполняла действие.

### Qwen справлялся с верстаком, но застревал на длинных заданиях

Первым учителем я взяла <code>Qwen/Qwen3-8B</code>. В zero-shot я дала модели адаптированный промпт BALROG и запустила её без обучения и подсказок. Она выполнила 8 заданий из 30. Шесть побед пришлись на верстак, по одной — на деревянную кирку и добычу камня. Из двенадцати игр с целью сделать каменную кирку или добыть железо она не выиграла ни одной. В 17 играх персонаж погиб.

Если учить маленькую модель на таких записях, ей почти негде увидеть, как заканчивается длинная цепочка действий. Поэтому для первого сбора я добавила Qwen планировщик. Так у меня появились примеры решения сложных задач. Но возник другой вопрос. Сможет ли учитель пройти их, если оставить ему только правила и наблюдение?

### Первая попытка с GPT-OSS оказалась хуже

Я запустила <code>openai/gpt-oss-20b</code> на тех же картах. Он один раз добыл железо, но в сумме выиграл всего 4 игры. В журнале бросилось в глаза действие <code>PLACE_TABLE</code>. Из 6 652 ходов агент 3 202 раза пытался поставить верстак. В 3 194 таких попытках у него была ровно одна единица древесины.

В исходном промпте было написано <code>A crafting table costs wood</code>. Сколько именно, я не указала. Для верстака нужны две единицы, поэтому действие с одной ничего не меняло. На следующем ходу модель видела почти ту же ситуацию и снова пыталась поставить верстак.

> <b>Что я изменила.</b> В описании действия заменила <code>needs wood</code> на <code>needs 2 wood</code>, а в правилах — <code>costs wood</code> на <code>costs 2 wood</code>. Назову исходную версию v1, уточнённую v2. Обе модели я проверила с обеими версиями, без планировщика и без повторных попыток.

| Учитель | Верстак | Деревянная кирка | Камень | Каменная кирка | Железо | Итого |
|---|---|---|---|---|---|---|
| Qwen · v1 | 6/6 | 1/6 | 1/6 | 0/6 | 0/6 | 8/30 · 26,7% |
| GPT-OSS · v1 | 1/6 | 2/6 | 0/6 | 0/6 | 1/6 | 4/30 · 13,3% |
| GPT-OSS · v2 | 6/6 | 5/6 | 2/6 | 5/6 | 3/6 | 21/30 · 70,0% |
| Qwen · v2 | 6/6 | 1/6 | 0/6 | 0/6 | 0/6 | 7/30 · 23,3% |

### Почему для основного сбора я выбрала GPT-OSS

С уточнённым промптом Qwen выиграл 7 игр из 30, GPT-OSS — 21. Чтобы понять, откуда взялась такая разница, я посмотрела, на каком шаге останавливался Qwen. Когда заданием было поставить верстак, он справился во всех шести играх. А в 12 играх на каменную кирку и железо он каждый раз добывал дерево, но только в трёх ставил верстак и в двух добирался до камня. До конца цепочки он не дошёл ни разу.

У GPT-OSS после уточнения рецепта число попыток поставить верстак с одной единицей дерева за 30 игр сократилось с 3 194 до пяти. На всех 12 картах с длинными заданиями он поставил верстак, а в восьми играх дошёл до цели. Он выполнил пять заданий на каменную кирку и три на железо. Для обучения мне нужны были примеры всей последовательности, включая последние ходы. Именно их не хватало у Qwen без подсказки.

С планировщиком Qwen выиграл 951 игру из 1 000, но при сборе получал и маршрут, и рекомендуемое действие. По заданию промпт при сборе должен совпадать с промптом в zero-shot. Поэтому я сохранила эту серию для отдельного сравнения, а основной набор собрала с GPT-OSS. И при проверке, и при сборе он получал один и тот же промпт v2 без подсказок. Так я получила 710 успешных демонстраций, в том числе 152 на каменную кирку и 82 на железо.

При выборе промпта я уже видела результаты на 30 картах. Поэтому выводы об учениках я дополнительно проверяла на 100 отложенных картах.

<details><summary>Число смертей, тайм-ауты, формат ответа и параметры генерации</summary>

| Учитель | Промпт | Успех | Смерть | Лимит | Формат | Стол с 1 ед. дерева |
|---|---|---|---|---|---|---|
| Qwen3-8B | v1 | 8/30 · 26,7% | 17 | 5 | 5 790/6 016 · 96,2% | 85/141 |
| GPT-OSS-20B | v1 | 4/30 · 13,3% | 21 | 5 | 6 180/6 652 · 92,9% | 3194/3202 |
| GPT-OSS-20B | v2 | 21/30 · 70,0% | 7 | 2 | 2 699/3 432 · 78,6% | 5/62 |
| Qwen3-8B | v2 | 7/30 · 23,3% | 17 | 6 | 5 848/6 036 · 96,9% | 107/148 |

В последнем столбце указано число попыток поставить верстак с одной единицей древесины и общее число попыток. Для каждой модели я использовала температуру 0. На каждом шаге была одна попытка. Если ответ не проходил проверку формата, агент пропускал ход (NOOP).

У GPT-OSS с v2 только 2 699 ответов из 3 432 соответствовали формату (78,6%). На v1 их было 92,9%. Игра улучшилась, хотя проверку формата модель проходила реже. Я учитывала это при сборе данных. Для GPT-OSS общий лимит на анализ и ответ составлял 1 024 токена при уровне рассуждения low. Для Qwen я отключила thinking и выделила 160 токенов на ответ. Из-за разных режимов генерации по этому сравнению нельзя судить о влиянии одного лишь размера модели.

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

## 2. Как я собрала два набора по 1 000 игр

У каждого учителя было по 200 игр на каждую из пяти целей. В среднюю длину эпизода я включила все попытки, даже если персонаж погиб или не успел выполнить задание.

| Цель | Qwen + планировщик | Ходов в среднем | GPT-OSS | Ходов в среднем |
|---|---|---|---|---|
| Верстак | 200/200 · 100,0% | 6,9 | 199/200 · 99,5% | 11,1 |
| Деревянная кирка | 199/200 · 99,5% | 13,8 | 194/200 · 97,0% | 28,5 |
| Камень | 193/200 · 96,5% | 39,7 | 83/200 · 41,5% | 182,8 |
| Каменная кирка | 193/200 · 96,5% | 43,8 | 152/200 · 76,0% | 124,1 |
| Железо | 166/200 · 83,0% | 113,3 | 82/200 · 41,0% | 198,7 |

### Какую подсказку видел Qwen

Планировщик — отдельная программа. Она читала видимую часть карты, инвентарь и направление взгляда, запоминала уже пройденные клетки и искала маршрут к нужному ресурсу. Доступа к скрытой карте у неё не было. Перед каждым ходом я передавала Qwen предложение, какое действие выбрать и почему. Итоговое действие среда брала из ответа Qwen.

Например, на карте 20900 справа вплотную к персонажу стоит дерево. Персонаж смотрит на север. Чтобы срубить дерево, надо сначала повернуться вправо. Вот какую подсказку планировщик передал учителю и как тот ответил.

```text
To place a crafting table I need 2 wood in total and have 0. The tree is adjacent to the east; pressing RIGHT turns me to face it (it blocks movement) so I can then collect wood.
```

```text
<reasoning>The tree is adjacent to the east, and facing it allows me to collect wood, which is necessary to place a crafting table.</reasoning>
<action>RIGHT</action>
```

В 34 326 из 43 506 ходов (78,9%) Qwen выбрал предложенное действие. При подготовке данных я дополнительно убирала расхождения с планировщиком, пока персонаж бодрствовал. Поэтому даже при том, что ученики самой подсказки не видели, они во многом учились следовать стратегии планировщика. Результат 951/1 000 относится ко всей этой процедуре. Приписывать его одному Qwen было бы ошибкой.

С железом пришлось повозиться отдельно. Первоначально планировщик обходил камень и мог пропустить руду за ним. Я разрешила прокладывать путь с добычей камня и пересобрала 200 игр на железо. В первой версии цель достигалась в 100 играх, в итоговой — в 166. В датасет вошла последняя версия этих игр.

### Что изменилось в сборе с GPT-OSS

Для GPT-OSS я сохранила тот же промпт v2, что и при zero-shot. Учитель не получал готового маршрута. Если ответ не удавалось разобрать, я разрешала ещё две попытки при температуре 0,7. Для обучения я оставляла финальный ответ с объяснением и действием. Внутренний анализ модели туда не попадал.

У Qwen я разрешала до четырёх повторов при ошибке формата или прямом упоминании подсказки. В таблице ниже доля корректных ответов посчитана по последней попытке. Это объясняет, почему она выше, чем в zero-shot.

| Учитель | Успех | Смерть | Лимит | Медиана ходов | Повтор запроса | Формат |
|---|---|---|---|---|---|---|
| Qwen с планом | 951/1 000 · 95,1% | 16 | 33 | 18 | 4 568 | 43 506/43 506 · 100,00% |
| GPT-OSS | 710/1 000 · 71,0% | 179 | 111 | 65 | 22 113 | 108 649/109 042 · 99,64% |

На поиски камня и железа у GPT-OSS уходило в среднем почти по 200 ходов. При равном числе эпизодов такие задачи дают гораздо больше примеров для обучения. При этом у Qwen с планировщиком гораздо больше примеров, в которых длинная цепочка доведена до конца.

### Какие достижения открывались по пути к цели

Достижение засчитывается один раз за эпизод, даже если агент несколько раз добыл один и тот же ресурс. Например, на карте 20903 предобученный гибрид добыл древесину на третьем ходу, поставил верстак на 13-м, сделал деревянную кирку на 17-м, добыл камень на 162-м и сделал каменную кирку на 172-м. В этой игре пять достижений из таблицы и одна выполненная инструкция.

| Достижение | Qwen · 30 | Qwen + план · 1 000 | GPT-OSS v2 · 30 | GPT-OSS · 1 000 |
|---|---|---|---|---|
| Древесина | 26/30 · 86,7% | 999/1 000 · 99,9% | 29/30 · 96,7% | 984/1 000 · 98,4% |
| Верстак | 14/30 · 46,7% | 986/1 000 · 98,6% | 28/30 · 93,3% | 952/1 000 · 95,2% |
| Деревянная кирка | 4/30 · 13,3% | 785/1 000 · 78,5% | 18/30 · 60,0% | 666/1 000 · 66,6% |
| Камень | 2/30 · 6,7% | 582/1 000 · 58,2% | 11/30 · 36,7% | 406/1 000 · 40,6% |
| Каменная кирка | 0/30 · 0,0% | 385/1 000 · 38,5% | 9/30 · 30,0% | 298/1 000 · 29,8% |
| Железо | 0/30 · 0,0% | 166/1 000 · 16,6% | 3/30 · 10,0% | 82/1 000 · 8,2% |

Здесь знаменатель — все игры, включая те, где действие было промежуточным. Поэтому GPT-OSS поставил верстак в 28 из 30 игр, хотя заданий на верстак было всего шесть. Полный список из 67 достижений с нулевыми значениями я вынесла в приложение.

### Насколько объяснениям можно доверять

До фильтрации я случайно выбрала по 200 ходов из каждой серии. Я сверяла с наблюдением те расстояния, направления и ресурсы, которые можно было извлечь из ответа по правилам. Отдельно проверяла, встречается ли в тексте направление или глагол, связанный с выбранным действием.

| Учитель | Размер выборки | Формат | Можно сверить с картой | Без противоречий | Связь с действием по словам |
|---|---|---|---|---|---|
| Qwen с планом | 200 | 200/200 · 100,0% | 141/200 · 70,5% | 126/141 · 89,4% | 200/200 · 100,0% |
| GPT-OSS | 200 | 200/200 · 100,0% | 80/200 · 40,0% | 78/80 · 97,5% | 194/200 · 97,0% |

В серии GPT-OSS проверяемые утверждения нашлись только в 80 ответах из 200. В 78 из этих 80 правила не нашли противоречий. Про остальные 120 такой вывод сделать нельзя. Отдельно я посмотрела несколько ошибок.

<ul><li><b>Qwen перепутал дерево с камнем.</b> В объяснении камень находился на одну клетку ниже и правее персонажа. На карте там было дерево.</li>
<li><b>GPT-OSS тоже ошибался в объектах.</b> В четырёх шагах на север и трёх на восток от персонажа он описал камень. На карте там был песок.</li>
<li><b>Иногда объяснение расходилось с действием.</b> В одном ответе GPT-OSS собирался идти на запад, но выбрал RIGHT.</li>
<li><b>Один раз ошиблась сама проверка.</b> Она приписала железу координаты коровы из соседнего предложения. Корову агент действительно видел.</li></ul>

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

### Какие шаги я оставила для предобучения

Для GPT-OSS из 109 042 ходов я убрала 393 невалидных ответа, 3 438 противоречий или совпадений с шаблоном и ещё 1 315 ответов длиннее 600 байт. При проверке учитывала фразы о планах. «Хочу накопить две единицы дерева» не означает, что эти две единицы уже есть. После отбора осталось 103 896 пар. Из них 83 984 пошли в обучение, 10 028 в валидацию и 9 884 в тест.

Для Qwen из 43 506 ходов я исключила 7 768 расхождений с рекомендацией, 1 278 упоминаний подсказки и 2 249 противоречий или совпадений с шаблоном. В обучение попала 26 321 пара, в валидацию 2 924, в тест 2 966. В обоих случаях я сохраняла исходный текст ответа учителя.

### Зачем понадобились ещё 200 карт

После сбора я разделила каждую тысячу игр по картам. На 800 картах ученики тренировались. На следующих 100 я сравнивала, насколько точно они предсказывают ответы учителя, и выбирала лучшие веса. Последние 100 карт отложила для итоговой игры. Здесь ученик уже сам выбирал действия и видел последствия своих ошибок.

Низкая ошибка на ответах ещё не гарантирует победу. Например, можно верно объяснить, что нужна кирка, и так и не добраться до верстака. Поэтому в серии GPT-OSS я взяла ещё <b>200 карт для игровой валидации</b>, по 40 на каждую цель. На них я проверяла, какие ходы оставить в выборке, как разбивать карту на фрагменты и сколько обновлений PPO сделать. Эти игры не входили в тысячу демонстраций.

Для итогового сравнения я сохранила две оценки. Первая — на 30 картах, где играли сами учителя, по шесть попыток на цель. Вторая — на 100 отложенных картах, по 20 попыток. Результат на 200 картах служил для подбора настроек, поэтому я привожу его отдельно.

### Стоит ли учиться на проигранных играх

Сначала я оставила только победы GPT-OSS. На 200 валидационных картах GPT-2 выполнила 50 заданий. Когда я вернула проверенные ходы из всех игр, получилось 123. Но вместе с этим число обучающих примеров выросло с 29 207 до 85 058. У модели было почти втрое больше обновлений.

Чтобы отделить влияние отбора от объёма данных, я сравнила две выборки по 35 273 хода. Обе модели получили по 8 816 обновлений. Случайный отбор дал <b>81 победу из 200</b>. Когда я оставила победы и начало проигранных игр до последнего полезного достижения, получилось <b>119 из 200</b>. Из 38 дополнительных побед 30 пришлись на камень и каменную кирку.

Если учитель добыл камень, а потом погиб в поисках железа, путь к камню всё равно полезен ученику. Поэтому в итоге я оставила проверенные ходы из всех игр и ввела общий предел длины ответа для GPT-2 и гибрида. Так у обеих моделей оказались одни и те же 83 984 примера. [Остальные варианты отбора и результаты](https://github.com/AnastasiayA26/CL-AT-Craftax/blob/main/results/sampling/README.md).

## 3. Как я учила модели на демонстрациях

Для каждого хода я брала наблюдение до действия и собирала короткий английский текст. В нём были цель, карта, легенда, инвентарь и состояние персонажа. Ученику предстояло продолжить этот текст объяснением учителя и его действием. Все модели я обучала с нуля. Внутри серии они получали одни и те же примеры.

### Чем различаются три ученика

<ul><li><b>GPT-2.</b> Я обучила byte-level BPE на тренировочных данных и зафиксировала словарь из 2 048 токенов. У GPT-2 шесть слоёв, ширина 256 и восемь голов внимания. Ученик предсказывает следующий токен.</li>
<li><b>H-Net.</b> Модель читает байты. Энкодер Mamba-2 строит представление каждой позиции, а роутер решает, где начать новый фрагмент. Центральная сеть обрабатывает фрагменты. Декодер возвращается к отдельным байтам и генерирует ответ. Для этой модели я использовала реализацию на PyTorch с алгоритмом SSD, так как CUDA-расширение не собралось.</li>
<li><b>Гибрид GPT-2 + H-Net.</b> Я оставила байтовый вход, роутер и декодер, а внутрь поставила блоки GPT-2. Так я могла проверить, что произойдёт при замене фиксированного словаря на обучаемое разбиение у модели с похожей центральной сетью.</li></ul>

### Почему на карте границы частично заданы вручную

В центре видимой карты стоит персонаж <code>@</code>. Чтобы подойти к дереву, агенту важно понимать, сколько клеток до него осталось. Я проверила, поможет ли выделить каждую клетку в отдельный фрагмент и добавить координаты строки и столбца. Вне карты модель по-прежнему выбирала границы сама.

### Как три модели разбили один и тот же ход

Я взяла начальное наблюдение на карте 30000 и один ответ GPT-2. Этот текст я подала всем трём ученикам Qwen до PPO. Так можно сравнить границы, даже если в самой игре модели выбрали бы разные действия. Черта перед символом отмечает начало токена или чанка. Вместо пробелов я поставила знак <code>·</code>. Обычная точка на карте обозначает траву.

![Границы токенов и чанков на одном игровом ходу](results/qwen/token-boundaries.svg)

В строке <code>.....@...._</code> словарь GPT-2 объединил первые десять символов, включая игрока, и оставил последний символ отдельно. У H-Net и гибрида в этой строке 11 отдельных клеток. Я задала эти границы в коде. В инструкции границы выбирает сама модель. Например, H-Net объединила слова <code>crafting table</code> в один чанк, а гибрид разделил даже слово <code>table</code> на несколько частей.

<details><summary>Как получен пример и что означает число границ</summary>

Я загрузила опубликованные веса серии Qwen и пропустила полный текст через токенизатор и оба роутера на CPU в FP32. На рисунке показаны отрывки, поэтому некоторые начинаются внутри чанка. В расчёт входит перевод строки после входа, завершающий токен ответа я исключила. На этом примере GPT-2 использовала 330 токенов на входе и 51 на ответе. У H-Net на этих участках начинались 358 и 44 чанка, у гибрида — 360 и 48. Девять строк по 11 клеток плюс девять переводов строки дают 108 обязательных границ. Сравнение длин на всех играх приведено в разделе 7.

[Позиции границ](https://github.com/AnastasiayA26/CL-AT-Craftax/blob/main/results/qwen/boundaries.json) · [Расчёт по весам](https://github.com/AnastasiayA26/CL-AT-Craftax/blob/main/scripts/trace_boundaries.py)

</details>

### Помогло ли сохранить отдельные клетки

После восьми эпох на данных GPT-OSS гибрид со свободным разбиением выполнил 34 задания из 200 (17%). С фиксированными границами на карте и координатами — 72 из 200 (36%). Это самый заметный эффект изменения входа. Я поменяла сразу две вещи, поэтому не могу отдельно оценить вклад каждой. Кроме того, при оценке я запускала 64 и 100 игр параллельно соответственно. При случайном выборе действий это может изменить отдельные исходы. Для дальнейших экспериментов я выбрала вариант с координатами.

<details><summary>Как работал роутер и что происходило при обучении</summary>

Роутер сравнивает проекции соседних векторов. Если вероятность границы не меньше 0,5, начинается новый фрагмент. После центральной сети я сглаживала представления, возвращала их к позициям байтов и добавляла связь с энкодером. В самостоятельной H-Net центральная сеть использовала RMSNorm, вращательные позиционные представления и SwiGLU.

Я проверила разбиение на 10 028 валидационных парах после одинаковых восьми эпох. При свободных границах на чанк приходилось в среднем 3,61 байта входа и 6,74 байта ответа. После добавления клеток и координат — 3,12 и 4,19. Свободное разбиение сильнее сжимало текст, но агент реже достигал цели. После второго этапа у гибрида с координатами было 3,07 байта на чанк входа и 4,27 на чанк ответа.

Я минимизировала среднюю кросс-энтропию ответа и добавляла 0,1 кросс-энтропии входа. В байтовых моделях добавляла ещё 0,03 от функции потерь за частоту границ с целью N = 4. Использовала AdamW, батч 32, максимальный LR 0,0015, прогрев 300 шагов и косинусное снижение. Для основной серии GPT-2 словарь BPE зафиксирован до введения предела ответа 600 байт.

</details>

### Что дали ещё восемь эпох

Через восемь эпох гибрид с координатами выполнял 72 задания из 200, а GPT-2 уже 113. Я хотела проверить, сократится ли разрыв, если дать обеим моделям больше времени на тех же примерах. Для каждой я взяла веса с минимальной ошибкой на валидации и продолжила обучение ещё восемь эпох. Оптимизатор и расписание скорости обучения запускала заново. В серии Qwen для GPT-2 в сравнение вошёл вариант после первых восьми эпох.

| Демонстрации | Ученик | 8 эпох · 30 карт | 16 эпох · 30 карт | 8 эпох · 100 карт | 16 эпох · 100 карт |
|---|---|---|---|---|---|
| Qwen | GPT-2 | 25/30 | — | 74/100 | — |
| Qwen | H-Net | 21/30 | 23/30 | 68/100 | 78/100 |
| Qwen | Гибрид | 17/30 | 20/30 | 68/100 | 69/100 |
| GPT-OSS | GPT-2 | 19/30 | 13/30 | 52/100 | 53/100 |
| GPT-OSS | Гибрид | 10/30 | 23/30 | 39/100 | 50/100 |

На 200 валидационных картах разрыв сократился с 41 победы до семи. Гибрид вырос с 72 до 116, GPT-2 со 113 до 123. На 100 отложенных картах у гибрида стало 50 побед вместо 39, а у GPT-2 — 53 вместо 52.

<details><summary>Как менялась ошибка на обучении и валидации за 16 эпох</summary>

![Ошибка GPT-2 и гибрида при предобучении на данных GPT-OSS](results/pretraining/loss.svg)

Для обучения я усреднила ошибку ответа по сохранённым батчам, для валидации взяла оценку в конце каждой эпохи. У GPT-2 минимум второго этапа пришёлся на 15-ю эпоху, у гибрида на 16-ю. В конце у обеих моделей ошибка на обучении продолжала снижаться быстрее, чем на валидации. У GPT-2 единица измерения — BPE-токен, у гибрида — байт. Высоту линий между графиками напрямую сравнивать нельзя.

</details>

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

Параметры приведены для языковой модели без вспомогательной головы. Байты — объём прочитанного исходного текста в UTF-8 с повторениями по эпохам. Для второго этапа затраты приведены с начала обучения. Время включает влияние параллельной нагрузки на сервере. CE — кросс-энтропия ответа на единицу собственного алфавита. Её значения в байтах и BPE-токенах нельзя сравнивать напрямую.

</details>

<details><summary>Что дала попытка чаще показывать изготовление деревянной кирки</summary>

Я обучила ещё один гибрид с нуля. Вдвое чаще показывала ему 10 335 ходов на 373 картах между постановкой верстака и первой деревянной киркой для трёх сложных целей. Число обновлений не меняла. За восемь эпох результат упал с 72 до 65 побед из 200. На самой деревянной кирке стало 22 победы из 40 вместо 30. Ошибка ответа на валидации выросла с 0,15846 до 0,16945. Этот вариант я не стала дообучать с PPO.

</details>

## 4. Что получилось у учеников Qwen

### Восемь эпох на одной выборке

Чтобы сравнить три архитектуры при одинаковой длительности обучения, я взяла первый этап. Все модели учились с нуля на 26 321 примере Qwen с планировщиком. На проверке они играли самостоятельно. Два последних столбца показывают, как часто они выполняли длинные задания на 100 отложенных картах.

| Ученик | Параметров | Обновлений | 30 карт | 100 карт | Каменная кирка | Железо |
|---|---|---|---|---|---|---|
| GPT-2 | 5 525 504 | 6 576 | 25/30 · 83,3% | 74/100 · 74,0% | 13/20 | 6/20 |
| H-Net | 5 924 112 | 6 576 | 21/30 · 70,0% | 68/100 · 68,0% | 11/20 | 3/20 |
| Гибрид | 6 563 856 | 6 576 | 17/30 · 56,7% | 68/100 · 68,0% | 11/20 | 5/20 |

После восьми эпох на 100 картах у GPT-2 было 74 победы, у H-Net и гибрида по 68. После продолжения обучения H-Net вышла вперёд с 78 победами, а гибрид набрал 69. У GPT-2 ошибка на валидации после второго этапа выросла с 0,21125 до 0,21662. Для PPO я оставила её веса после первых восьми эпох. Поэтому преимущество H-Net после второго этапа нельзя приписать одной архитектуре.

<details><summary>Как менялись результаты учеников при изменении выборки Qwen</summary>

Сначала я добавила к первым демонстрациям зеркальные отражения карты. На 100 играх GPT-2 получила 74 победы вместо 72. После исправления маршрута к железу те же 74 победы получились без отражений. Когда я дописала во вход восемь предыдущих действий, осталось 64. Дополнительные примеры выживания дали 65.

Ещё в одном опыте я оставила по 60 игр на каждую из трёх коротких целей и по 310 на каменную кирку и железо. GPT-2 выиграла 79 игр из 100, H-Net — 78, гибрид — 52. GPT-2 в этом опыте прошла два этапа вместо одного. Поэтому я не могу отделить эффект дополнительных эпох от изменения пропорций. Для PPO взяла модели, обученные на равном числе игр по каждой цели.

</details>

### Что изменилось после PPO

Я дала ученикам сыграть самим и дообучила их с помощью PPO. В этой первой серии каждый запуск получил 24 576 шагов среды. Показаны результаты на одних и тех же 100 отложенных картах. На каждую цель приходится 20 отдельных попыток.

| Ученик | Верстак | Деревянная кирка | Камень | Каменная кирка | Железо | Всего | Смерть | Лимит |
|---|---|---|---|---|---|---|---|---|
| GPT-2 | 19/20 | 19/20 | 17/20 | 13/20 | 6/20 | 74/100 · 74,0% | 16 | 10 |
| GPT-2 + PPO | 19/20 | 19/20 | 16/20 | 16/20 | 5/20 | 75/100 · 75,0% | 14 | 11 |
| H-Net | 19/20 | 20/20 | 19/20 | 15/20 | 5/20 | 78/100 · 78,0% | 13 | 9 |
| H-Net + PPO | 19/20 | 20/20 | 18/20 | 13/20 | 6/20 | 76/100 · 76,0% | 14 | 10 |
| Hybrid | 19/20 | 20/20 | 17/20 | 9/20 | 4/20 | 69/100 · 69,0% | 18 | 13 |
| Hybrid + PPO | 19/20 | 20/20 | 16/20 | 10/20 | 8/20 | 73/100 · 73,0% | 15 | 12 |
| Hybrid + PPO + ratio | 19/20 | 19/20 | 18/20 | 6/20 | 4/20 | 66/100 · 66,0% | 15 | 19 |

<b>H-Net.</b> После PPO результат снизился с 78 до 76. Модель выиграла на одну игру больше на железе, потеряла одну на камне и две на каменной кирке. На 30 картах результат тоже слегка снизился, с 23 до 22. При таком числе попыток я не вижу оснований говорить об устойчивом ухудшении.

<b>GPT-2.</b> Итог почти не изменился, с 74 до 75. Три дополнительные победы на каменной кирке частично компенсировались потерями на камне и железе.

<b>Гибрид.</b> После PPO число побед на железе выросло с 4 до 8. Это объясняет всю суммарную прибавку с 69 до 73. С дополнительным ratio loss итог составил 66. На железе эта версия застревала до лимита в 12 играх из 20, при обычном PPO — в четырёх.

<details><summary>Те же модели на 30 картах, по шесть попыток на цель</summary>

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

<details><summary>Сколько игр и обновлений потребовалось для PPO на данных Qwen</summary>

Я собирала по 16 ходов в 64 параллельных играх. Из 24 обновлений первые четыре обучали оценку ценности при замороженной политике. Для критика использовала голову над скрытым состоянием модели, без передачи градиента от ошибки ценности в языковую модель. Коэффициент KL-штрафа к предобученной политике равен 0,05. Правила награды и завершения те же, что и в следующем разделе. У варианта с ratio loss λ = 0,03 и N = 4. Дополнительно к трём сравнениям из задания здесь я проверила PPO для самостоятельной H-Net.

| Модель | Обновления | Шаги среды | Завершено игр | Часы |
|---|---|---|---|---|
| GPT-2 | 24 | 24 576 | 284 | 0,20 |
| H-Net | 24 | 24 576 | 408 | 1,20 |
| Гибрид | 24 | 24 576 | 291 | 0,89 |
| Гибрид + ratio loss | 24 | 24 576 | 291 | 0,88 |

</details>

## 5. Как я изменила обучение с подкреплением

На данных Qwen после PPO у GPT-2 появилась всего одна дополнительная победа из 100. В каждом обновлении было 1 024 хода. Когда одна попытка добыть железо занимает сотню ходов, примеров длинных цепочек в таком объёме мало. Я увеличила число ходов на обновление до 16 384 и дала отдельному критику признаки карты и инвентаря. В серии GPT-OSS GPT-2 прибавила 13 побед. Одновременно поменялись демонстрации и общий бюджет, поэтому я не могу сказать, какая часть прибавки пришлась на критика.

### Что поощряла награда

За выполнение инструкции агент получает +1. За каждый впервые пройденный промежуточный шаг из цепочки до своей цели — ещё +0,2. Например, если нужно добыть железо, поощряются древесина, верстак, деревянная кирка, камень и каменная кирка. Если задача состоит только в установке верстака, промежуточная награда есть лишь за древесину. Невалидный ответ даёт −0,1 и пропуск хода. Отдельных штрафов за смерть и время я не добавляла.

В основной серии я дала каждой модели по 229 376 шагов в среде. Обе версии гибрида начинали с одних и тех же весов и обновляли одинаковый набор параметров, включая роутер. Во всех трёх экспериментах начальные веса критика совпадали.

<details><summary>Критик, буфер и обновление PPO</summary>

Отдельный критик — MLP 54 → 64 → 64 → 1 с Tanh. Его признаки описывают цель, инвентарь, статус персонажа, видимые ресурсы, угрозы и долю прошедшего времени. Счётчик шагов дополнительно доступен только критику. В исходном запуске критик обрабатывал сохранённое состояние до хода уже после генерации ответа. В коде воспроизведения независимый вызов вынесен перед генерацией, как указано в задании.

За цикл я собирала 128 шагов в каждой из 128 сред. После 16 384 переходов рассчитывала, насколько выбранные ответы оказались лучше или хуже прогноза критика. Для этого суммировала ошибки прогноза назад по времени. При завершении эпизода вклад следующего состояния обнулялся. Если заканчивался только буфер, я использовала оценку критика для последнего состояния.

```text
δₜ = rₜ + γ (1 − doneₜ) V(sₜ₊₁) − V(sₜ)
Aₜ = δₜ + γ λ (1 − doneₜ) Aₜ₊₁
```

Для политики я нормировала оценки GAE с γ = 0,99 и λ = 0,95. Для цели критика брала λ = 1. Два первых цикла обучали только критика. Затем критик проходил буфер четыре раза с LR 0,001, политика два раза с LR 0,00002. Размер мини-батча 256. После цикла опыт заменялся новым. Всего было 14 циклов, из них 12 с обновлением политики.

Объяснение и действие вместе считались одним ответом. Я складывала логарифмы вероятностей всех сгенерированных токенов. При обновлении пересчитывала сумму для того же ответа на том же входе. Экспонента разности сумм даёт отношение вероятностей. В PPO использовала clipping с ε = 0,2 и dual clip 3 для отрицательных преимуществ. В основной серии коэффициент KL-штрафа равен нулю.

| Модель | Завершено игр | Обновления политики | Часы | EV критика | Байт / чанк |
|---|---|---|---|---|---|
| GPT-2 | 1 922 | 1 536 | 1,43 | 0,558 | — |
| Гибрид | 1 900 | 1 536 | 5,59 | 0,542 | 3,199 |
| Гибрид + ratio loss | 1 885 | 1 536 | 5,52 | 0,533 | 3,226 |

EV показывает, какую долю дисперсии целевых возвратов объясняет критик на последнем буфере. Последний столбец — среднее по микробатчам последнего обновления, включая принудительные границы. Время из журналов учитывает параллельную нагрузку.

</details>

<details><summary>Как менялись оценки критика и размер чанков во время PPO</summary>

![Критик и сжатие у гибрида во время PPO](results/ppo/diagnostics.svg)

У обеих версий гибрида на последнем обновлении критик объяснял чуть больше половины разброса возвратов. Средний размер чанка почти не изменился. Для сравнения я взяла статистику по батчам обновления политики, включая обязательные границы карты. Здесь вход и ответ учитываются вместе, а на демонстрациях я измеряла их отдельно.

</details>

### Что проверяет третий запуск

При предобучении гибрида я уже поощряла деление примерно на один фрагмент из четырёх байтов. В обычном PPO это ограничение сняла. В третьем запуске я его сохранила, добавив <b>0,03 × L<sub>ratio</sub></b> к функции потерь. Так можно проверить, помогает ли продолжать регулировать частоту границ во время игры.

<details><summary>Формула ratio loss и маска</summary>

Обозначу фактическую долю границ через F, среднюю вероятность границы через G. Для целевого сжатия N = 4 использовала формулу из § 2.3.2 H-Net.

```text
Lᵣₐₜᵢₒ = N / (N − 1) × [(N − 1)FG + (1 − F)(1 − G)]
```

Вычисляла её с градиентами на текущих микробатчах входов и ответов. Исключала паддинг и принудительные границы на карте. Параметр λ = 0,03 у этой добавки и λ = 0,95 в GAE отвечают за разные вещи.

</details>

## 6. Где гибрид обошёл GPT-2 на данных GPT-OSS

Я сравнила GPT-2 и гибрид после двух этапов предобучения на одинаковых 83 984 примерах. На 100 картах до PPO результат был близким. Разрыв появился после того, как агенты сами поиграли в Craftax.

### Игровая валидация на 200 картах

| Ученик | 8 эпох | После двух этапов | После PPO | Δ от PPO |
|---|---|---|---|---|
| GPT-2 | 113/200 · 56,5% | 123/200 · 61,5% | 144/200 · 72,0% | +10,5 п.п. |
| Гибрид | 72/200 · 36,0% | 116/200 · 58,0% | 148/200 · 74,0% | +16,0 п.п. |
| Гибрид с ratio loss | 72/200 · 36,0% | 116/200 · 58,0% | 141/200 · 70,5% | +12,5 п.п. |

Две строки гибрида начинаются с одних и тех же весов. С обычным PPO гибрид получил 32 дополнительные победы. Четырнадцать из них пришлись на каменную кирку, десять на камень, семь на железо и одна на верстак. У GPT-2 общее число побед выросло на 21. Результаты на 30 и 100 картах я проверяла отдельно.

<b>Откуда взялись 77,5% у GPT-2.</b> В предварительном эксперименте на 85 058 примерах без общего ограничения длины GPT-2 набрала 155/200. После ограничения в 600 байт обе модели учились на 83 984 примерах. В этой серии GPT-2 получила 144/200 (72%). При этом изменился и набор для выбора весов по ошибке ответа.

### Итоговая проверка на 30 и 100 картах

![Результаты до и после PPO](results/ppo/comparison.svg)

| Модель | Валидация · 200 | Тест · 30 | Отложенные · 100 |
|---|---|---|---|
| GPT-2 | 123/200 · 61,5% | 13/30 · 43,3% | 53/100 · 53,0% |
| GPT-2 + PPO | 144/200 · 72,0% | 23/30 · 76,7% | 66/100 · 66,0% |
| Hybrid | 116/200 · 58,0% | 23/30 · 76,7% | 50/100 · 50,0% |
| Hybrid + PPO | 148/200 · 74,0% | 21/30 · 70,0% | 72/100 · 72,0% |
| Hybrid + PPO + ratio | 141/200 · 70,5% | 23/30 · 76,7% | 67/100 · 67,0% |

### Из каких заданий сложились 22 дополнительные победы

![Какие задания дали гибриду 22 дополнительные победы](results/ppo/hybrid-goals.svg)

<details><summary>Все три варианта PPO и исходные модели на 100 картах по целям</summary>

| Ученик | Верстак | Деревянная кирка | Камень | Каменная кирка | Железо | Всего | Смерть | Лимит |
|---|---|---|---|---|---|---|---|---|
| GPT-2 | 19/20 | 18/20 | 6/20 | 7/20 | 3/20 | 53/100 · 53,0% | 33 | 14 |
| GPT-2 + PPO | 19/20 | 19/20 | 9/20 | 14/20 | 5/20 | 66/100 · 66,0% | 23 | 11 |
| Hybrid | 19/20 | 20/20 | 3/20 | 5/20 | 3/20 | 50/100 · 50,0% | 34 | 16 |
| Hybrid + PPO | 19/20 | 19/20 | 11/20 | 14/20 | 9/20 | 72/100 · 72,0% | 21 | 7 |
| Hybrid + PPO + ratio | 19/20 | 19/20 | 13/20 | 12/20 | 4/20 | 67/100 · 67,0% | 21 | 12 |

</details>

На верстаке гибрид ещё до PPO выигрывал 19 игр из 20, на деревянной кирке все 20. Здесь почти некуда было расти. С камнем всё было иначе. До PPO в 13 играх из 20 персонаж погибал, в четырёх застревал до конца лимита и только в трёх добывал камень. После PPO смертей осталось семь, тайм-аутов два, а побед стало одиннадцать.

В итоге гибрид прибавил восемь побед на камне, девять на каменной кирке и шесть на железе. Одну победу он потерял на деревянной кирке. Если сравнить исходы на каждой карте, после PPO агент решил 26 прежде не решённых заданий и потерял четыре прежних победы. Разница — те же 22 игры.

GPT-2 тоже выиграл от PPO. Из 13 дополнительных побед семь пришлись на каменную кирку. После дообучения обе модели изготовили её в 14 играх из 20. Разницу между ними дали камень (11 против 9) и железо (9 против 5).

### Помог ли ratio loss

На 100 картах гибрид с ratio loss выиграл 67 игр против 72 с обычным PPO. Он добыл камень ещё в двух играх, но потерял две победы на каменной кирке и пять на железе. На железе особенно заметна разница по времени. С обычным PPO агент не уложился в 300 ходов в двух играх, с ratio loss — в восьми. В среднем на последнем обновлении было 3,20 и 3,23 байта на фрагмент соответственно. Большого изменения сжатия я не увидела.

На 30 картах результат другой. У обычного гибрида было 23 победы до PPO и 21 после, с ratio loss — 23. Из шести заданий на железо он выполнил четыре до PPO, два после обычного PPO и три с регуляризатором. В такой группе одна победа меняет долю успехов сразу на 16,7 процентного пункта.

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

<details><summary>Сравнение на одних и тех же 100 картах и точный критерий Мак-Немара</summary>

| Переход | Новые победы | Потери | Обе выиграли | Обе проиграли | Δ, п.п. | p |
|---|---|---|---|---|---|---|
| GPT-2 → GPT-2 + PPO | 17 | 4 | 49 | 30 | +13 | 0,007 |
| Hybrid → Hybrid + PPO | 26 | 4 | 46 | 24 | +22 | 0,000059 |
| Hybrid → Hybrid + PPO + ratio | 21 | 4 | 46 | 29 | +17 | 0,000911 |
| Hybrid + PPO → Hybrid + PPO + ratio | 8 | 13 | 59 | 20 | -5 | 0,383 |
| GPT-2 + PPO → Hybrid + PPO | 9 | 3 | 63 | 25 | +6 | 0,146 |

На 26 картах гибрид после PPO впервые выполнил цель, а на четырёх потерял прежнюю победу. Когда я сравнила две разные модели после PPO, исходы совпали на 88 картах. Девять игр выиграл только гибрид, три только GPT-2.

В последнем столбце — двусторонний точный критерий Мак-Немара по картам с разными исходами. В этом прогоне изменение у гибрида после PPO заметнее, чем разница между двумя архитектурами после PPO или между двумя вариантами регуляризации. Эти сравнения разведочные, без поправки на множественные проверки. Они относятся к конкретным весам и не учитывают разброс при повторном обучении.

</details>

<details><summary>Подбор настроек GPT-2 и промежуточные оценки</summary>

В предварительной серии до PPO было 130 побед из 200. С KL-штрафом получилось 146, без него 155. В основной серии без штрафа до PPO, после 6, 10 и 14 обновлений было соответственно 123, 132, 140 и 144 победы. [Все настройки и оценки](https://github.com/AnastasiayA26/CL-AT-Craftax/blob/main/results/README.md).

</details>

## 7. Стало ли объяснение хода точнее и короче

На карте 30000 персонажу нужно поставить верстак. Древесины пока нет. Если посмотреть прямо на север от <code>@</code>, первая клетка свободна, а дерево находится через одну клетку. Можно пойти на север и уже оттуда срубить дерево.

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

H-Net, обученная на демонстрациях Qwen, верно указала это дерево и выбрала UP. GPT-2 на демонстрациях GPT-OSS сразу выбрала DO, хотя перед персонажем была пустая клетка. Гибрид на тех же демонстрациях правильно описал путь на север, затем написал, что первым шагом нужно идти вниз, и выдал DOWN.

Все три в итоге поставили верстак. Если смотреть только на выполненную цель, ошибки первого шага останутся незаметными. Если искать в объяснении слово «down», ответ гибрида тоже пройдёт проверку. Поэтому я отдельно смотрела на карту, текст и действие.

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

### Сколько позиций обрабатывала модель

![Сколько позиций обрабатывала центральная сеть](results/pretraining/tokens.svg)

Я считала среднее на один ход, потому что модели заканчивали игру за разное время. У GPT-2 центральная сеть получает токены BPE, у H-Net и гибрида — чанки. В отличие от примера из раздела 3, здесь каждая модель играет сама и видит собственную последовательность наблюдений.

Для Qwen здесь использованы веса GPT-2 после восьми эпох и веса обеих байтовых моделей после двух этапов. На данных GPT-OSS у предобученного гибрида в среднем 1 134 входные байтовые позиции превращались в 370 фрагментов. У GPT-2 тот же тип наблюдения занимал около 327 BPE-токенов. На выходе у гибрида получилось примерно 57 фрагментов против 61 токена у GPT-2. Хотя роутер сжал байтовый вход, центральной сети гибрида всё равно приходилось обрабатывать более длинный вход, чем GPT-2. Декодер к тому же генерировал ответ по байтам.

<details><summary>Входные и выходные токены всех моделей на 30 картах</summary>

В первых двух столбцах длины и в суммах единица измерения у GPT-2 — BPE-токен, у байтовых моделей — байт. Чанки посчитаны отдельно в среднем на ход. Суммы зависят и от того, как долго модель играет.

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

Для этой проверки я объединила ответы на двух наборах карт. Формат проверяется на каждом ходу. Для валидных ответов я проверяла наличие слов, связанных с направлением или действием. Там, где правила для действия нет, проверка проходит по умолчанию. Полное наблюдение оценщик сохранял только на первом шаге. Для каждого старта я сверила текст входа с записью учителя на той же карте. Последний столбец относится лишь к ответам, где удалось проверить хотя бы одно утверждение о состоянии игры.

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

Например, у гибрида на данных GPT-OSS до PPO проверяемые утверждения нашлись в 34 первых ходах из 130. В 30 из них проверка не нашла противоречий. После PPO таких ответов было 32 из 35 проверяемых. Охват слишком мал, чтобы из прироста побед заключить, что агент стал лучше объяснять свои действия.

## Что я узнала о динамической токенизации

<b>Для карты оказалось важно сохранить расположение клеток.</b> Когда я разрешила гибриду расставлять все границы самостоятельно, он после восьми эпох набрал 17% на валидации. После добавления границ клеток и координат — 36%. Дальше я бы разделила эти изменения и проверила каждое по отдельности.

<b>Ответ зависит от того, на чьих примерах и как долго училась модель.</b> На равномерной выборке Qwen с планировщиком лучший результат до PPO на 100 картах у H-Net (78%). На демонстрациях GPT-OSS на тех же картах гибрид догнал и обошёл GPT-2 только после PPO. Различаются число параметров, длительность обучения, устройство входа и объём опыта. Я не могу приписать выигрыш гибрида только токенизации.

<b>Продолжать оптимизировать ratio loss в PPO я бы пока не стала.</b> На 100 картах обе версии гибрида с этой добавкой уступили обычному PPO. Для следующей проверки я бы оставила обычный PPO и несколько раз повторила обучение с разными начальными весами. К разбору объяснений добавила бы пары карт, где меняется положение ровно одного объекта. Тогда можно проверить, меняются ли вместе с ним и объяснение, и действие.

## Приложение. Все достижения Craftax

Из 67 достижений GPT-OSS с уточнённым промптом открыл 12 за 30 тестовых игр и 14 за 1 000 игр при сборе данных. Многие события, например изготовление оружия, не требовались ни в одной из пяти инструкций. Я сохранила все строки, включая нули. Красная часть полосы показывает долю игр с достижением, серая — долю без него. Длина полосы равна 100% для каждой строки.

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

## Как проверить результаты

Для чтения без интернета скачайте [автономный HTML](https://raw.githubusercontent.com/AnastasiayA26/CL-AT-Craftax/main/report.html) и откройте его в браузере. Для скачивания двух полных наборов демонстраций нужен доступ на чтение к датасету. Веса, журналы и результаты по отдельным играм доступны без входа.

[Код](https://github.com/AnastasiayA26/CL-AT-Craftax) · [Команды и соответствие весов запускам](https://github.com/AnastasiayA26/CL-AT-Craftax/blob/main/ARTIFACTS.md) · [Журналы](https://github.com/AnastasiayA26/CL-AT-Craftax/tree/main/logs) · [Результаты по играм](https://github.com/AnastasiayA26/CL-AT-Craftax/tree/main/results)

[Демонстрации и разбиение](https://huggingface.co/datasets/fansic04/craftax-cl-at/tree/main) · [Веса учеников Qwen](https://huggingface.co/fansic04/craftax-cl-at-qwen-policies/tree/main) · [Веса учеников GPT-OSS](https://huggingface.co/fansic04/craftax-cl-at-policies/tree/main) · [Промпт v2](https://github.com/AnastasiayA26/CL-AT-Craftax/blob/main/results/zero_shot/prompt.txt)
