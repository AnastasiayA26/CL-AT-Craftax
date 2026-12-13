"""Observation -> English text, BALROG-style teacher prompt, response parsing.

The SLM input (``slm_input``) follows the format given in the assignment:
instruction, a 9x11 symbolic local map, legend, inventory and HUD, then the
response-format request. It is built only from the decoded public symbolic
observation (``craftax_obs.decode_symbolic``), never from the hidden EnvState.

The teacher prompt (``teacher_messages``) is the BALROG Crafter instruction
template (vendor/BALROG/balrog/environments/crafter/__init__.py) adapted to the
full Craftax action set and achievement list, followed by the same SLM input.
"""
import re

from src.environment.observations import ACHIEVEMENT_NAMES, ACTION_NAMES

GOALS = {
    "place_table": ("Place a crafting table.", "PLACE_TABLE"),
    "make_wood_pickaxe": ("Make a wooden pickaxe.", "MAKE_WOOD_PICKAXE"),
    "collect_stone": ("Collect stone.", "COLLECT_STONE"),
    "make_stone_pickaxe": ("Make a stone pickaxe.", "MAKE_STONE_PICKAXE"),
    "collect_iron": ("Collect iron.", "COLLECT_IRON"),
}
GOAL_IDS = list(GOALS)

# One printable character per block type. Legend lists only the visible ones.
BLOCK_CHARS = {
    "INVALID": "X", "OUT_OF_BOUNDS": "X", "GRASS": ".", "WATER": "~", "STONE": "S",
    "TREE": "T", "WOOD": "W", "PATH": "_", "COAL": "C", "IRON": "I", "DIAMOND": "D",
    "CRAFTING_TABLE": "B", "FURNACE": "F", "SAND": ":", "LAVA": "L", "PLANT": "p",
    "RIPE_PLANT": "P", "WALL": "#", "DARKNESS": "?", "WALL_MOSS": "M", "STALAGMITE": "^",
    "SAPPHIRE": "A", "RUBY": "R", "CHEST": "H", "FOUNTAIN": "O", "FIRE_GRASS": ",",
    "ICE_GRASS": "'", "GRAVEL": "g", "FIRE_TREE": "Y", "ICE_SHRUB": "y",
    "ENCHANTMENT_TABLE_FIRE": "E", "ENCHANTMENT_TABLE_ICE": "e", "NECROMANCER": "N",
    "GRAVE": "G", "GRAVE2": "G", "GRAVE3": "G", "NECROMANCER_VULNERABLE": "n",
}
BLOCK_WORDS = {
    "INVALID": "out of bounds", "OUT_OF_BOUNDS": "out of bounds", "CRAFTING_TABLE": "crafting table",
    "RIPE_PLANT": "ripe plant", "WALL_MOSS": "mossy wall", "FIRE_GRASS": "fire grass",
    "ICE_GRASS": "ice grass", "FIRE_TREE": "fire tree", "ICE_SHRUB": "ice shrub",
    "ENCHANTMENT_TABLE_FIRE": "fire enchantment table", "ENCHANTMENT_TABLE_ICE": "ice enchantment table",
    "NECROMANCER_VULNERABLE": "vulnerable necromancer", "GRAVE2": "grave", "GRAVE3": "grave",
}
ITEM_CHARS = {"TORCH": "!", "LADDER_DOWN": "v", "LADDER_UP": "u", "LADDER_DOWN_BLOCKED": "x"}
ITEM_WORDS = {"TORCH": "torch", "LADDER_DOWN": "ladder down", "LADDER_UP": "ladder up",
              "LADDER_DOWN_BLOCKED": "blocked ladder down"}
DIR_WORDS = {"UP": "north", "DOWN": "south", "LEFT": "west", "RIGHT": "east", "UNKNOWN": "unknown"}


def block_word(name):
    return BLOCK_WORDS.get(name, name.lower().replace("_", " "))


def creature_word(name):
    if name.startswith("MOB_"):
        return "enemy " + name[4:].rstrip("2").lower() + " projectile"
    if name.startswith("PLAYER_"):
        return "your " + name[7:].rstrip("2").lower() + " projectile"
    return name.lower().replace("_", " ")


CREATURE_CHARS = {"ZOMBIE": "z", "COW": "c", "SKELETON": "k", "BAT": "b", "SNAIL": "n", "GNOME_WARRIOR": "w",
                  "GNOME_ARCHER": "r", "ORC_SOLDIER": "o", "ORC_MAGE": "q", "LIZARD": "l", "KOBOLD": "j",
                  "KNIGHT": "h", "ARCHER": "r", "TROLL": "t", "DEEP_THING": "d", "PIGMAN": "f",
                  "FIRE_ELEMENTAL": "i", "FROST_TROLL": "t", "ICE_ELEMENTAL": "i"}


def creature_char(name):
    if name.startswith(("MOB_", "PLAYER_")):
        return "*"
    return CREATURE_CHARS.get(name, "m")


def offset_words(row, col, prow=4, pcol=5):
    dy, dx = row - prow, col - pcol
    parts = []
    if dy:
        parts.append(f"{abs(dy)} {'north' if dy < 0 else 'south'}")
    if dx:
        parts.append(f"{abs(dx)} {'west' if dx < 0 else 'east'}")
    return " ".join(parts) if parts else "here"


def _join(words):
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def _equipment(inv):
    tier = ["", "wooden", "stone", "iron", "diamond"]
    have, lack = [], []
    for tool in ("pickaxe", "sword"):
        (have.append(f"{tier[inv[tool]]} {tool}") if inv[tool] else lack.append(tool))
    (have.append("bow") if inv["bow"] else lack.append("bow"))
    armour = [f"{'iron' if v == 1 else 'diamond'} {k}" for k, v in inv["armour"].items() if v]
    (have.extend(armour) if armour else lack.append("armour"))
    text = ("Equipment: " + _join(have) + ".") if have else ""
    if lack:
        text += (" " if text else "Equipment: ") + "no " + (" or ".join(lack) if len(lack) <= 2 else ", ".join(lack[:-1]) + " or " + lack[-1]) + "."
    ench = [k for k, v in [("sword", inv["sword_enchantment"]), ("bow", inv["bow_enchantment"])] if v]
    ench += [k for k, v in inv["armour_enchantments"].items() if v]
    text += " Enchanted: " + _join(ench) + "." if ench else " No equipment enchantments."
    return text


def _num(x):
    return str(int(x)) if float(x).is_integer() else f"{x:.1f}"


def observation_text(obs):
    """Map, legend, inventory and HUD block (no instruction / format request)."""
    grid, legend, seen_items, seen_mobs, dark = [], {}, [], [], 0
    for r, row in enumerate(obs["map"]):
        line = ""
        for c, cell in enumerate(row):
            if not cell["visible"]:
                ch = "?"
                dark += 1
                legend.setdefault("?", "unseen (dark)")
            else:
                ch = BLOCK_CHARS[cell["block"]]
                if ch != "?" or cell["block"] == "DARKNESS":
                    legend.setdefault(ch, block_word(cell["block"]) if ch != "?" else "unseen (dark)")
                if cell["item"]:
                    ch = ITEM_CHARS[cell["item"]]
                    legend.setdefault(ch, ITEM_WORDS[cell["item"]])
                    if (r, c) != (4, 5):
                        seen_items.append(f"{ITEM_WORDS[cell['item']]} {offset_words(r, c)}")
                if cell["creatures"] and (r, c) != (4, 5):
                    ch = creature_char(cell["creatures"][0])
                    legend.setdefault(ch, "projectile" if ch == "*" else creature_word(cell["creatures"][0]))
                    for m in cell["creatures"]:
                        seen_mobs.append(f"{creature_word(m)} {offset_words(r, c)}")
            if (r, c) == (4, 5):
                ch = "@"
            line += ch
        grid.append(line)
    me = obs["map"][4][5]
    under = block_word(me["block"]) if me["visible"] else "unknown ground"
    legend_items = [f"@ = you, standing on {under}"] + [f"{k} = {v}" for k, v in legend.items() if k != "@"]
    lit = "All cells are lit." if dark == 0 else f"{dark} cells are too dark to see."
    inv, hud, pot = obs["inventory"], obs["hud"], obs["inventory"]["potions"]
    lines = [
        "Local map (9 rows by 11 columns; north is up, east is right):",
        *grid,
        "",
        "Legend: " + "; ".join(legend_items) + ".",
        "Visible items: " + (", ".join(seen_items) if seen_items else "none") + ". "
        "Visible creatures and projectiles: " + (", ".join(seen_mobs) if seen_mobs else "none") + ". " + lit,
        "",
        "Inventory:",
        "  Resources: " + ", ".join(f"{k} {inv[k]}" for k in ("wood", "stone", "coal", "iron", "diamond", "sapphire", "ruby")) + ".",
        f"  Supplies: saplings {inv['sapling']}, torches {inv['torches']}, arrows {inv['arrows']}, books {inv['books']}.",
        "  Potions: " + ", ".join(f"{k} {v}" for k, v in pot.items()) + ".",
        "  " + _equipment(inv),
        "",
        "HUD:",
        f"  Health {_num(hud['health'])}, food {_num(hud['food'])}, drink {_num(hud['drink'])}, "
        f"energy {_num(hud['energy'])}, mana {_num(hud['mana'])}, XP {_num(hud['xp'])}.",
        f"  Dexterity {_num(hud['dexterity'])}, strength {_num(hud['strength'])}, intelligence {_num(hud['intelligence'])}. "
        f"Facing {DIR_WORDS[obs['facing']]}.",
        f"  Floor {hud['floor']}, daylight {hud['light']:.1f}. "
        + ("Asleep." if hud["is_sleeping"] else "Resting." if hud["is_resting"] else "Awake and not resting."),
        "  Learned spells: " + (_join([s for s, k in [("fireball", "learned_fireball"), ("iceball", "learned_iceball")] if hud[k]])
                                if hud["learned_fireball"] or hud["learned_iceball"] else "none")
        + f". Floor cleared: {'yes' if hud['ladder_open'] else 'no'}. Boss vulnerable: {'yes' if hud['boss_vulnerable'] else 'no'}.",
    ]
    return "\n".join(lines)


FORMAT_REQUEST = (
    "Explain your next move in English, then give exactly one Craftax action.\n"
    "Use this format:\n"
    "<reasoning>your reason for this move</reasoning>\n"
    "<action>ACTION_NAME</action>"
)


def with_history(text, history, k=8):
    """Optional short memory for the SLM: the last k executed actions, inserted before the format request (the map lines
    keep their place). The teacher's BALROG prompt already contains the action history; without this line the SLM does not."""
    last = list(history)[-k:]
    line = "Previous actions (oldest first): " + (", ".join(last) if last else "none") + "."
    head, tail = text.rsplit("\n\n" + FORMAT_REQUEST, 1)
    assert tail == ""
    return head + "\n\n" + line + "\n\n" + FORMAT_REQUEST


def slm_input(obs, goal_id):
    """The compact English input shared by the teacher and every SLM."""
    return (
        "You are playing Craftax. Choose one action for this turn.\n"
        f"Goal: {GOALS[goal_id][0]}\n\n"
        + observation_text(obs)
        + "\n\n" + FORMAT_REQUEST
    )


# --------------------------------------------------------------------------------------
# BALROG instruction prompt adapted from Crafter to full Craftax.
_ACTION_DESC = {
    "NOOP": "do nothing", "LEFT": "move west (or turn west if blocked)",
    "RIGHT": "move east (or turn east if blocked)", "UP": "move north (or turn north if blocked)",
    "DOWN": "move south (or turn south if blocked)",
    "DO": "multiuse action to collect material, drink from water, eat, open a chest and hit the creature in front",
    "SLEEP": "sleep when energy level is below maximum", "PLACE_STONE": "place a stone in front",
    "PLACE_TABLE": "place a crafting table in front (needs wood)", "PLACE_FURNACE": "place a furnace in front (needs stone, near a table)",
    "PLACE_PLANT": "place a sapling in front on grass",
    "MAKE_WOOD_PICKAXE": "craft a wood pickaxe with a nearby table and wood in inventory",
    "MAKE_STONE_PICKAXE": "craft a stone pickaxe with a nearby table, wood, and stone in inventory",
    "MAKE_IRON_PICKAXE": "craft an iron pickaxe with a nearby table and furnace, wood, stone, coal, and iron in inventory",
    "MAKE_WOOD_SWORD": "craft a wood sword with a nearby table and wood in inventory",
    "MAKE_STONE_SWORD": "craft a stone sword with a nearby table, wood, and stone in inventory",
    "MAKE_IRON_SWORD": "craft an iron sword with a nearby table and furnace, wood, stone, coal, and iron in inventory",
    "REST": "rest to recover health", "DESCEND": "go down a ladder you stand on", "ASCEND": "go up a ladder you stand on",
    "MAKE_DIAMOND_PICKAXE": "craft a diamond pickaxe with a nearby table, wood and diamonds",
    "MAKE_DIAMOND_SWORD": "craft a diamond sword with a nearby table, wood and diamonds",
    "MAKE_IRON_ARMOUR": "craft iron armour with a nearby table and furnace, iron and coal",
    "MAKE_DIAMOND_ARMOUR": "craft diamond armour with a nearby table and diamonds",
    "SHOOT_ARROW": "shoot an arrow with a bow", "MAKE_ARROW": "craft arrows with a nearby table, wood and stone",
    "CAST_FIREBALL": "cast a learned fireball", "CAST_ICEBALL": "cast a learned iceball",
    "PLACE_TORCH": "place a torch in front", "DRINK_POTION_RED": "drink a red potion",
    "DRINK_POTION_GREEN": "drink a green potion", "DRINK_POTION_BLUE": "drink a blue potion",
    "DRINK_POTION_PINK": "drink a pink potion", "DRINK_POTION_CYAN": "drink a cyan potion",
    "DRINK_POTION_YELLOW": "drink a yellow potion", "READ_BOOK": "read a book to learn a spell",
    "ENCHANT_SWORD": "enchant your sword at an enchantment table", "ENCHANT_ARMOUR": "enchant your armour at an enchantment table",
    "MAKE_TORCH": "craft torches with a nearby table, wood and coal",
    "LEVEL_UP_DEXTERITY": "spend XP on dexterity", "LEVEL_UP_STRENGTH": "spend XP on strength",
    "LEVEL_UP_INTELLIGENCE": "spend XP on intelligence", "ENCHANT_BOW": "enchant your bow at an enchantment table",
}


def _title(name):
    return name.replace("_", " ").title()


def _balrog_system(version):
    """version 1 = the prompt of the original zero-shot run and the 1,000-episode collection. version 2 states the cost of the
    crafting table (2 wood, vendor/craftax game_logic.py) in the two places where version 1 only says "wood"; nothing else differs."""
    desc = dict(_ACTION_DESC)
    table = "A crafting table costs wood and must be"
    if version == 2:
        desc["PLACE_TABLE"] = "place a crafting table in front (needs 2 wood)"
        table = "A crafting table costs 2 wood and must be"
    return _BALROG_TEMPLATE.replace("@ACTIONS@", ",\n".join(f"{a}: {desc[a]}" for a in ACTION_NAMES)).replace("@TABLE@", table)


_BALROG_TEMPLATE = (
    "You are an agent playing Craftax. The following are the only valid actions you can take in the game, "
    "followed by a short description of each action:\n\n"
    + "@ACTIONS@"
    + ".\n\nThese are the game achievements you can get:\n"
    + "\n".join(f"{i + 1}. {_title(a)}" for i, a in enumerate(ACHIEVEMENT_NAMES))
    + "\n\nGame rules you must respect: moving into a tree, stone, table, water or lava does not move you but turns you "
    "to face it. DO acts on the cell you are facing. DO on a tree gives 1 wood. @TABLE@ "
    "placed on a free cell in front of you. Crafting requires a table within one cell (diagonals count). A wood pickaxe "
    "costs 1 wood; a stone pickaxe costs 1 wood and 1 stone. Stone and coal need a wood pickaxe; iron needs a stone pickaxe. "
    "Never walk into lava.\n"
    "Survival: health, food, drink and energy range from 0 to 9; if food, drink or energy reaches 0 you lose health "
    "and at health 0 you die. Drink by facing water and pressing DO; eat by hitting a cow with DO until it is eaten. "
    "Sleep when energy is low and you are safe. Zombies (melee) and skeletons (arrows) attack you: when one is next "
    "to you, face it and press DO repeatedly to kill it, or walk away from it. If an action did not change your "
    "inventory or position the last few times, it does not work here: do something else.\n\n"
    "In a moment I will present your current observation: the instruction for this episode, a local map, a legend, "
    "your inventory and HUD. Your goal is to complete the instruction as quickly as possible while staying alive.\n\n"
    "PLAY!"
)
BALROG_SYSTEM = _balrog_system(1)
BALROG_SYSTEM_V2 = _balrog_system(2)


_SKIP = {"GRASS", "SAND", "PATH", "DARKNESS", "FIRE_GRASS", "ICE_GRASS", "GRAVEL"}


def _precise(dr, dc):
    """BALROG describe_loc_precise: '1 step south and 4 steps west'."""
    d = []
    if dr:
        d.append(f"{abs(dr)} step{'s' if abs(dr) > 1 else ''} {'north' if dr < 0 else 'south'}")
    if dc:
        d.append(f"{abs(dc)} step{'s' if abs(dc) > 1 else ''} {'west' if dc < 0 else 'east'}")
    return " and ".join(d) if d else "at your location"


def balrog_view(obs, history=()):
    """BALROG Crafter-style language observation (describe_env with unique_items=True,
    precise_location=True, skipping ground tiles) built from the same visible 9x11 map,
    plus the recent action history BALROG keeps in its prompt."""
    best = {}
    for r, row in enumerate(obs["map"]):
        for c, cell in enumerate(row):
            if (r, c) == (4, 5) or not cell["visible"]:
                continue
            names = [] if cell["block"] in _SKIP else [block_word(cell["block"])]
            names += [creature_word(m) for m in cell["creatures"]]
            if cell["item"]:
                names.append(ITEM_WORDS[cell["item"]])
            for n in names:
                d = abs(r - 4) + abs(c - 5)
                if n not in best or d < best[n][0]:
                    best[n] = (d, _precise(r - 4, c - 5))
    lines = (["You see:"] + [f"- {n} {loc}" for n, (d, loc) in sorted(best.items(), key=lambda kv: kv[1][0])]
             if best else ["You see nothing away from you."])
    off = {"UP": (3, 5), "DOWN": (5, 5), "LEFT": (4, 4), "RIGHT": (4, 6)}.get(obs["facing"])
    front = "nothing"
    if off:
        cell = obs["map"][off[0]][off[1]]
        if cell["visible"]:
            front = (creature_word(cell["creatures"][0]) if cell["creatures"] else block_word(cell["block"]))
    lines.append(f"You face {front} at your front ({DIR_WORDS[obs['facing']]}).")
    if history:
        lines.append("Your last actions (oldest first): " + ", ".join(history[-4:]) + ".")
    alerts = []
    for name, (dr, dc) in {"north": (-1, 0), "south": (1, 0), "west": (0, -1), "east": (0, 1)}.items():
        cell = obs["map"][4 + dr][5 + dc]
        foes = [m for m in cell["creatures"] if m in ("ZOMBIE", "SKELETON", "GNOME_WARRIOR", "ORC_SOLDIER",
                                                       "KNIGHT", "TROLL", "LIZARD", "KOBOLD", "ARCHER")]
        if cell["visible"] and foes:
            alerts.append(f"a {creature_word(foes[0])} is right next to you to the {name}")
    if any(m.startswith("MOB_") for row in obs["map"] for c in row for m in c["creatures"]):
        alerts.append("enemy projectiles are flying nearby")
    hud = obs["hud"]
    for k in ("health", "food", "drink", "energy"):
        if hud[k] <= 3:
            alerts.append(f"your {k} is low ({_num(hud[k])})")
    if len(history) >= 4 and len(set(history[-4:])) == 1:
        alerts.append(f"you repeated {history[-1]} 4 times; if nothing changed, it is not working")
    lines.append("Alerts: " + ("; ".join(alerts) + "." if alerts else "none."))
    return "\n".join(lines)


def teacher_messages(slm_text, advice=None, view=None, system=None):
    """Chat messages for the teacher LLM: SLM text + BALROG-style language view (+ optional hint)."""
    user = slm_text
    if view:
        user = (slm_text.replace(FORMAT_REQUEST, "").rstrip() + "\n\nLanguage observation:\n" + view
                + "\n\n" + FORMAT_REQUEST)
    if advice:
        action, note = advice
        user = (user.replace(FORMAT_REQUEST, "").rstrip()
                + "\n\nHint for this turn: " + action + ". Basis: " + note
                + "\nThe hint comes from an exact shortest-path search on this map plus the crafting recipes and is "
                  "almost always correct, so choose it unless the map clearly shows it is impossible. Write the "
                  "reasoning as your own first-person thought in one or two short sentences. Cite only facts "
                  "visible in the observation above (map cells with directions and distances, inventory counts, "
                  "HUD values) and say how the action moves you toward the goal. Never mention the hint, a "
                  "navigator, a planner or a recommendation; state the facts yourself.\n"
                  "Examples of the expected style (different situations):\n"
                  "<reasoning>No iron is visible on the map and open ground continues to the north, so I explore "
                  "north to find some.</reasoning>\n"
                  "<reasoning>The nearest stone is 2 south 3 east and water blocks the direct way, so I first go "
                  "east along the open grass.</reasoning>\n"
                  "<reasoning>I have 2 wood and the grass cell east of me is free, so I place the crafting table "
                  "there.</reasoning>\n\n" + FORMAT_REQUEST)
    return [{"role": "system", "content": system or BALROG_SYSTEM}, {"role": "user", "content": user}]


# --------------------------------------------------------------------------------------
_RESPONSE = re.compile(r"\s*<reasoning>(?P<r>.*?)</reasoning>\s*<action>\s*(?P<a>[A-Za-z_ ]+?)\s*</action>\s*", re.S)


def parse_response(raw):
    """Return reasoning, parsed action name, and whether both tags + a valid action exist."""
    if not isinstance(raw, str):
        return {"reasoning": "", "action": None, "valid": False, "has_tags": False}
    m = _RESPONSE.search(raw)
    has_tags = all(t in raw for t in ("<reasoning>", "</reasoning>", "<action>", "</action>"))
    if not m:
        a = re.search(r"<action>\s*([A-Za-z_ ]+?)\s*</action>", raw)
        act = a.group(1).strip().upper().replace(" ", "_") if a else None
        return {"reasoning": "", "action": act if act in ACTION_NAMES else None, "valid": False, "has_tags": has_tags}
    act = m.group("a").strip().upper().replace(" ", "_")
    ok = act in ACTION_NAMES and bool(m.group("r").strip())
    return {"reasoning": m.group("r").strip(), "action": act if act in ACTION_NAMES else None,
            "valid": ok, "has_tags": has_tags}


LEAK = re.compile(r"navigator|\bhint|recommend|suggest|planner|shortest-path search", re.I)


def mentions_advice(reasoning):
    return bool(LEAK.search(reasoning or ""))


def format_response(reasoning, action):
    return f"<reasoning>{reasoning}</reasoning>\n<action>{action}</action>"
