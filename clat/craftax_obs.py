"""Observation-only text adapter for full Craftax-Symbolic-v1.

Only ``decode_symbolic`` supplies policy observations. It consumes the official
renderer vector, never EnvState. Achievements are accessed solely by ``step``
for outcome metrics. Numeric enum tables are checked against installed Craftax
when the first episode starts. JAX is loaded lazily, allowing stdlib-only tests.
"""
from functools import lru_cache
import json
import math
import os


GOALS = [
    {"id": "place_table", "instruction": "Place a crafting table.", "achievement": "PLACE_TABLE"},
    {"id": "make_wood_pickaxe", "instruction": "Craft a wood pickaxe.", "achievement": "MAKE_WOOD_PICKAXE"},
    {"id": "collect_stone", "instruction": "Collect stone.", "achievement": "COLLECT_STONE"},
    {"id": "make_stone_pickaxe", "instruction": "Craft a stone pickaxe.", "achievement": "MAKE_STONE_PICKAXE"},
    {"id": "collect_iron", "instruction": "Collect iron.", "achievement": "COLLECT_IRON"},
]

# Indexed by numeric enum VALUE, not enum declaration order.
ACTION_NAMES = """NOOP LEFT RIGHT UP DOWN DO SLEEP PLACE_STONE PLACE_TABLE
PLACE_FURNACE PLACE_PLANT MAKE_WOOD_PICKAXE MAKE_STONE_PICKAXE MAKE_IRON_PICKAXE
MAKE_WOOD_SWORD MAKE_STONE_SWORD MAKE_IRON_SWORD REST DESCEND ASCEND
MAKE_DIAMOND_PICKAXE MAKE_DIAMOND_SWORD MAKE_IRON_ARMOUR MAKE_DIAMOND_ARMOUR
SHOOT_ARROW MAKE_ARROW CAST_FIREBALL CAST_ICEBALL PLACE_TORCH DRINK_POTION_RED
DRINK_POTION_GREEN DRINK_POTION_BLUE DRINK_POTION_PINK DRINK_POTION_CYAN
DRINK_POTION_YELLOW READ_BOOK ENCHANT_SWORD ENCHANT_ARMOUR MAKE_TORCH
LEVEL_UP_DEXTERITY LEVEL_UP_STRENGTH LEVEL_UP_INTELLIGENCE ENCHANT_BOW""".split()

ACHIEVEMENT_NAMES = """COLLECT_WOOD PLACE_TABLE EAT_COW COLLECT_SAPLING COLLECT_DRINK
MAKE_WOOD_PICKAXE MAKE_WOOD_SWORD PLACE_PLANT DEFEAT_ZOMBIE COLLECT_STONE
PLACE_STONE EAT_PLANT DEFEAT_SKELETON MAKE_STONE_PICKAXE MAKE_STONE_SWORD WAKE_UP
PLACE_FURNACE COLLECT_COAL COLLECT_IRON COLLECT_DIAMOND MAKE_IRON_PICKAXE
MAKE_IRON_SWORD MAKE_ARROW MAKE_TORCH PLACE_TORCH MAKE_DIAMOND_SWORD
MAKE_IRON_ARMOUR MAKE_DIAMOND_ARMOUR ENTER_GNOMISH_MINES ENTER_DUNGEON ENTER_SEWERS
ENTER_VAULT ENTER_TROLL_MINES ENTER_FIRE_REALM ENTER_ICE_REALM ENTER_GRAVEYARD
DEFEAT_GNOME_WARRIOR DEFEAT_GNOME_ARCHER DEFEAT_ORC_SOLIDER DEFEAT_ORC_MAGE
DEFEAT_LIZARD DEFEAT_KOBOLD DEFEAT_TROLL DEFEAT_DEEP_THING DEFEAT_PIGMAN
DEFEAT_FIRE_ELEMENTAL DEFEAT_FROST_TROLL DEFEAT_ICE_ELEMENTAL DAMAGE_NECROMANCER
DEFEAT_NECROMANCER EAT_BAT EAT_SNAIL FIND_BOW FIRE_BOW COLLECT_SAPPHIRE
LEARN_FIREBALL CAST_FIREBALL LEARN_ICEBALL CAST_ICEBALL COLLECT_RUBY
MAKE_DIAMOND_PICKAXE OPEN_CHEST DRINK_POTION ENCHANT_SWORD ENCHANT_ARMOUR
DEFEAT_KNIGHT DEFEAT_ARCHER""".split()

BLOCK_NAMES = """INVALID OUT_OF_BOUNDS GRASS WATER STONE TREE WOOD PATH COAL IRON
DIAMOND CRAFTING_TABLE FURNACE SAND LAVA PLANT RIPE_PLANT WALL DARKNESS WALL_MOSS
STALAGMITE SAPPHIRE RUBY CHEST FOUNTAIN FIRE_GRASS ICE_GRASS GRAVEL FIRE_TREE
ICE_SHRUB ENCHANTMENT_TABLE_FIRE ENCHANTMENT_TABLE_ICE NECROMANCER GRAVE GRAVE2
GRAVE3 NECROMANCER_VULNERABLE""".split()
ITEM_NAMES = "NONE TORCH LADDER_DOWN LADDER_UP LADDER_DOWN_BLOCKED".split()

# Renderer order differs from MobType: melee, passive, ranged, enemy projectile,
# player projectile; each class has eight slots. Preserve both projectile types
# and owners, including the duplicate-looking ARROW2/FIREBALL2/ICEBALL2 channels.
_PROJECTILES = "ARROW DAGGER FIREBALL ICEBALL ARROW2 SLIMEBALL FIREBALL2 ICEBALL2".split()
CREATURE_NAMES = (
    "ZOMBIE GNOME_WARRIOR ORC_SOLDIER LIZARD KNIGHT TROLL PIGMAN FROST_TROLL".split()
    + ["COW", "BAT", "SNAIL"] + [f"PASSIVE_TYPE_{n}" for n in range(3, 8)]
    + "SKELETON GNOME_ARCHER ORC_MAGE KOBOLD ARCHER DEEP_THING FIRE_ELEMENTAL ICE_ELEMENTAL".split()
    + ["MOB_" + name for name in _PROJECTILES]
    + ["PLAYER_" + name for name in _PROJECTILES]
)
_ROWS, _COLS, _CHANNELS = 9, 11, 83
_MAP_SIZE = _ROWS * _COLS * _CHANNELS
_RESOURCE_NAMES = "wood stone coal iron diamond sapphire ruby sapling torches arrows".split()
_POTION_COLORS = "red green blue pink cyan yellow".split()
_ARMOUR_PARTS = "helmet chestplate leggings boots".split()
_INTRINSICS = "health food drink energy mana xp dexterity strength intelligence".split()


def _number(value):
    """Remove float32 normalization noise, retaining fractional health/light."""
    nearest = round(value)
    return int(nearest) if abs(value - nearest) < 1e-5 else round(value, 6)


def decode_symbolic(symbolic):
    """Decode the official flat symbolic observation into JSON-safe public data.

    Map row increases downward and column increases rightward. The player is
    at row 4, column 5; that cell retains its actual block, item and creatures.
    Potions retain color labels: their randomized effects are not observable.
    """
    try:
        # JAX/NumPy transfer once; iterating a device array dispatches one scalar
        # operation per feature and would dominate thousands of teacher steps.
        if hasattr(symbolic, "tolist"):
            symbolic = symbolic.tolist()
        flat = [float(value) for value in symbolic]
    except (TypeError, ValueError) as exc:
        raise ValueError("Expected a flat numeric Craftax symbolic vector") from exc
    if len(flat) != _MAP_SIZE + 51 or not all(math.isfinite(x) for x in flat):
        raise ValueError(f"Expected {_MAP_SIZE + 51} finite symbolic values, got {len(flat)}")
    cells = []
    for row in range(_ROWS):
        cells.append([])
        for column in range(_COLS):
            start = (row * _COLS + column) * _CHANNELS
            features = flat[start : start + _CHANNELS]
            if features[-1] <= 0.5:
                cell = {"visible": False, "block": "DARKNESS", "item": None, "creatures": []}
            else:
                block_id = max(range(37), key=features.__getitem__)
                item_id = max(range(5), key=lambda i: features[37 + i])
                cell = {
                    "visible": True,
                    "block": BLOCK_NAMES[block_id],
                    "item": ITEM_NAMES[item_id] if item_id else None,
                    "creatures": [CREATURE_NAMES[i] for i in range(40) if features[42 + i] > 0.5],
                }
            cells[-1].append(cell)

    tail = flat[_MAP_SIZE:]
    inventory = {name: int(round((tail[i] * 10) ** 2)) for i, name in enumerate(_RESOURCE_NAMES)}
    inventory.update({
        "books": int(round(tail[10] * 2)),
        "pickaxe": int(round(tail[11] * 4)),
        "sword": int(round(tail[12] * 4)),
        "sword_enchantment": int(round(tail[13])),
        "bow_enchantment": int(round(tail[14])),
        "bow": int(round(tail[15])),
        "potions": {name: int(round((tail[16 + i] * 10) ** 2)) for i, name in enumerate(_POTION_COLORS)},
        "armour": {name: int(round(tail[35 + i] * 2)) for i, name in enumerate(_ARMOUR_PARTS)},
        "armour_enchantments": {name: int(round(tail[39 + i])) for i, name in enumerate(_ARMOUR_PARTS)},
    })
    hud = {name: _number(tail[22 + i] * 10) for i, name in enumerate(_INTRINSICS)}
    hud.update({
        "light": _number(tail[43]),
        "is_sleeping": bool(tail[44] > 0.5),
        "is_resting": bool(tail[45] > 0.5),
        "learned_fireball": bool(tail[46] > 0.5),
        "learned_iceball": bool(tail[47] > 0.5),
        "floor": int(round(tail[48] * 10)),
        "ladder_open": bool(tail[49] > 0.5),
        "boss_vulnerable": bool(tail[50] > 0.5),
    })
    direction = tail[31:35]
    facing = ACTION_NAMES[1 + max(range(4), key=direction.__getitem__)] if max(direction) > 0.5 else "UNKNOWN"
    return {"map": cells, "agent_cell": {"row": 4, "column": 5}, "facing": facing, "inventory": inventory, "hud": hud}


def _observation_texts(observed, goal):
    goal_line = f"Goal: {goal['achievement']}. {goal['instruction']}"
    equipment_key = "Tool tiers: 0=none,1=wood,2=stone,3=iron,4=diamond; armour: 0=none,1=iron,2=diamond; enchantments: 0=none,1=fire,2=ice."
    detailed = [goal_line, "Visible local map: (dx,dy) from player; right=+dx, down=+dy. Player at (0,0), underlying tile included."]
    compact = [goal_line, "Local map 9x11: rows top-to-bottom, columns left-to-right; @=player with underlying tile; ?=darkness."]
    legend = {}
    alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    for row, cells in enumerate(observed["map"]):
        tokens = []
        for column, cell in enumerate(cells):
            description = cell["block"]
            if not cell["visible"]:
                token = "?"
            else:
                token = alphabet[BLOCK_NAMES.index(cell["block"])]
                legend[token] = cell["block"]
                if cell["item"]:
                    code = "i" + str(ITEM_NAMES.index(cell["item"]))
                    legend[code] = cell["item"]
                    token += "+" + code
                    description += " + " + cell["item"]
                for creature in cell["creatures"]:
                    code = "m" + str(CREATURE_NAMES.index(creature))
                    legend[code] = creature
                    token += "+" + code
                    description += " + " + creature
            if row == 4 and column == 5:
                token = "@" + token
                description += " [PLAYER]"
            tokens.append(token)
            detailed.append(f"({column - 5:+d},{row - 4:+d}) {description}")
        compact.append(" ".join(tokens))
    compact.append("Legend: " + ";".join(f"{key}={value}" for key, value in legend.items()))
    for output in (detailed, compact):
        output.extend([
            "Facing: " + observed["facing"],
            "Inventory: " + json.dumps(observed["inventory"], separators=(",", ":")),
            "HUD: " + json.dumps(observed["hud"], separators=(",", ":")),
            equipment_key,
        ])
    return "\n".join(detailed), "\n".join(compact)


@lru_cache(maxsize=1)
def _runtime():
    # Keep environment simulation off the teacher/student GPUs. Explicit CPU
    # placement also works if another library imported JAX before this module.
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax
    from craftax.craftax.constants import Action, Achievement, BlockType, ItemType, OBS_DIM
    from craftax.craftax_env import make_craftax_env_from_name

    for enum, names in [(Action, ACTION_NAMES), (Achievement, ACHIEVEMENT_NAMES), (BlockType, BLOCK_NAMES), (ItemType, ITEM_NAMES)]:
        actual = {member.value: member.name for member in enum}
        if actual != dict(enumerate(names)):
            raise RuntimeError(f"Installed Craftax {enum.__name__} differs from adapter schema")
    if tuple(OBS_DIM) != (_ROWS, _COLS):
        raise RuntimeError("Installed Craftax observation dimensions differ from adapter schema")
    env = make_craftax_env_from_name("Craftax-Symbolic-v1", auto_reset=False)
    params = env.default_params
    # Cache one environment and compiled functions across all episodes; rebuilding
    # bound jitted methods for each seed would repeatedly compile world generation.
    reset = jax.jit(env.reset_env, backend="cpu")
    step = jax.jit(env.step_env, backend="cpu")
    return jax, params, reset, step


class CraftaxEpisode:
    """One independent goal-conditioned episode; actions never trigger autoreset.

    ``terminated`` means the goal or a natural game ending occurred. ``truncated``
    means a time limit stopped an otherwise live episode. ``game_terminal`` and
    ``game_terminal_reason`` always describe the actual environment result,
    separately from the goal wrapper's ``done`` / ``stop_reason``.
    """

    def __init__(self, seed: int, goal_id: str, max_steps: int = 300):
        if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**32:
            raise ValueError("seed must be an unsigned 32-bit integer")
        if not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        matches = [goal for goal in GOALS if goal["id"] == goal_id]
        if not matches:
            raise ValueError(f"Unknown goal_id: {goal_id!r}")
        self.goal = dict(matches[0])
        self.max_steps = max_steps
        self.steps = 0
        self.done = False
        self._jax, self._params, reset, self._step_fn = _runtime()
        with self._jax.default_device(self._jax.devices("cpu")[0]):
            self._key, reset_key = self._jax.random.split(self._jax.random.PRNGKey(seed))
            self._obs, self._state = reset(reset_key, self._params)
        self._achievements = self._read_achievements()

    def _read_achievements(self):
        # Metrics only. This function is never used by observation serialization.
        return {ACHIEVEMENT_NAMES[i] for i, value in enumerate(self._jax.device_get(self._state.achievements).tolist()) if value}

    def observation(self) -> dict:
        observed = decode_symbolic(self._obs)
        observation_text, compact_input = _observation_texts(observed, self.goal)
        return {**observed, "goal": {"id": self.goal["id"], "instruction": self.goal["instruction"]}, "observation_text": observation_text, "compact_input": compact_input}

    def step(self, action_name: str) -> dict:
        if self.done:
            raise RuntimeError("Episode already ended; create a new CraftaxEpisode")
        if action_name not in ACTION_NAMES:
            raise ValueError(f"Unknown Craftax action: {action_name!r}")
        with self._jax.default_device(self._jax.devices("cpu")[0]):
            self._key, step_key = self._jax.random.split(self._key)
            self._obs, self._state, reward, game_done, _info = self._step_fn(
                step_key, self._state, ACTION_NAMES.index(action_name), self._params
            )
        self.steps += 1
        achievements = self._read_achievements()
        new_achievements = achievements - self._achievements
        self._achievements = achievements
        goal_success = self.goal["achievement"] in achievements
        game_terminal = bool(game_done)
        health = float(self._obs[_MAP_SIZE + 22]) * 10
        game_reason = None
        if game_terminal:
            # is_game_over has exactly three causes; no hidden state is needed.
            game_reason = "death" if health <= 0 else (
                "environment_time_limit" if self.steps >= int(self._params.max_timesteps) else "boss_defeated"
            )
        terminated = goal_success or (game_terminal and game_reason != "environment_time_limit")
        truncated = not terminated and (self.steps >= self.max_steps or game_reason == "environment_time_limit")
        self.done = bool(terminated or truncated)
        stop_reason = ("goal_success" if goal_success else game_reason) or ("step_limit" if truncated else None)
        return {
            "reward": float(reward), "done": self.done,
            "terminated": bool(terminated), "truncated": bool(truncated),
            "new_achievements": [name for name in ACHIEVEMENT_NAMES if name in new_achievements],
            "achievements": [name for name in ACHIEVEMENT_NAMES if name in achievements],
            "goal_success": bool(goal_success), "steps": self.steps,
            "game_terminal": game_terminal, "game_terminal_reason": game_reason,
            "stop_reason": stop_reason,
        }
