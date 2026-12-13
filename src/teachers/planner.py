"""Visible-map navigator that advises the teacher LLM.

Inputs: the decoded public observation (9x11 map, inventory, HUD, facing) and
the actions this episode has executed. It keeps a dead-reckoned memory of tiles
it has seen on the current floor (the same information a player could recall);
it never reads the hidden EnvState. Output: a suggested action and a short
English explanation that cites visible tiles with directions and distances.
The teacher LLM sees the advice and writes its own reasoning + action; the SLM
never sees the advice.
"""
from collections import Counter, deque

from src.environment.prompts import block_word, offset_words

DIR = {"UP": (-1, 0), "DOWN": (1, 0), "LEFT": (0, -1), "RIGHT": (0, 1)}
DWORD = {"UP": "north", "DOWN": "south", "LEFT": "west", "RIGHT": "east"}
SOLID = set("""STONE TREE COAL IRON DIAMOND CRAFTING_TABLE FURNACE PLANT RIPE_PLANT WALL WALL_MOSS
STALAGMITE RUBY SAPPHIRE CHEST FOUNTAIN FIRE_TREE ENCHANTMENT_TABLE_FIRE ENCHANTMENT_TABLE_ICE
GRAVE GRAVE2 GRAVE3 NECROMANCER""".split())
BLOCKED = SOLID | {"INVALID", "OUT_OF_BOUNDS", "DARKNESS", "WATER", "LAVA"}
WOOD = {"TREE"}
HOSTILE = {"ZOMBIE", "SKELETON", "GNOME_WARRIOR", "ORC_SOLDIER", "LIZARD", "KNIGHT", "TROLL", "PIGMAN",
           "FROST_TROLL", "GNOME_ARCHER", "ORC_MAGE", "KOBOLD", "ARCHER", "DEEP_THING"}


def add(a, b):
    return a[0] + b[0], a[1] + b[1]


def has_mob(cell):
    return any(not n.startswith(("MOB_", "PLAYER_")) for n in cell.get("creatures", ()))


def passable(cell):
    return cell is not None and cell["visible"] and cell["block"] not in BLOCKED and not has_mob(cell)


class Navigator:
    def __init__(self, goal_id):
        self.goal = goal_id
        self.reset_memory()

    def reset_memory(self):
        self.pos = (0, 0)
        self.floor = None
        self.visible = {}
        self.known = {}
        self.visits = Counter()
        self.last_obs = None

    # ---------------------------------------------------------------- memory
    def _rel(self, p):
        """Map memory coordinate -> (row, col) in the current 9x11 window."""
        return p[0] - self.pos[0] + 4, p[1] - self.pos[1] + 5

    def _where(self, p):
        r, c = self._rel(p)
        return offset_words(r, c)

    def update(self, obs, last_action):
        floor = obs["hud"]["floor"]
        if self.floor is not None and floor != self.floor:
            self.reset_memory()
        if self.last_obs is not None and last_action in DIR:
            # Movement succeeded iff the destination was passable and the player was awake.
            dest = add(self.pos, DIR[last_action])
            hud = self.last_obs["hud"]
            if passable(self.visible.get(dest)) and not (hud["is_sleeping"] or hud["is_resting"]):
                self.pos = dest
        self.floor = floor
        self.visits[self.pos] += 1
        self.visible = {}
        for r, row in enumerate(obs["map"]):
            for c, cell in enumerate(row):
                if cell["visible"]:
                    p = (self.pos[0] + r - 4, self.pos[1] + c - 5)
                    self.visible[p] = cell
                    self.known[p] = cell["block"]
        self.last_obs = obs

    # ---------------------------------------------------------------- search
    def routes(self):
        start = self.pos
        routes = {start: (0, None)}
        self.parent = {start: None}
        q = deque([start])
        while q:
            p = q.popleft()
            d, first = routes[p]
            for a, off in DIR.items():
                n = add(p, off)
                if n not in routes and passable(self.visible.get(n)):
                    routes[n] = (d + 1, first or a)
                    self.parent[n] = (p, a)
                    q.append(n)
        return routes

    def path_words(self, p):
        """Describe the open route to p as runs, e.g. '2 north, then 3 east'."""
        moves = []
        while self.parent.get(p):
            p, a = self.parent[p]
            moves.append(a)
        moves.reverse()
        runs = []
        for a in moves:
            if runs and runs[-1][0] == a:
                runs[-1][1] += 1
            else:
                runs.append([a, 1])
        return ", then ".join(f"{k} {DWORD[a]}" for a, k in runs[:3]) + (" and onward" if len(runs) > 3 else "")

    def harvest(self, routes, blocks, facing, verb="collect it"):
        best = None
        for p, (d, first) in routes.items():
            for a, off in DIR.items():
                t = add(p, off)
                cell = self.visible.get(t)
                if not cell or cell["block"] not in blocks or has_mob(cell):
                    continue
                name, where = block_word(cell["block"]), self._where(t)
                if d == 0 and facing == a:
                    cand = (0, 0, "DO", f"I am facing the {name} directly {DWORD[a]} of me, so DO will {verb}.")
                elif d == 0:
                    cand = (1, 1, a, f"The {name} is adjacent to the {DWORD[a]}; pressing {a} turns me to face it "
                                     f"(it blocks movement) so I can then {verb}.")
                else:
                    cand = (d + 1, 2, first, f"The nearest reachable {name} is {where}. The open route to stand next "
                                             f"to it goes {self.path_words(p)}, so I move {DWORD[first]} now.")
                if best is None or cand[:2] < best[:2]:
                    best = cand
        return best[2:] if best else None

    def near_table(self):
        return any(c["block"] == "CRAFTING_TABLE" for p, c in self.visible.items()
                   if max(abs(p[0] - self.pos[0]), abs(p[1] - self.pos[1])) == 1)

    def go_to_table(self, routes, craft, ingredients):
        tables = [p for p, c in self.visible.items() if c["block"] == "CRAFTING_TABLE"]
        if self.near_table():
            return craft, f"A crafting table is right next to me and I have {ingredients}, so I can craft now."
        best = None
        for p, (d, first) in routes.items():
            if first and any(max(abs(p[0] - t[0]), abs(p[1] - t[1])) == 1 for t in tables):
                if best is None or d < best[0]:
                    best = (d, first)
        if best:
            t = min(tables, key=lambda t: abs(t[0] - self.pos[0]) + abs(t[1] - self.pos[1]))
            dest = min((p for p, (d, f) in routes.items() if f and max(abs(p[0] - t[0]), abs(p[1] - t[1])) == 1),
                       key=lambda p: routes[p][0])
            return best[1], (f"The crafting table is {self._where(t)}; I must stand next to it to craft. The open "
                             f"route goes {self.path_words(dest)}, so I move {DWORD[best[1]]}.")
        return None

    def place_table(self, routes, facing):
        def clear(p):
            c = self.visible.get(p)
            return c is not None and c["visible"] and c["block"] in {"GRASS", "SAND", "PATH"} and not c["item"] \
                and not has_mob(c)
        if facing in DIR and clear(add(self.pos, DIR[facing])):
            front = block_word(self.visible[add(self.pos, DIR[facing])]["block"])
            return "PLACE_TABLE", f"I have enough wood for a table and the {front} cell {DWORD[facing]} of me is free, so I place the table there."
        for a, off in DIR.items():
            if clear(add(self.pos, off)):
                n = add(self.pos, off)
                # Facing an open cell requires stepping; step toward it unless it is walkable (then I move instead).
                return a, (f"I have enough wood for a table but the cell in front is blocked; I turn {DWORD[a]} "
                           f"toward open ground to place it.")
        return None

    def explore(self, routes, want, facing, pickaxe):
        remembered = [p for p, b in self.known.items() if b in want and p not in self.visible]
        if remembered:
            target = min(remembered, key=lambda p: abs(p[0] - self.pos[0]) + abs(p[1] - self.pos[1]))
            seen, q = {self.pos}, deque([(self.pos, None)])
            while q:
                p, first = q.popleft()
                for a, off in DIR.items():
                    n = add(p, off)
                    if n == target and first:
                        return first, (f"No {block_word(self.known[target])} is visible right now, but I saw one "
                                       f"earlier to the {self._dir_word(target)}; I head {DWORD[first]} toward it.")
                    if n in seen or self.known.get(n) in (None, *BLOCKED):
                        continue
                    if n in self.visible and not passable(self.visible[n]):
                        continue
                    seen.add(n)
                    q.append((n, first or a))
        wanted = " or ".join(sorted({block_word(w) for w in want}))
        frontier = []
        for p, (d, first) in routes.items():
            if first:
                unknown = sum(add(p, o) not in self.known for o in [(dr, dc) for dr in range(-5, 6) for dc in range(-6, 7)])
                if unknown:
                    frontier.append((self.visits[p] * 3 + d * 0.5 - unknown * 0.05, first))
        if frontier:
            a = min(frontier)[1]
            return a, f"No {wanted} is visible on the map, so I explore {DWORD[a]} along open ground to find some."
        removable = WOOD | ({"STONE", "COAL"} if pickaxe >= 1 else set())
        h = self.harvest(routes, removable, facing, verb="clear a path")
        if h:
            return h[0], f"No {wanted} is visible and open ground is enclosed. " + h[1]
        opts = [(self.visits[p], -d, first) for p, (d, first) in routes.items() if first]
        if opts:
            a = min(opts)[2]
            return a, f"No {wanted} is visible, so I move {DWORD[a]} toward a less visited area."
        return "NOOP", "I am boxed in with no open path or useful block next to me, so I wait."

    def dig_route(self, want, facing):
        """Cheapest way to a wanted block when it is enclosed by rock: walk over open cells (cost 1) and mine through
        stone / coal with the pickaxe (cost 3: turn, DO, step). Uses remembered tiles, so the block need not be in view."""
        import heapq
        dig = {"STONE", "COAL"}
        dist, first, heap = {self.pos: 0}, {self.pos: None}, [(0, self.pos)]
        while heap:
            d, p = heapq.heappop(heap)
            if d > dist[p]:
                continue
            if p != self.pos and self.known.get(p) in want:
                a = first[p]
                n = add(self.pos, DIR[a])
                name = block_word(self.known[p])
                where = self._where(p) if p in self.visible else f"to the {self._dir_word(p)} (seen earlier)"
                nb = self.known.get(n)
                if nb in want:
                    if facing == a:
                        return "DO", f"I am facing the {name} directly {DWORD[a]} of me, so DO will mine it with my stone pickaxe."
                    return a, (f"The {name} is adjacent to the {DWORD[a]}; pressing {a} turns me to face it so I can "
                               f"then mine it with my stone pickaxe.")
                if nb in dig:
                    rock = block_word(nb)
                    if facing == a:
                        return "DO", (f"The {name} is {where}, enclosed by rock with no open route. I am facing the {rock} "
                                      f"{DWORD[a]} of me, so DO mines it with my pickaxe and opens a tunnel toward the {name}.")
                    return a, (f"The {name} is {where}, enclosed by rock with no open route. The {rock} directly {DWORD[a]} "
                               f"of me is in the way; pressing {a} turns me to face it so I can mine through it.")
                return a, (f"The {name} is {where}, enclosed by rock with no open route. I move {DWORD[a]} toward it and "
                           f"will mine through the rock in the way with my pickaxe.")
            for a, off in DIR.items():
                n = add(p, off)
                b = self.known.get(n)
                if b is None:
                    continue
                cell = self.visible.get(n)
                if cell is not None and has_mob(cell):
                    continue
                if b in want:
                    c = 2
                elif b in dig:
                    c = 3
                elif b not in BLOCKED:
                    c = 1
                else:
                    continue
                if d + c < dist.get(n, 1e9):
                    dist[n], first[n] = d + c, first[p] or a
                    heapq.heappush(heap, (d + c, n))
        return None

    def _dir_word(self, p):
        dr, dc = p[0] - self.pos[0], p[1] - self.pos[1]
        ns = "north" if dr < 0 else "south" if dr > 0 else ""
        ew = "west" if dc < 0 else "east" if dc > 0 else ""
        if ns and ew and min(abs(dr), abs(dc)) * 2 >= max(abs(dr), abs(dc)):
            return ns + ew
        return ns if abs(dr) >= abs(dc) else ew

    # ---------------------------------------------------------------- policy
    def advise(self, obs, last_action):
        self.update(obs, last_action)
        hud, inv, facing = obs["hud"], obs["inventory"], obs["facing"]
        if hud["is_sleeping"]:
            return "NOOP", "I am asleep, so I wait until I wake up."
        routes = self.routes()
        # Immediate threat in front: fight back.
        if facing in DIR:
            front = self.visible.get(add(self.pos, DIR[facing]))
            if front and any(m in HOSTILE for m in front["creatures"]):
                foe = next(m for m in front["creatures"] if m in HOSTILE).lower().replace("_", " ")
                return "DO", f"A {foe} is right in front of me to the {DWORD[facing]}; I attack it before it hurts me."
        for a, off in DIR.items():
            c = self.visible.get(add(self.pos, off))
            if c and any(m in HOSTILE for m in c["creatures"]):
                foe = next(m for m in c["creatures"] if m in HOSTILE).lower().replace("_", " ")
                return a, f"A {foe} is adjacent to the {DWORD[a]}; I turn to face it so I can fight it."
        # Survival needs.
        if hud["drink"] <= 3:
            h = self.harvest(routes, {"WATER"}, facing, verb="drink")
            if h:
                return h[0], f"My drink level is low ({hud['drink']}). " + h[1]
        if hud["food"] <= 3:
            best = None
            for p, (d, first) in routes.items():
                for a, off in DIR.items():
                    c = self.visible.get(add(p, off))
                    if c and "COW" in c["creatures"]:
                        act = "DO" if d == 0 and facing == a else (a if d == 0 else first)
                        if best is None or d < best[0]:
                            best = (d, act, self._where(add(p, off)))
            if best:
                return best[1], f"My food is low ({hud['food']}) and a cow is {best[2]}, so I go for it to eat."
        if hud["energy"] <= 1:
            return "SLEEP", f"My energy is very low ({hud['energy']}), so I sleep to recover it."

        wood, stone, pick = inv["wood"], inv["stone"], inv["pickaxe"]
        g = self.goal
        need_wood_pick = g != "place_table" and pick < 1
        need_stone_pick = g in ("make_stone_pickaxe", "collect_iron") and pick < 2
        need_table_craft = need_wood_pick or need_stone_pick
        table_seen = any(b == "CRAFTING_TABLE" for b in self.known.values())
        need_place = g == "place_table" or (need_table_craft and not table_seen)
        wood_needed = int(need_wood_pick) + int(need_stone_pick) + (2 if need_place else 0)
        goal_text = {"place_table": "place a crafting table", "make_wood_pickaxe": "make a wooden pickaxe",
                     "collect_stone": "collect stone", "make_stone_pickaxe": "make a stone pickaxe",
                     "collect_iron": "collect iron"}[g]

        def pref(msg):
            return msg

        if wood < wood_needed:
            want = WOOD
            h = self.harvest(routes, want, facing, verb="collect wood")
            note = f"To {goal_text} I need {wood_needed} wood in total and have {wood}. "
            if h:
                return h[0], note + h[1]
            a = self.explore(routes, want, facing, pick)
            return a[0], note + a[1]
        if need_place:
            h = self.place_table(routes, facing)
            if h:
                return h
            a = self.explore(routes, {"GRASS"}, facing, pick)
            return a[0], "I have wood for a table but no free cell next to me. " + a[1]
        if need_wood_pick:
            h = self.go_to_table(routes, "MAKE_WOOD_PICKAXE", f"{wood} wood")
            if h:
                return h
            a = self.explore(routes, {"CRAFTING_TABLE"}, facing, pick)
            return a[0], "I need my crafting table to make the pickaxe. " + a[1]
        if (need_stone_pick or g == "collect_stone") and stone < 1:
            h = self.harvest(routes, {"STONE"}, facing, verb="mine it with my pickaxe")
            note = "I have a wooden pickaxe and need stone. "
            if h:
                return h[0], note + h[1]
            a = self.explore(routes, {"STONE"}, facing, pick)
            return a[0], note + a[1]
        if need_stone_pick:
            h = self.go_to_table(routes, "MAKE_STONE_PICKAXE", f"{wood} wood and {stone} stone")
            if h:
                return h
            a = self.explore(routes, {"CRAFTING_TABLE"}, facing, pick)
            return a[0], "I have wood and stone but need to be next to a crafting table. " + a[1]
        if g == "collect_iron":
            h = self.harvest(routes, {"IRON"}, facing, verb="mine it with my stone pickaxe")
            note = "I have a stone pickaxe, so I can mine iron. "
            if h:
                return h[0], note + h[1]
            h = self.dig_route({"IRON"}, facing)  # iron normally sits inside rock: tunnel to it instead of walking away
            if h:
                return h[0], note + h[1]
            a = self.explore(routes, {"IRON"}, facing, pick)
            return a[0], note + a[1]
        return "NOOP", "The goal requirements already appear satisfied, so I wait."
