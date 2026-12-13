"""Convert collected teacher trajectories into SLM (input, target) pairs and train the fixed BPE tokenizer.

  python -m src.training.prepare --episodes artifacts/runs/dataset/episodes --out reproduction/data_v2

Input  = the compact SLM text saved at collection time (instruction, 9x11 map, legend, inventory, HUD,
         format request). It is rebuilt from the saved pre-action observation and checked for equality.
Target = the teacher's original <reasoning>...</reasoning> + <action>...</action> pair (raw response, stripped).
Filtering (documented in the report): drop steps whose response lacks both tags or a valid action,
whose reasoning mentions the hint, or whose checkable claims contradict the pre-action observation
(quality.check_step: inventory counts, object positions, facing) or copy the prompt's few-shot example,
and awake steps where the teacher's action contradicts the visible-map planner (mostly aimless exploration).
"""
import argparse
import glob
import gzip
import json
import os
import re
from collections import Counter

from src.teachers.quality import check_step, useless_step
from src.environment.seeds import split_of
from src.environment.prompts import slm_input, with_history

EOS = "<|eos|>"

# ----------------------------------------------------------------------------- mirror augmentation (--augment)
# Craftax is symmetric under mirroring the map. For every kept training step we also write the east-west mirror, the
# north-south mirror and both: the saved pre-action observation is mirrored and the SLM input is re-rendered from it with the
# same slm_input(); in the teacher's response only the compass words and the action name are swapped. A mirrored copy is
# skipped if the reasoning uses an ambiguous word (left/right, up/down, ...) or if the mirrored response fails the same
# grounding check against the mirrored observation. No new teacher calls; validation and test files are not augmented.
_SWAP_H = {"east": "west", "west": "east", "LEFT": "RIGHT", "RIGHT": "LEFT"}
_SWAP_V = {"north": "south", "south": "north", "UP": "DOWN", "DOWN": "UP"}
_AMBIG = {"h": re.compile(r"\b(left|right|leftmost|rightmost)\b", re.I),
          "v": re.compile(r"\b(up|down|above|below|top|bottom|upper|lower|upward|downward)\b", re.I)}
_COMPASS = re.compile(r"\b(north|south)?(east|west)?(ern|ward|wards|most)?\b", re.I)


_NOT_DIR = re.compile(r"\bright (?=in front|next|now|here|beside|behind|at|away|before|after)", re.I)  # "right in front of me"


def survival_step(st):
    """Steps where staying alive is the issue: the planner fights / eats / drinks / sleeps, or a hostile mob is within 3 cells.
    They are ~4% of the teacher data but most student deaths happen in exactly these situations (see report)."""
    n = st.get("navigator_note") or ""
    if re.search(r"attack it|so I can fight it|food is low|drink level is low|sleep to recover", n):
        return True
    from src.teachers.planner import HOSTILE
    return any(m in HOSTILE and abs(r - 4) + abs(c - 5) <= 3 for r, c, m in st["observation"]["creatures"])


def _case(src, dst):
    return dst.upper() if src.isupper() else dst.capitalize() if src[0].isupper() else dst


def mirror_text(text, h, v):
    def sub(m):
        if not (m.group(1) or m.group(2)):
            return m.group(0)
        a, b = m.group(1) or "", m.group(2) or ""
        if v and a:
            a = _case(a, _SWAP_V[a.lower()])
        if h and b:
            b = _case(b, _SWAP_H[b.lower()])
        return a + b + (m.group(3) or "")
    return _COMPASS.sub(sub, text)


def mirror_action(a, h, v):
    if h:
        a = _SWAP_H.get(a, a)
    if v:
        a = _SWAP_V.get(a, a)
    return a


def mirror_obs(o, h, v):
    """Mirror a compact observation (teacher.compact_obs format)."""
    fr = (lambda r: 8 - r) if v else (lambda r: r)
    fc = (lambda c: 10 - c) if h else (lambda c: c)
    blocks = [[o["blocks"][fr(r)][fc(c)] for c in range(11)] for r in range(9)]
    return dict(o, blocks=blocks, items=sorted([fr(r), fc(c), x] for r, c, x in o["items"]),
                creatures=sorted([fr(r), fc(c), x] for r, c, x in o["creatures"]), facing=mirror_action(o["facing"], h, v))


def expand_obs(o):
    """compact observation -> the dict that text.slm_input() renders."""
    from src.environment.observations import BLOCK_NAMES
    m = [[{"block": BLOCK_NAMES[b] if b >= 0 else "DARKNESS", "visible": b >= 0, "item": None, "creatures": []} for b in row]
         for row in o["blocks"]]
    for r, c, x in o["items"]:
        m[r][c]["item"] = x
    for r, c, x in o["creatures"]:
        m[r][c]["creatures"].append(x)
    return {"map": m, "facing": o["facing"], "inventory": o["inventory"], "hud": o["hud"]}


def mirrored(st, goal, h, v):
    """Mirrored (input, target) for a kept step, or None if it cannot be mirrored safely."""
    from src.environment.prompts import parse_response, slm_input
    p = parse_response(st["raw_response"])
    plain = _NOT_DIR.sub("", p["reasoning"])
    if (h and _AMBIG["h"].search(plain)) or (v and _AMBIG["v"].search(plain)):
        return None
    o = mirror_obs(st["observation"], h, v)
    reasoning, action = mirror_text(p["reasoning"], h, v), mirror_action(p["action"], h, v)
    chk = check_step({"observation": o, "reasoning": reasoning, "parsed_action": action})
    if not chk["grounded"]:
        return None
    return slm_input(expand_obs(o), goal), f"<reasoning>{reasoning}</reasoning>\n<action>{action}</action>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default="artifacts/runs/dataset/episodes")
    ap.add_argument("--out", default="reproduction/data_v2")
    ap.add_argument("--vocab", type=int, default=2048)
    ap.add_argument("--smoke", action="store_true", help="pipeline test: put every episode in train+validation")
    ap.add_argument("--history", type=int, default=0, help="add the last K executed actions to every SLM input (text.with_history)")
    ap.add_argument("--boost-survival", type=int, default=0,
                    help="R > 0: for training steps where survival is the issue (survival_step) also write the three mirrored "
                         "copies, and write the step and its mirrors R times in total (oversampling)")
    ap.add_argument("--augment", action="store_true", help="add mirrored copies of every kept training step (see above)")
    ap.add_argument("--extra-train", default=None, help="directory of extra teacher episodes (seeds outside 20000-20999) that go to the train split")
    ap.add_argument("--keep-easy", type=int, default=0,
                    help="re-balanced corpus: keep only the first N train episodes of each of the three short goals (place table, wooden pickaxe, "
                         "collect stone); with --extra-train the train split stays at 800 episodes")
    ap.add_argument("--cap", default=None, help='per-goal cap on train episodes, e.g. "make_stone_pickaxe:240"')
    ap.add_argument("--success-only", action="store_true", help="use only episodes that reached their goal (all splits)")
    ap.add_argument("--keep-progress", action="store_true",
                    help="with --success-only: from a failed TRAIN episode keep the steps up to and including the last one that unlocked "
                         "an achievement on the way to a goal (wood, table, wood pickaxe, stone, stone pickaxe, iron); the rest is dropped")
    ap.add_argument("--max-target-bytes", type=int, default=0, help="drop steps whose response is longer than this many bytes")
    ap.add_argument("--drop-useless", action="store_true",
                    help="drop steps whose action visibly did nothing (quality.useless_step: failed PLACE_* / MAKE_*, DO at nothing)")
    ap.add_argument("--planning-words", action="store_true", help="grounding check: GPT-OSS wording (quality.check_step)")
    ap.add_argument("--allocation", default=None,
                    help="allocation.json from allocate.py: use only the episodes listed there, with the split given there "
                         "(re-allocated 1,000-trajectory dataset; new seeds have no split of their own)")
    ap.add_argument("--weight-progress", type=int, default=1,
                    help="re-balancing without new data: write every TRAIN step of the productive part of an episode this many times "
                         "(productive part = a whole successful episode, or a failed one up to its last achievement on the way to a goal)")
    ap.add_argument("--boost-goals", default=None,
                    help='re-balancing: extra factor for the productive part of SUCCESSFUL train episodes of these goals, e.g. "collect_stone:2,collect_iron:2"')
    ap.add_argument("--train-fraction", type=float, default=1.0, help="use only the first share of the train episodes (learning curve)")
    ap.add_argument("--bpe-from", default=None, help="copy this tokenizer instead of training a new one (keeps GPT-2's fixed vocabulary)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    stats = Counter()
    files = {s: open(f"{args.out}/{s}.jsonl", "w") for s in ("train", "validation", "test")}
    paths = sorted(p for d in args.episodes.split(",") for p in glob.glob(f"{d}/seed_*.json.gz"))
    extra = {p for d in args.extra_train.split(",") for p in glob.glob(f"{d}/seed_*.json.gz")} if args.extra_train else set()
    cap = {k: int(v) for k, v in (x.split(":") for x in args.cap.split(","))} if args.cap else {}
    cap_seen = Counter()
    paths += sorted(extra)
    easy_seen = Counter()
    alloc = json.load(open(args.allocation))["seeds"] if args.allocation else None
    for path in paths:
        ep = json.load(gzip.open(path, "rt"))
        split = split_of(ep["seed"]) if not args.smoke else ("train" if ep["seed"] % 4 else "validation")
        last_ok = None
        if alloc is not None:
            if str(ep["seed"]) not in alloc:
                stats["episodes_not_in_allocation"] += 1
                continue
            split = alloc[str(ep["seed"])]
        if args.success_only and not ep["goal_success"]:
            chain = {"COLLECT_WOOD", "PLACE_TABLE", "MAKE_WOOD_PICKAXE", "COLLECT_STONE", "MAKE_STONE_PICKAXE", "COLLECT_IRON"}
            prog = [i for i, st in enumerate(ep["steps"]) if chain & set(st["new_achievements"])]
            if not (args.keep_progress and split == "train" and prog):
                stats[f"episodes_dropped_failed_{split}"] += 1
                continue
            last_ok = prog[-1]
            stats["episodes_failed_prefix_kept"] += 1
        if args.train_fraction < 1.0 and split == "train" and path not in extra and (ep["seed"] - 20000) >= 800 * args.train_fraction:
            stats["episodes_dropped_fraction"] += 1
            continue
        if path in extra:
            assert split == "other", path
            split = "train"
        elif args.keep_easy and split == "train" and ep["goal_id"] in ("place_table", "make_wood_pickaxe", "collect_stone"):
            easy_seen[ep["goal_id"]] += 1
            if easy_seen[ep["goal_id"]] > args.keep_easy:
                stats["episodes_dropped_rebalance"] += 1
                continue
        if split == "train" and ep["goal_id"] in cap:  # per-goal cap on train episodes (old seeds first, then the extra ones)
            cap_seen[ep["goal_id"]] += 1
            if cap_seen[ep["goal_id"]] > cap[ep["goal_id"]]:
                stats["episodes_dropped_rebalance"] += 1
                continue
        stats[f"episodes_train_{ep['goal_id']}"] += split == "train"
        copies_until, copies = -1, 1
        if split == "train" and (args.weight_progress > 1 or args.boost_goals):
            chain = {"COLLECT_WOOD", "PLACE_TABLE", "MAKE_WOOD_PICKAXE", "COLLECT_STONE", "MAKE_STONE_PICKAXE", "COLLECT_IRON"}
            prog_i = [i for i, st in enumerate(ep["steps"]) if chain & set(st["new_achievements"])]
            copies_until = len(ep["steps"]) - 1 if ep["goal_success"] else (prog_i[-1] if prog_i else -1)
            boost = dict((k, int(v)) for k, v in (x.split(":") for x in args.boost_goals.split(","))) if args.boost_goals else {}
            copies = args.weight_progress * (boost.get(ep["goal_id"], 1) if ep["goal_success"] else 1)
        if split not in files:
            continue
        stats[f"episodes_{split}"] += 1
        src = "_dagger" if ep.get("mode") == "dagger" else ""
        hist = []
        for i_st, st in enumerate(ep["steps"]):
            inp = with_history(st["slm_input"], hist, args.history) if args.history else st["slm_input"]
            hist.append(st["executed_action"])
            if last_ok is not None and i_st > last_ok:
                stats["dropped_after_last_progress"] += 1
                continue
            stats["steps"] += 1
            if src:
                stats["steps_dagger"] += 1
            if not st["valid"]:
                stats["dropped_invalid"] += 1
                stats["dropped_invalid" + src] += 1 if src else 0
                continue
            if st.get("mentions_advice"):
                stats["dropped_hint_mention"] += 1
                stats["dropped_hint_mention" + src] += 1 if src else 0
                continue
            if not st["observation"]["hud"]["is_sleeping"] and st.get("navigator_action") not in (None, st["parsed_action"]):
                stats["dropped_overrides_planner"] += 1
                stats["dropped_overrides_planner" + src] += 1 if src else 0
                continue
            chk = check_step(st, planning_words=args.planning_words)
            if not chk["grounded"] or chk["copies_example"]:
                stats["dropped_contradicts_observation"] += 1
                stats["dropped_contradicts_observation" + src] += 1 if src else 0
                continue
            target = st["raw_response"].strip()
            if args.max_target_bytes and len(target.encode()) > args.max_target_bytes:
                stats["dropped_too_long"] += 1
                continue
            if args.drop_useless and useless_step(st, ep["steps"][i_st + 1] if i_st + 1 < len(ep["steps"]) else None):
                stats["dropped_useless_action"] += 1
                continue
            files[split].write(json.dumps({"seed": ep["seed"], "t": st["t"], "goal": ep["goal_id"],
                                           "input": inp, "target": target}) + "\n")
            stats[f"kept_{split}"] += 1
            if i_st <= copies_until and copies > 1:
                for _ in range(copies - 1):
                    files[split].write(json.dumps({"seed": ep["seed"], "t": st["t"], "goal": ep["goal_id"],
                                                   "input": inp, "target": target, "copy": True}) + "\n")
                stats["rebalance_copies_added"] += copies - 1
            if args.boost_survival and split == "train" and survival_step(st):
                stats["survival_steps"] += 1
                rows = [json.dumps({"seed": ep["seed"], "t": st["t"], "goal": ep["goal_id"], "input": inp, "target": target})]
                if slm_input(expand_obs(st["observation"]), ep["goal_id"]) == st["slm_input"] and not args.history:
                    for h, v in ((1, 0), (0, 1), (1, 1)):
                        mv = mirrored(st, ep["goal_id"], h, v)
                        if mv is not None:
                            rows.append(json.dumps({"seed": ep["seed"], "t": st["t"], "goal": ep["goal_id"], "input": mv[0],
                                                    "target": mv[1], "mirror": "h" * h + "v" * v}))
                # the original was already written once above
                extra = rows[1:] + rows * (args.boost_survival - 1)
                for r_ in extra:
                    files[split].write(r_ + "\n")
                stats["survival_rows_added"] += len(extra)
            if args.augment and split == "train":
                if slm_input(expand_obs(st["observation"]), ep["goal_id"]) != st["slm_input"]:
                    stats["aug_render_mismatch"] += 1
                    continue
                for h, v in ((1, 0), (0, 1), (1, 1)):
                    mv = mirrored(st, ep["goal_id"], h, v)
                    if mv is None:
                        stats["aug_skipped"] += 1
                        continue
                    files[split].write(json.dumps({"seed": ep["seed"], "t": st["t"], "goal": ep["goal_id"], "input": mv[0],
                                                   "target": mv[1], "mirror": "h" * h + "v" * v}) + "\n")
                    stats["kept_train_mirrored"] += 1
            if src:
                stats[f"kept_{split}{src}"] += 1
    for f in files.values():
        f.close()

    if args.bpe_from:
        import shutil
        shutil.copy(args.bpe_from, f"{args.out}/bpe{args.vocab}.json")
        json.dump(dict(stats), open(f"{args.out}/stats.json", "w"), indent=1)
        print(dict(stats))
        return
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=args.vocab, special_tokens=[EOS],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), min_frequency=2)

    def it():
        for line in open(f"{args.out}/train.jsonl"):
            d = json.loads(line)
            yield d["input"] + "\n" + d["target"]
    tok.train_from_iterator(it(), trainer)
    tok.save(f"{args.out}/bpe{args.vocab}.json")
    json.dump(dict(stats), open(f"{args.out}/stats.json", "w"), indent=1)
    print(dict(stats))


if __name__ == "__main__":
    main()
