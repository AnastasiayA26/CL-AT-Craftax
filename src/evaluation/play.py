"""Play Craftax with a pretrained / PPO SLM checkpoint (sampling by default) and save per-episode results.

  python -m src.evaluation.play --ckpt reproduction/ckpt/hybrid/best.pt --seeds zero_shot --out reproduction/runs/eval/hybrid_pre
Same input text, termination rule and invalid->NOOP rule as the teacher runs.
"""
import argparse
import gzip
import json
import time
from pathlib import Path

import torch

from src.environment.game import BatchEnv
from src.environment.seeds import TEST, ZERO_SHOT, goal_of, split_of
from src.models.policy import generate, load_policy, pad_batch
from src.environment.prompts import GOALS, parse_response, slm_input, with_history


def chunk_counts(pol, prompts, responses):
    """For H-Net models: number of main-network chunks covering the prompt and the response."""
    seqs = [p + r for p, r in zip(prompts, responses)]
    ids, mask = pad_batch(seqs)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = pol.lm(ids, mask)
    b = out.boundary_mask.cpu()
    res = []
    for i, (p, r) in enumerate(zip(prompts, responses)):
        res.append((int(b[i, : len(p)].sum()), int(b[i, len(p): len(p) + len(r)].sum())))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--seeds", default="zero_shot")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--slots", type=int, default=64)
    ap.add_argument("--max-new", type=int, default=320)
    ap.add_argument("--temperature", type=float, default=1.0,
                    help="sampling temperature (1.0 = the policy PPO optimises; 0 = greedy, which makes a "
                         "memoryless policy repeat a blocked move forever)")
    ap.add_argument("--history", type=int, default=0, help="last K executed actions in the input (must match the training data)")
    ap.add_argument("--gen-seed", type=int, default=0)
    args = ap.parse_args()
    named = {"zero_shot": ZERO_SHOT, "test": TEST, "both": ZERO_SHOT + TEST}
    if args.seeds in named:
        seeds = named[args.seeds]
    else:
        seeds = []  # "a-b" ranges and single seeds, comma separated
        for part in args.seeds.split(","):
            a, b = map(int, part.split("-")) if "-" in part else (int(part), int(part))
            seeds += list(range(a, b + 1))
    out = Path(args.out)
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    pol, ck = load_policy(args.ckpt)
    gen = torch.Generator(device="cuda").manual_seed(args.gen_seed)
    import json as _json
    _json.dump(vars(args), open(out / "config.json", "w"), indent=1)
    codec = pol.codec
    todo = [s for s in seeds if not (out / "episodes" / f"seed_{s}.json.gz").exists()]
    n = min(args.slots, len(todo))
    if not n:
        return
    env = BatchEnv(n, max_steps=args.max_steps)
    queue, slot = list(todo), [None] * n

    def start(slots):
        a = {}
        for s in slots:
            if queue:
                seed = queue.pop(0)
                a[s] = seed
                slot[s] = {"seed": seed, "goal_id": goal_of(seed), "instruction": GOALS[goal_of(seed)][0],
                           "split": split_of(seed), "ckpt": args.ckpt, "kind": ck["kind"], "steps": []}
            else:
                slot[s] = None
        if a:
            env.reset(a, {s: goal_of(seed) for s, seed in a.items()})

    start(range(n))
    t0, ndone = time.time(), 0
    while any(slot):
        live = [s for s in range(n) if slot[s]]
        texts = [slm_input(env.observation(s), slot[s]["goal_id"]) for s in live]
        if args.history:
            texts = [with_history(t, [x["executed_action"] for x in slot[s]["steps"][-args.history:]], args.history)
                     for t, s in zip(texts, live)]
        prompts = [codec.pair(t)[0] for t in texts]
        resp = generate(pol, prompts, max_new=args.max_new, temperature=args.temperature, generator=gen)
        chunks = chunk_counts(pol, prompts, resp) if ck["kind"] != "gpt2" else [(None, None)] * len(live)
        acts = [None] * n
        recs = {}
        for s, p, r, c in zip(live, prompts, resp, chunks):
            raw = codec.decode(r)
            pr = parse_response(raw)
            recs[s] = {"t": len(slot[s]["steps"]), "raw_response": raw, "valid": pr["valid"],
                       "has_both_tags": pr["has_tags"], "parsed_action": pr["action"],
                       "executed_action": pr["action"] if pr["valid"] else "NOOP",
                       "input_tokens": len(p), "output_tokens": len(r),
                       "input_chunks": c[0], "output_chunks": c[1]}
            acts[s] = recs[s]["executed_action"]
        infos = env.step(acts)
        fin = []
        for s in live:
            info, rec, ep = infos[s], recs[s], slot[s]
            rec.update(new_achievements=info["new_achievements"], done=info["done"])
            if rec["t"] == 0:
                rec["slm_input"] = texts[live.index(s)]
            ep["steps"].append(rec)
            if info["done"]:
                ep.update(n_steps=len(ep["steps"]), stop_reason=info["stop_reason"],
                          goal_success=info["goal_success"], achievements=info["achievements"])
                with gzip.open(out / "episodes" / f"seed_{ep['seed']}.json.gz", "wt") as f:
                    json.dump(ep, f, default=lambda o: o.item() if hasattr(o, "item") else str(o))
                fin.append(s)
                ndone += 1
        if fin:
            start(fin)
            print(f"[{(time.time() - t0) / 60:.1f} min] {ndone}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
