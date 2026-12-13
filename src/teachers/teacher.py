"""Teacher wrapper (zero-shot evaluation and trajectory collection) on a local vLLM engine.

At every step and for every live episode it builds the BALROG prompt for the current
observation, gets ONE response (reasoning + action), parses it, records it, then executes
the parsed action in Craftax (invalid response -> NOOP, flagged). Episodes run in parallel
(one env slot per episode) but steps within an episode are sequential.

  python -m src.teachers.teacher --mode zero_shot --seeds zero_shot --out reproduction/runs/zero_shot
  python -m src.teachers.teacher --mode navigator --seeds dataset   --out reproduction/runs/dataset

Completed episodes are written atomically to <out>/episodes/seed_<seed>.json.gz, so a
restarted run resumes from the remaining seeds.
"""
import argparse
import gzip
import json
import os
import time
from pathlib import Path

from src.environment.game import BatchEnv
from src.teachers.planner import Navigator
from src.environment.seeds import DATASET, ZERO_SHOT, goal_of, split_of
from src.environment.prompts import BALROG_SYSTEM, BALROG_SYSTEM_V2, balrog_view, GOALS, mentions_advice, parse_response, slm_input, teacher_messages

MODEL = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"

# GPT-OSS models answer in the harmony format: an "analysis" channel (the model's private thinking, which cannot be switched
# off, only set to low / medium / high effort) followed by the "final" channel. Only the final channel is the response:
# it is what gets parsed, executed and stored as raw_response. The analysis text is kept separately in every step record.
_FINAL = "<|channel|>final<|message|>"
_ANALYSIS = "<|channel|>analysis<|message|>"
_ENDS = ("<|return|>", "<|end|>", "<|call|>", "<|start|>")


def _cut(text):
    for e in _ENDS:
        i = text.find(e)
        if i >= 0:
            text = text[:i]
    return text


def split_harmony(raw):
    """(final-channel text, analysis text). Final is '' when the model never reached the final channel."""
    analysis = _cut(raw.split(_ANALYSIS, 1)[1]) if _ANALYSIS in raw else (_cut(raw) if _FINAL not in raw else "")
    final = _cut(raw.rsplit(_FINAL, 1)[1]) if _FINAL in raw else ""
    return final.strip(), analysis.strip()


def compact_obs(o):
    """Pre-action observation in a compact lossless JSON form."""
    from src.environment.observations import BLOCK_NAMES
    return {
        "blocks": [[BLOCK_NAMES.index(c["block"]) if c["visible"] else -1 for c in row] for row in o["map"]],
        "items": [[r, c, cell["item"]] for r, row in enumerate(o["map"]) for c, cell in enumerate(row) if cell["item"]],
        "creatures": [[r, c, m] for r, row in enumerate(o["map"]) for c, cell in enumerate(row) for m in cell["creatures"]],
        "facing": o["facing"], "inventory": o["inventory"], "hud": o["hud"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["zero_shot", "navigator"], required=True)
    ap.add_argument("--seeds", required=True, help="zero_shot | dataset | comma list | a-b")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--slots", type=int, default=96)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--model-path", default=os.environ.get("TEACHER_PATH", MODEL))
    ap.add_argument("--gpu-mem", type=float, default=0.92)
    ap.add_argument("--teacher-id", default=MODEL, help="Hugging Face model ID recorded in every episode")
    ap.add_argument("--revision", default=None, help="model revision recorded in every episode (default: the Qwen3-8B pin)")
    ap.add_argument("--harmony", action="store_true",
                    help="GPT-OSS models: render the prompt with reasoning_effort and read the response from the final channel")
    ap.add_argument("--reasoning-effort", default="low", choices=["low", "medium", "high"])
    ap.add_argument("--max-total-tokens", type=int, default=768,
                    help="--harmony: budget for analysis + final channel together (--max-new-tokens is then not used)")
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--prompt", type=int, default=1, choices=[1, 2],
                    help="system prompt version (text._balrog_system): 2 states that a crafting table costs 2 wood")
    ap.add_argument("--retries", type=int, default=4,
                    help="resample (T=0.7) invalid / advice-mentioning responses up to this many times")
    args = ap.parse_args()
    system = BALROG_SYSTEM_V2 if args.prompt == 2 else BALROG_SYSTEM
    model_id = args.teacher_id
    revision = args.revision or (REVISION if model_id == MODEL else None)

    if args.seeds == "zero_shot":
        seeds = ZERO_SHOT
    elif args.seeds == "dataset":
        seeds = DATASET
    elif "-" in args.seeds:
        a, b = map(int, args.seeds.split("-"))
        seeds = list(range(a, b + 1))
    else:
        seeds = [int(s) for s in args.seeds.split(",")]
    out = Path(args.out)
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    todo = [s for s in seeds if not (out / "episodes" / f"seed_{s}.json.gz").exists()]
    config = dict(vars(args), teacher_id=model_id, revision=revision, environment="Craftax-Symbolic-v1",
                  system_prompt=system, n_seeds=len(seeds), enable_thinking=False if not args.harmony else "harmony analysis channel",
                  invalid_response="resample up to --retries times at T=0.7, then execute NOOP", termination="goal achieved, death, or max_steps")
    (out / "config.json").write_text(json.dumps(config, indent=1))
    print(f"{len(todo)} of {len(seeds)} episodes to run", flush=True)
    if not todo:
        return

    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model_path, revision=None, dtype="bfloat16", max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_mem, enable_prefix_caching=True, seed=0)
    tok = llm.get_tokenizer()
    budget = args.max_total_tokens if args.harmony else args.max_new_tokens
    extra = dict(skip_special_tokens=False, spaces_between_special_tokens=False) if args.harmony else {}

    def sampling(temperature, seed):
        return SamplingParams(temperature=temperature, max_tokens=budget, seed=seed,
                              stop=["</action>"], include_stop_str_in_output=True, **extra)

    def render(msgs):
        if args.harmony:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort=args.reasoning_effort)
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def read(o):
        """model output -> (response text that is parsed / stored, analysis text or None, full raw output)"""
        raw = o.outputs[0].text
        if not args.harmony:
            return raw, None, raw
        final, analysis = split_harmony(raw)
        return final, analysis, raw

    sp = sampling(args.temperature, 0)

    n = min(args.slots, len(todo))
    env = BatchEnv(n, max_steps=args.max_steps)
    queue = list(todo)
    slot_ep = [None] * n

    def start(slots):
        assign = {}
        for s in slots:
            if queue:
                seed = queue.pop(0)
                g = goal_of(seed)
                assign[s] = seed
                slot_ep[s] = {"seed": seed, "goal_id": g, "instruction": GOALS[g][0], "split": split_of(seed),
                              "teacher_id": model_id, "teacher_revision": revision, "mode": args.mode,
                              "nav": Navigator(g), "last": None, "hist": [], "steps": [], "t0": time.time()}
            else:
                slot_ep[s] = None
        if assign:
            env.reset(assign, {s: goal_of(seed) for s, seed in assign.items()})

    start(range(n))
    done_count, t_start, n_calls = 0, time.time(), 0
    while any(e is not None for e in slot_ep):
        live = [s for s in range(n) if slot_ep[s] is not None]
        prompts, recs = [], {}
        for s in live:
            ep = slot_ep[s]
            o = env.observation(s)
            text = slm_input(o, ep["goal_id"])
            rec = {"t": len(ep["steps"]), "observation": compact_obs(o), "slm_input": text}
            if args.mode == "navigator":
                nav_a, nav_why = ep["nav"].advise(o, ep["last"])
                rec["navigator_action"], rec["navigator_note"] = nav_a, nav_why
                msgs = teacher_messages(text, (nav_a, nav_why), view=balrog_view(o, ep["hist"]), system=system)
            else:
                msgs = teacher_messages(text, view=balrog_view(o, ep["hist"]), system=system)
            rec["teacher_user_message"] = msgs[1]["content"]
            prompts.append(render(msgs))
            recs[s] = rec
        outs = llm.generate(prompts, sp, use_tqdm=False)
        n_calls += len(outs)
        results = {}
        for s, o in zip(live, outs):
            raw, analysis, full = read(o)
            results[s] = {"raw": raw, "p": parse_response(raw), "attempts": [raw], "analysis": analysis,
                          "finish": o.outputs[0].finish_reason,
                          "ptok": len(o.prompt_token_ids), "ctok": len(o.outputs[0].token_ids)}

        def bad(r):
            return (not r["p"]["valid"]) or (args.mode == "navigator" and mentions_advice(r["p"]["reasoning"]))
        for attempt in range(args.retries):
            redo = [s for s in live if bad(results[s])]
            if not redo:
                break
            rsp = sampling(0.7, 1000 * attempt + n_calls)
            routs = llm.generate([prompts[live.index(s)] for s in redo], rsp, use_tqdm=False)
            n_calls += len(routs)
            for s, o in zip(redo, routs):
                raw, analysis, full = read(o)
                r = results[s]
                r["attempts"].append(raw)
                r["ctok"] += len(o.outputs[0].token_ids)
                r["raw"], r["p"], r["analysis"], r["finish"] = raw, parse_response(raw), analysis, o.outputs[0].finish_reason
        actions = [None] * n
        for s in live:
            rec, r = recs[s], results[s]
            p = r["p"]
            rec.update(raw_response=r["raw"], reasoning=p["reasoning"], parsed_action=p["action"],
                       has_both_tags=p["has_tags"], valid=p["valid"],
                       executed_action=p["action"] if p["valid"] else "NOOP",
                       mentions_advice=mentions_advice(p["reasoning"]) if args.mode == "navigator" else False,
                       n_attempts=len(r["attempts"]), first_raw_response=r["attempts"][0],
                       prompt_tokens=r["ptok"], completion_tokens=r["ctok"])
            if args.harmony:
                rec.update(teacher_analysis=r["analysis"], finish_reason=r["finish"])
            actions[s] = rec["executed_action"]
        infos = env.step(actions)
        finished = []
        for s in live:
            ep, rec, info = slot_ep[s], recs[s], infos[s]
            goal_reward = 1.0 if info["goal_success"] else 0.0
            rec.update(reward=goal_reward, env_reward=info["env_reward"], new_achievements=info["new_achievements"],
                       done=info["done"], stop_reason=info["stop_reason"])
            ep["steps"].append(rec)
            ep["last"] = rec["executed_action"]
            ep["hist"].append(rec["executed_action"])
            if info["done"]:
                ep.pop("nav"), ep.pop("last"), ep.pop("hist")
                ep.update(n_steps=len(ep["steps"]), stop_reason=info["stop_reason"], goal_success=info["goal_success"],
                          achievements=info["achievements"], wall_time=time.time() - ep.pop("t0"))
                path = out / "episodes" / f"seed_{ep['seed']}.json.gz"
                tmp = path.with_suffix(".tmp")
                with gzip.open(tmp, "wt") as f:
                    json.dump(ep, f, default=lambda o: o.item() if hasattr(o, "item") else str(o))
                tmp.replace(path)
                done_count += 1
                finished.append(s)
        if finished:
            start(finished)
            el = time.time() - t_start
            print(f"[{el / 60:.1f} min] episodes {done_count}/{len(todo)}  calls {n_calls}  "
                  f"{n_calls / el:.1f} calls/s", flush=True)


if __name__ == "__main__":
    main()
