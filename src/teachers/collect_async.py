"""Trajectory collection with a GPT-OSS teacher, every episode advancing at its own pace.

Same prompt, parsing and episode records as teacher.py --mode zero_shot (no planner hint): at every step the teacher gets
the BALROG prompt for the current observation and returns one response; only the final channel is parsed, executed and stored
as the response, the analysis channel is stored separately. The difference is scheduling: teacher.py waits for all episodes
at every step, so one long response stalls the rest; here each episode sends its next request as soon as its own step is
done (vLLM async engine), which keeps the GPU full. Environment randomness is per slot (BatchEnv(independent=True)), so an
episode is reproducible from its seed and executed actions.

Invalid responses (no <action>, unknown action, or the token budget ran out inside the analysis) are resampled at
--retry-temperature up to --retries times; if still invalid, NOOP is executed and the step is flagged valid=false.

  python -m src.teachers.collect_async --seeds dataset --out reproduction/runs/dataset_gptoss --model-path <snapshot dir>

Recovery rollouts (--handover file.json): every item {seed, actions, tag, source} names a map and a prefix of actions that
someone else (a student model) executed there. The prefix is replayed in the environment without the teacher; from the
resulting state the teacher plays on alone, with the same prompt, until the goal, death or the 300-step limit of the
whole episode. Only the teacher's steps are stored (t continues after the prefix); the episode records mode="recovery",
handover_t, prefix_actions and prefix_source. Files are named seed_<seed>_h<handover_t>.json.gz.

Completed episodes are written atomically to <out>/episodes/seed_<seed>.json.gz; a restarted run resumes with the rest.
"""
import argparse
import asyncio
import gzip
import inspect
import json
import time
from pathlib import Path

from src.environment.game import BatchEnv
from src.environment.seeds import DATASET, ZERO_SHOT, goal_of, split_of
from src.teachers.teacher import compact_obs, split_harmony
from src.environment.prompts import BALROG_SYSTEM, BALROG_SYSTEM_V2, GOALS, balrog_view, parse_response, slm_input, teacher_messages


def parse_seeds(spec):
    out = []
    for part in spec.split(","):
        if part == "zero_shot":
            out += ZERO_SHOT
        elif part == "dataset":
            out += DATASET
        elif "-" in part:
            a, b = map(int, part.split("-"))
            out += list(range(a, b + 1))
        else:
            out.append(int(part))
    return out


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default=None, help="dataset | zero_shot | a-b | comma list (may be mixed)")
    ap.add_argument("--handover", default=None, help="JSON list of {seed, actions, tag, source}: recovery rollouts (see above)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--slots", type=int, default=72, help="episodes in flight = concurrent requests")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--retry-temperature", type=float, default=0.7)
    ap.add_argument("--reasoning-effort", default="low", choices=["low", "medium", "high"])
    ap.add_argument("--max-total-tokens", type=int, default=1024, help="budget for analysis + final channel together")
    ap.add_argument("--max-model-len", type=int, default=5120)
    ap.add_argument("--prompt", type=int, default=2, choices=[1, 2])
    ap.add_argument("--teacher-id", default="openai/gpt-oss-20b")
    ap.add_argument("--revision", default="6cee5e81ee83917806bbde320786a8fb61efebee")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--gpu-mem", type=float, default=0.93)
    args = ap.parse_args()
    system = BALROG_SYSTEM_V2 if args.prompt == 2 else BALROG_SYSTEM

    out = Path(args.out)
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    if args.handover:
        tasks = [dict(t, name=f"seed_{t['seed']}_h{len(t['actions'])}") for t in json.load(open(args.handover))]
    else:
        tasks = [{"seed": s, "actions": [], "name": f"seed_{s}"} for s in parse_seeds(args.seeds)]
    seeds = tasks
    todo = [t for t in tasks if not (out / "episodes" / f"{t['name']}.json.gz").exists()]
    config = dict(vars(args), mode="zero_shot prompt (no hint), asynchronous collection", environment="Craftax-Symbolic-v1",
                  system_prompt=system, n_seeds=len(seeds), enable_thinking="harmony analysis channel",
                  invalid_response=f"resample up to {args.retries} times at T={args.retry_temperature}, then execute NOOP",
                  termination="goal achieved, death, or max_steps", stop=["</action>"])
    (out / "config.json").write_text(json.dumps(config, indent=1))
    print(f"{len(todo)} of {len(seeds)} episodes to run", flush=True)
    if not todo:
        return

    from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
        model=args.model_path, dtype="bfloat16", max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem, enable_prefix_caching=True, seed=0))
    tok = engine.get_tokenizer()
    if inspect.isawaitable(tok):
        tok = await tok

    def sampling(temperature, seed):
        return SamplingParams(temperature=temperature, max_tokens=args.max_total_tokens, seed=seed, stop=["</action>"],
                              include_stop_str_in_output=True, skip_special_tokens=False,
                              spaces_between_special_tokens=False, output_kind=RequestOutputKind.FINAL_ONLY)

    async def ask(prompt, sp, rid):
        last = None
        async for o in engine.generate(prompt, sp, rid):
            last = o
        return last

    n = min(args.slots, len(todo))
    env = BatchEnv(n, max_steps=args.max_steps, independent=True)
    queue = list(todo)
    slot_ep = [None] * n
    cur = [None] * n          # per slot: the step being decided
    pending = {}              # asyncio task -> slot
    counters = dict(calls=0, tokens=0, done=0, steps=0, success=0)
    t_start = time.time()

    def start(slots):
        assign = {}
        for s in slots:
            if queue:
                task = queue.pop(0)
                seed, prefix = task["seed"], list(task["actions"])
                g = goal_of(seed)
                assign[s] = seed
                slot_ep[s] = {"seed": seed, "goal_id": g, "instruction": GOALS[g][0], "split": split_of(seed),
                              "teacher_id": args.teacher_id, "teacher_revision": args.revision,
                              "mode": "recovery" if prefix else "zero_shot", "name": task["name"],
                              "hist": list(prefix), "steps": [], "t0": time.time()}
                if prefix:
                    slot_ep[s].update(handover_t=len(prefix), prefix_actions=prefix, prefix_source=task.get("source"),
                                      handover_tag=task.get("tag"))
            else:
                slot_ep[s] = None
        if assign:
            env.reset(assign, {s: goal_of(seed) for s, seed in assign.items()})
            for i in range(max(len(slot_ep[s].get("prefix_actions", [])) for s in assign)):  # replay the prefixes (these slots only)
                acts = [None] * n
                for s in assign:
                    pa = slot_ep[s].get("prefix_actions", [])
                    if i < len(pa):
                        acts[s] = pa[i]
                for s, info in enumerate(env.step(acts)):
                    assert info is None or not info["done"], f"prefix of {slot_ep[s]['name']} ends the episode at step {i}"

    def launch(s, temperature, seed):
        c = cur[s]
        rid = f"{slot_ep[s]['name']}-{c['rec']['t']}-{len(c['attempts'])}"
        pending[asyncio.ensure_future(ask(c["prompt"], sampling(temperature, seed), rid))] = s
        counters["calls"] += 1

    def submit(s):
        ep = slot_ep[s]
        o = env.observation(s)
        text = slm_input(o, ep["goal_id"])
        msgs = teacher_messages(text, view=balrog_view(o, ep["hist"]), system=system)
        rec = {"t": ep.get("handover_t", 0) + len(ep["steps"]), "observation": compact_obs(o), "slm_input": text, "teacher_user_message": msgs[1]["content"]}
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort=args.reasoning_effort)
        cur[s] = {"rec": rec, "prompt": prompt, "attempts": [], "ctok": 0, "finishes": []}
        launch(s, args.temperature, 0)

    start(range(n))
    for s in range(n):
        if slot_ep[s] is not None:
            submit(s)

    while pending:
        done, _ = await asyncio.wait(list(pending), return_when=asyncio.FIRST_COMPLETED)
        actions = [None] * n
        for task in done:
            s = pending.pop(task)
            o = task.result()
            c = cur[s]
            raw, analysis = split_harmony(o.outputs[0].text)
            p = parse_response(raw)
            c["attempts"].append(raw)
            c["finishes"].append(o.outputs[0].finish_reason)
            c["ctok"] += len(o.outputs[0].token_ids)
            counters["tokens"] += len(o.outputs[0].token_ids)
            c.update(raw=raw, p=p, analysis=analysis, ptok=len(o.prompt_token_ids))
            if not p["valid"] and len(c["attempts"]) <= args.retries:
                ep = slot_ep[s]
                launch(s, args.retry_temperature, 1 + ep["seed"] * 100003 + c["rec"]["t"] * 101 + len(c["attempts"]))
                continue
            actions[s] = p["action"] if p["valid"] else "NOOP"
        if not any(actions):
            continue
        infos = env.step(actions)
        finished, again = [], []
        for s in range(n):
            if actions[s] is None:
                continue
            ep, c, info = slot_ep[s], cur[s], infos[s]
            rec, p = c["rec"], c["p"]
            rec.update(raw_response=c["raw"], reasoning=p["reasoning"], parsed_action=p["action"], has_both_tags=p["has_tags"],
                       valid=p["valid"], executed_action=actions[s], mentions_advice=False,
                       n_attempts=len(c["attempts"]), first_raw_response=c["attempts"][0], first_finish_reason=c["finishes"][0],
                       prompt_tokens=c["ptok"], completion_tokens=c["ctok"], teacher_analysis=c["analysis"],
                       finish_reason=c["finishes"][-1],
                       reward=1.0 if info["goal_success"] else 0.0, env_reward=info["env_reward"],
                       new_achievements=info["new_achievements"], done=info["done"], stop_reason=info["stop_reason"])
            ep["steps"].append(rec)
            ep["hist"].append(actions[s])
            counters["steps"] += 1
            if info["done"]:
                ep.pop("hist")
                ep.update(n_steps=len(ep["steps"]), stop_reason=info["stop_reason"], goal_success=info["goal_success"],
                          achievements=info["achievements"], wall_time=time.time() - ep.pop("t0"))
                path = out / "episodes" / f"{ep.pop('name')}.json.gz"
                tmp = path.with_suffix(".tmp")
                with gzip.open(tmp, "wt") as f:
                    json.dump(ep, f, default=lambda x: x.item() if hasattr(x, "item") else str(x))
                tmp.replace(path)
                counters["done"] += 1
                counters["success"] += bool(info["goal_success"])
                finished.append(s)
            else:
                again.append(s)
        if finished:
            start(finished)
            el = time.time() - t_start
            print(f"[{el / 60:.1f} min] episodes {counters['done']}/{len(todo)} (success {counters['success']})  "
                  f"steps {counters['steps']} ({counters['steps'] / el:.2f}/s)  calls {counters['calls']}  "
                  f"{counters['tokens'] / el:.0f} tok/s", flush=True)
        for s in again + [s for s in finished if slot_ep[s] is not None]:
            submit(s)
    engine.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
