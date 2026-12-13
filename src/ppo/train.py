"""PPO fine-tuning of a pretrained SLM policy in Craftax.

  python -m src.ppo.train --ckpt reproduction/ckpt/hybrid/best.pt --out reproduction/ckpt/ppo_hybrid                  # run 1
  python -m src.ppo.train --ckpt reproduction/ckpt/gpt2/best.pt   --out reproduction/ckpt/ppo_gpt2                    # run 2
  python -m src.ppo.train --ckpt reproduction/ckpt/hybrid/best.pt --out reproduction/ckpt/ppo_hybrid_ratio --lam 0.03 # run 3

Action  : the whole sampled response (reasoning + action tags) is ONE composite action. Its
          log-prob is the sum over all sampled output tokens (reasoning and action), sampled at
          temperature 1 with the same input text as pretraining; the PPO update recomputes the
          log-prob of the same response from the same input with the same rule (plain softmax).
Value   : the main runs use an independent MLP critic on the pre-action observation.
          Earlier trials used the scalar head on the final prompt position.
Reward  : +1 when the assigned goal achievement unlocks (episode then terminates)
          +0.2 for each newly unlocked achievement on the goal's prerequisite chain
          -0.1 when the response has no valid tags/action (NOOP is executed)
Episodes: training maps are fresh seeds 40000+ (never the dataset or test maps); goal = GOAL_IDS[seed % 5];
          termination = goal achieved, death, or 300 steps (same rule as all evaluations).
PG loss : clipped surrogate (eps = --clip) with dual clip (--dual-clip, bound c*A for A < 0); sequences whose
          log-ratio moves by > 5 nats are logged to ratio_outliers.jsonl.
Run 3   : loss += lam * H-Net ratio loss (paper Sec. 2.3.2) on the current minibatch sequences
          (prompt + response), with gradients, padding excluded; target ratio N = --ratio-N.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from src.environment.game import BatchEnv
from src.models.architectures import ratio_loss
from src.environment.seeds import goal_of
from src.models.policy import generate, load_policy, seq_logprobs
from src.environment.prompts import GOALS, parse_response, slm_input

CHAIN = ["COLLECT_WOOD", "PLACE_TABLE", "MAKE_WOOD_PICKAXE", "COLLECT_STONE", "MAKE_STONE_PICKAXE", "COLLECT_IRON"]


def shaping(goal_id, new_ach):
    goal = GOALS[goal_id][1]
    pre = CHAIN[: CHAIN.index(goal)]
    return 0.2 * sum(a in pre for a in new_ach)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--rollout", type=int, default=16, help="env steps per env per update")
    ap.add_argument("--budget", type=int, default=24576, help="total env interaction steps")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--mb", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--dual-clip", type=float, default=3.0,
                    help="dual-clip PPO (Ye et al. 2020): for negative advantages the surrogate is bounded below by "
                         "dual_clip * A, so one sequence whose composite-action ratio explodes cannot dominate an update")
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--ent-coef", type=float, default=0.0)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--gae", type=float, default=0.95)
    ap.add_argument("--lam", type=float, default=0.0, help="H-Net ratio loss weight (run 3)")
    ap.add_argument("--ratio-N", type=float, default=4.0)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--max-new", type=int, default=320)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--target-kl", type=float, default=0.5,
                    help="stop this update's epochs once the sequence-level approx-KL (--kl-stat over the last 4 "
                         "minibatches) exceeds this")
    ap.add_argument("--kl-stat", choices=["mean", "median"], default="median",
                    help="median is robust to the few byte-level sequences whose summed log-ratio jumps (they carry no "
                         "gradient under dual clip but dominate the mean)")
    ap.add_argument("--kl-coef", type=float, default=0.0,
                    help="beta for an anchor KL(pi || pi_ref) to the frozen pretrained policy: per-token k3 estimator on the sampled "
                         "response, summed over its tokens (same scale as the composite-action log-prob), averaged over the batch")
    ap.add_argument("--vf-warmup", type=int, default=0,
                    help="first N updates train only the value head (policy frozen), so the first policy updates see advantages "
                         "from a fitted value function instead of an untrained one")
    ap.add_argument("--death-penalty", type=float, default=0.0,
                    help="reward -= this when the episode ends in death (most failures are deaths from thirst/hunger/zombies)")
    ap.add_argument("--step-cost", type=float, default=0.0,
                    help="reward -= this every env step (favours finishing before night; 0 = off)")
    ap.add_argument("--goal-weights", default=None,
                    help="e.g. 'collect_iron:3,make_stone_pickaxe:2': sample training maps so these goals appear this many "
                         "times more often than the others (the failures are concentrated there)")
    ap.add_argument("--ppo-on", choices=["response", "action"], default="response",
                    help="response = the whole response (reasoning + action) is one composite action: its summed token log-prob "
                         "enters the PPO ratio (rounds 1-9). action = only the tokens from '<action>' on enter the ratio; the "
                         "sampled reasoning is treated as context. The ratio then moves with the action choice instead of the "
                         "wording of ~80 reasoning tokens. Responses without an action tag keep the whole-response ratio.")
    ap.add_argument("--actor-ramp", type=int, default=0,
                    help="after the critic warm-up, raise the actor's learning rate linearly from 0 to --lr over this many updates")
    ap.add_argument("--vf-detach", action="store_true",
                    help="value head reads detached LM features: the value loss cannot change the policy")
    ap.add_argument("--train-only", default=None,
                    help="regex on parameter names: only matching actor parameters are trained, the rest are frozen "
                         "(e.g. 'lm\\.main\\.' = the main network of an H-Net model). The value head is always trained.")
    ap.add_argument("--save-at", default="", help="comma-separated update numbers at which upd<N>.pt is also saved")
    ap.add_argument("--micro", type=int, default=0,
                    help="split each minibatch into micro-batches of this size with gradient accumulation (same update, less memory)")
    ap.add_argument("--critic", choices=["lm", "hand"], default="lm",
                    help="lm = value head on the LM's hidden state at the last prompt position (rounds 1-7). hand = a separate small "
                         "MLP on compact state features + the step counter (critic_features.py), also evaluated before the response is "
                         "generated.")
    ap.add_argument("--critic-lr", type=float, default=1e-3)
    ap.add_argument("--critic-hidden", type=int, default=64)
    ap.add_argument("--critic-wd", type=float, default=1e-3)
    ap.add_argument("--critic-epochs", type=int, default=4)
    ap.add_argument("--vf-lambda", type=float, default=-1.0,
                    help="lambda of the value targets (default: same as --gae). 1.0 = Monte-Carlo return inside the rollout, "
                         "bootstrapped only at the rollout end")
    ap.add_argument("--no-adv-norm", action="store_true")
    ap.add_argument("--mem-frac", type=float, default=0.0,
                    help="cap this process's share of GPU memory (lets the caching allocator release blocks so two runs fit)")
    args = ap.parse_args()
    if args.mem_frac > 0:
        torch.cuda.set_per_process_memory_fraction(args.mem_frac)
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    pol, ck = load_policy(args.ckpt)
    codec = pol.codec
    ref = None
    if args.kl_coef > 0:  # frozen copy of the pretrained policy (the anchor)
        ref, _ = load_policy(args.ckpt)
        ref.eval()
        for p_ in ref.parameters():
            p_.requires_grad_(False)
    if args.lam > 0:
        assert pol.kind != "gpt2", "ratio loss needs an H-Net model"
    vh = set(id(p_) for p_ in pol.value_head.parameters())
    if args.train_only:
        import re as _re
        n_tr = n_fr = 0
        for name_, p_ in pol.named_parameters():
            if id(p_) in vh:
                continue
            keep = bool(_re.search(args.train_only, name_))
            p_.requires_grad_(keep)
            n_tr += p_.numel() if keep else 0
            n_fr += 0 if keep else p_.numel()
        print(json.dumps({"train_only": args.train_only, "actor_params_trained": n_tr, "actor_params_frozen": n_fr}), flush=True)
        assert n_tr > 0, "--train-only matches no parameter"
    opt = torch.optim.AdamW([{"params": [p_ for p_ in pol.parameters() if id(p_) not in vh and p_.requires_grad], "name": "actor"},
                             {"params": list(pol.value_head.parameters()), "name": "critic"}],
                            lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    crit = copt = None
    if args.critic == "hand":  # identical initialisation in every run: fixed seed, zero output layer
        from src.ppo.critic_features import DIM, critic_features
        g_ = torch.Generator().manual_seed(1234)
        H = args.critic_hidden
        crit = torch.nn.Sequential(torch.nn.Linear(DIM, H), torch.nn.Tanh(), torch.nn.Linear(H, H), torch.nn.Tanh(), torch.nn.Linear(H, 1))
        with torch.no_grad():
            for m_ in crit:
                if isinstance(m_, torch.nn.Linear):
                    m_.weight.copy_(torch.randn(m_.weight.shape, generator=g_) / m_.in_features ** 0.5)
                    m_.bias.zero_()
            crit[-1].weight.zero_()
        crit = crit.cuda()
        copt = torch.optim.AdamW(crit.parameters(), lr=args.critic_lr, weight_decay=args.critic_wd)

        def crit_value(obs_list):
            x = torch.tensor(np.stack([critic_features(o, env.goal[i], int(env.steps[i]), args.max_steps)
                                       for i, o in enumerate(obs_list)]), device="cuda")
            with torch.no_grad():
                return x, crit(x).squeeze(-1)
    E = args.envs
    env = BatchEnv(E, max_steps=args.max_steps)
    next_seed = [40000 + args.seed * 1_000_000]

    gw = dict((k, float(v)) for k, v in (x.split(":") for x in args.goal_weights.split(","))) if args.goal_weights else {}
    gw_max = max([1.0, *gw.values()])
    seed_rng = np.random.default_rng(1234 + args.seed)

    def act_start(r):
        """Index of the first response token that overlaps '<action>' (0 = no tag: whole response)."""
        pos = codec.decode(r).rfind("<action>")
        if pos < 0:
            return 0
        lo, hi = 1, len(r)  # smallest k with len(decode(r[:k])) > pos
        while lo < hi:
            mid = (lo + hi) // 2
            if len(codec.decode(r[:mid])) > pos:
                hi = mid
            else:
                lo = mid + 1
        return lo - 1

    def new_seed():
        while True:
            s = next_seed[0]
            next_seed[0] += 1
            if not gw or seed_rng.random() < gw.get(goal_of(s), 1.0) / gw_max:
                return s

    seeds = {i: new_seed() for i in range(E)}
    env.reset(seeds, {i: goal_of(s) for i, s in seeds.items()})
    log = open(f"{args.out}/ppo_log.jsonl", "w")
    outl = open(f"{args.out}/ratio_outliers.jsonl", "w")
    json.dump(vars(args) | {"init_ckpt": os.path.abspath(args.ckpt), "kind": pol.kind},
              open(f"{args.out}/config.json", "w"), indent=1)
    total_steps, upd, t0 = 0, 0, time.time()
    ep_stats = []
    ep_ret = np.zeros(E)
    while total_steps < args.budget:
        # ------------------------------------------------------------------ rollout
        buf = {k: [] for k in ("prompt", "resp", "lp", "v", "r", "done", "valid", "ref", "cf", "a0")}
        n_invalid = 0
        ep_before = len(ep_stats)
        for t in range(args.rollout):
            obs_list = [env.observation(i) for i in range(E)]
            texts = [slm_input(obs_list[i], env.goal[i]) for i in range(E)]
            prompts = [codec.pair(x)[0] for x in texts]
            if crit is not None:
                cf, state_value = crit_value(obs_list)
            resp = generate(pol, prompts, max_new=args.max_new, temperature=1.0, generator=gen)
            with torch.no_grad():
                if args.ppo_on == "action":
                    _, v, _, _, tok, _ = seq_logprobs(pol, prompts, resp, return_tokens=True)
                    a0 = [act_start(r) for r in resp]
                    lp = torch.stack([tok[i, len(prompts[i]) - 1 + a0[i]:].sum() for i in range(E)])
                else:
                    lp, v, _, _ = seq_logprobs(pol, prompts, resp)
                    a0 = [0] * E
                buf["a0"].append(a0)
                if crit is not None:
                    v = state_value
                    buf["cf"].append(cf.cpu())
                if ref is not None:
                    _, _, _, _, rtok, rm = seq_logprobs(ref, prompts, resp, return_tokens=True)
                    buf["ref"].append([rtok[i][rm[i]].float().cpu() for i in range(E)])
                else:
                    buf["ref"].append([None] * E)
            acts, rew = [], np.zeros(E)
            valid_t = []
            for i in range(E):
                p = parse_response(codec.decode(resp[i]))
                valid_t.append(bool(p["valid"]))
                acts.append(p["action"] if p["valid"] else "NOOP")
                if not p["valid"]:
                    rew[i] -= 0.1
                    n_invalid += 1
            infos = env.step(acts)
            dones = np.zeros(E)
            reset = {}
            for i, info in enumerate(infos):
                rew[i] += (1.0 if info["goal_success"] else 0.0) + shaping(env.goal[i], info["new_achievements"])
                rew[i] -= args.step_cost
                if info["stop_reason"] == "death":
                    rew[i] -= args.death_penalty
                ep_ret[i] += rew[i]
                if info["done"]:
                    dones[i] = 1
                    ep_stats.append({"goal": env.goal[i], "success": info["goal_success"], "len": info["step"],
                                     "ret": ep_ret[i], "reason": info["stop_reason"]})
                    ep_ret[i] = 0
                    reset[i] = new_seed()
            if reset:
                env.reset(reset, {i: goal_of(s) for i, s in reset.items()})
            buf["prompt"].append(prompts)
            buf["resp"].append(resp)
            buf["lp"].append(lp.float().cpu().numpy())
            buf["v"].append(v.float().cpu().numpy())
            buf["r"].append(rew)
            buf["done"].append(dones)
            buf["valid"].append(valid_t)
            total_steps += E
        # bootstrap value for the state after the last step
        with torch.no_grad():
            obs_list = [env.observation(i) for i in range(E)]
            if crit is not None:
                _, last_v = crit_value(obs_list)
            else:
                texts = [slm_input(obs_list[i], env.goal[i]) for i in range(E)]
                prompts = [codec.pair(x)[0] for x in texts]
                _, last_v, _, _ = seq_logprobs(pol, prompts, [[] for _ in range(E)])
        last_v = last_v.float().cpu().numpy()
        T = args.rollout
        V = np.stack(buf["v"])
        R, D = np.stack(buf["r"]), np.stack(buf["done"])
        adv = np.zeros((T, E))
        gae = np.zeros(E)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else V[t + 1]
            delta = R[t] + args.gamma * nv * (1 - D[t]) - V[t]
            gae = delta + args.gamma * args.gae * (1 - D[t]) * gae
            adv[t] = gae
        ret = adv + V
        if args.vf_lambda >= 0 and args.vf_lambda != args.gae:
            g2, a2 = np.zeros(E), np.zeros((T, E))
            for t in reversed(range(T)):
                nv = last_v if t == T - 1 else V[t + 1]
                delta = R[t] + args.gamma * nv * (1 - D[t]) - V[t]
                g2 = delta + args.gamma * args.vf_lambda * (1 - D[t]) * g2
                a2[t] = g2
            ret = a2 + V
        ev_roll = float(1 - np.var(ret - V) / (np.var(ret) + 1e-8))
        flat = [(buf["prompt"][t][i], buf["resp"][t][i], buf["lp"][t][i], V[t, i], adv[t, i], ret[t, i], buf["valid"][t][i],
                 buf["ref"][t][i], buf["a0"][t][i]) for t in range(T) for i in range(E)]
        warm = upd < args.vf_warmup
        actor_scale = 0.0 if warm else (min(1.0, (upd - args.vf_warmup + 1) / args.actor_ramp) if args.actor_ramp else 1.0)
        for g in opt.param_groups:
            g["lr"] = args.lr * (actor_scale if g["name"] == "actor" else 1.0)
        A = np.array([f[4] for f in flat])
        if not args.no_adv_norm:
            A = (A - A.mean()) / (A.std() + 1e-8)
        crit_loss = None
        if crit is not None:  # fit the separate critic on this rollout (after its values were used for the advantages)
            X = torch.cat(buf["cf"]).cuda()  # (T*E, DIM), same order as flat
            Y = torch.tensor(ret.reshape(-1), device="cuda", dtype=torch.float32)
            crng = torch.Generator(device="cuda").manual_seed(upd)
            cl = []
            for _ in range(args.critic_epochs):
                cperm = torch.randperm(len(X), device="cuda", generator=crng)
                for s in range(0, len(X), 256):
                    j = cperm[s: s + 256]
                    closs = ((crit(X[j]).squeeze(-1) - Y[j]) ** 2).mean()
                    copt.zero_grad(set_to_none=True)
                    closs.backward()
                    copt.step()
                    cl.append(closs.item())
            crit_loss = float(np.mean(cl))
        # ------------------------------------------------------------------ update
        pol.eval()  # no dropout in the update: the response log-prob is recomputed exactly as it was sampled
        stats = {"pg": [], "vf": [], "ent": [], "kl": [], "clipfrac": [], "ratio_loss": [], "bpc": [], "n_outlier": [],
                 "max_abs_logr": [], "kl_median": [], "kl_ref": [], "kl_ref_tok": []}
        rng = np.random.default_rng(upd)
        stop = False
        for _ in range(0 if (warm and crit is not None) else args.epochs):
            if stop:
                break
            perm = rng.permutation(len(flat))
            for s in range(0, len(flat), args.mb):
                kl_hist = stats["kl" if args.kl_stat == "mean" else "kl_median"]
                if kl_hist and np.mean(kl_hist[-4:]) > args.target_kl:
                    stop = True
                    break
                idx = perm[s: s + args.mb]
                micro = args.micro or len(idx)
                opt.zero_grad(set_to_none=True)
                logr_all, ratio_all, ent_all, agg = [], [], [], {"pg": 0.0, "vf": 0.0, "kl_ref": 0.0, "k3": 0.0, "ntok": 0.0}
                for m0 in range(0, len(idx), micro):  # gradient accumulation: identical update, less activation memory
                    midx = idx[m0: m0 + micro]
                    w = len(midx) / len(idx)
                    pr = [flat[j][0] for j in midx]
                    rs = [flat[j][1] for j in midx]
                    old_lp = torch.tensor([flat[j][2] for j in midx], device="cuda")
                    old_v = torch.tensor([flat[j][3] for j in midx], device="cuda", dtype=torch.float32)
                    adv_t = torch.tensor(A[midx], device="cuda", dtype=torch.float32)
                    ret_t = torch.tensor([flat[j][5] for j in midx], device="cuda", dtype=torch.float32)
                    new_lp, v, ent, rout, ntok, rmask = seq_logprobs(pol, pr, rs, with_routing=pol.kind != "gpt2", return_tokens=True,
                                                                      detach_value=args.vf_detach or warm or crit is not None)
                    if args.ppo_on == "action":  # same token range as at sampling time
                        new_lp = torch.stack([ntok[j, len(pr[j]) - 1 + flat[jj][8]:].sum() for j, jj in enumerate(midx)])
                    logr = new_lp - old_lp
                    ratio = torch.exp(logr.clamp(max=20))
                    surr = torch.min(ratio * adv_t, torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * adv_t)
                    if args.dual_clip > 1:
                        surr = torch.where(adv_t < 0, torch.max(surr, args.dual_clip * adv_t), surr)
                    pg = -surr.mean()
                    with torch.no_grad():  # outlier diagnostics: sequences whose summed log-prob moved by > 5 nats
                        for j in (logr.abs() > 5).nonzero().flatten().tolist()[:3]:
                            outl.write(json.dumps({"update": upd + 1, "logr": logr[j].item(), "adv": adv_t[j].item(),
                                                   "resp_len": len(rs[j]), "valid": bool(flat[midx[j]][6]),
                                                   "resp": codec.decode(rs[j])[:200]}) + "\n")
                    v_clip = old_v + (v - old_v).clamp(-0.2, 0.2)
                    vf = torch.max((v - ret_t) ** 2, (v_clip - ret_t) ** 2).mean()
                    if warm:  # value warm-up: fit the value head only (unclipped), policy untouched
                        vf = ((v - ret_t) ** 2).mean()
                    loss = pg + (0.0 if crit is not None else args.vf_coef * vf) - args.ent_coef * ent.mean()
                    if ref is not None:
                        ref_full = torch.zeros_like(ntok)
                        for j, jj in enumerate(midx):
                            a = len(pr[j]) - 1
                            ref_full[j, a: a + len(rs[j])] = flat[jj][7].to(ntok.device)
                        d = (ref_full - ntok) * rmask
                        k3 = (torch.exp(d) - d - 1) * rmask
                        kl_ref = k3.sum(-1).mean()
                        loss = loss + args.kl_coef * kl_ref
                        agg["kl_ref"] += w * kl_ref.item()
                        agg["k3"] += k3.sum().item()
                        agg["ntok"] += rmask.sum().item()
                    if rout is not None:
                        out, mask = rout
                        rl = ratio_loss(out.boundary_prob, out.boundary_mask, mask if out.forced is None else mask & ~out.forced,
                                        args.ratio_N)
                        stats["ratio_loss"].append(rl.item())
                        stats["bpc"].append((mask.sum() / out.n_chunks.sum()).item())
                        if args.lam > 0:
                            loss = loss + args.lam * rl
                    if warm:  # value warm-up: nothing but the value head is trained
                        loss = args.vf_coef * vf
                    (loss * w).backward()
                    agg["pg"] += w * pg.item()
                    agg["vf"] += w * vf.item()
                    logr_all.append(logr.detach())
                    ratio_all.append(ratio.detach())
                    ent_all.append(ent.detach())
                torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
                opt.step()
                logr, ratio, ent = torch.cat(logr_all), torch.cat(ratio_all), torch.cat(ent_all)
                stats["n_outlier"].append(int((logr.abs() > 5).sum().item()))
                stats["max_abs_logr"].append(logr.abs().max().item())
                if ref is not None:
                    stats["kl_ref"].append(agg["kl_ref"])
                    stats["kl_ref_tok"].append(agg["k3"] / max(1.0, agg["ntok"]))
                stats["pg"].append(agg["pg"])
                stats["vf"].append(agg["vf"])
                stats["ent"].append(ent.mean().item())
                kl_i = (ratio - 1) - logr
                stats["kl"].append(kl_i.mean().item())
                stats["kl_median"].append(kl_i.median().item())
                stats["clipfrac"].append(((ratio - 1).abs() > args.clip).float().mean().item())
        upd += 1
        recent = ep_stats[-200:]
        rec = {"update": upd, "env_steps": total_steps, "time": time.time() - t0, "warmup": warm, "actor_lr_scale": actor_scale,
               "invalid_frac": n_invalid / (E * T), "mean_reward": float(R.mean()), "ev": ev_roll, "critic_loss": crit_loss,
               "upd_episodes": len(ep_stats) - ep_before,
               "upd_success": float(np.mean([e["success"] for e in ep_stats[ep_before:]])) if len(ep_stats) > ep_before else None,
               "upd_death": float(np.mean([e["reason"] == "death" for e in ep_stats[ep_before:]])) if len(ep_stats) > ep_before else None,
               "upd_len": float(np.mean([e["len"] for e in ep_stats[ep_before:]])) if len(ep_stats) > ep_before else None,
               "episodes": len(ep_stats),
               "recent_success": float(np.mean([e["success"] for e in recent])) if recent else None,
               **{k: float(np.mean(v)) if v else None for k, v in stats.items()},
               "n_outlier": int(np.sum(stats["n_outlier"])), "minibatches": len(stats["pg"]),
               "minibatches_max": args.epochs * -(-len(flat) // args.mb), "max_abs_logr": float(np.max(stats["max_abs_logr"])) if stats["max_abs_logr"] else None}
        outl.flush()
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)
        if str(upd) in args.save_at.split(","):
            torch.save({"kind": pol.kind, "model_opts": ck.get("model_opts", {}), "state_dict": pol.state_dict(), "bpe_path": ck["bpe_path"],
                        "meta": ck["meta"], "ppo": vars(args), "env_steps": total_steps, "ppo_time_s": time.time() - t0,
                        "critic": crit.state_dict() if crit is not None else None}, f"{args.out}/upd{upd}.pt")
    torch.save({"kind": pol.kind, "model_opts": ck.get("model_opts", {}), "state_dict": pol.state_dict(), "bpe_path": ck["bpe_path"], "meta": ck["meta"],
                "ppo": vars(args), "env_steps": total_steps, "ppo_time_s": time.time() - t0,
                "critic": crit.state_dict() if crit is not None else None},
               f"{args.out}/final.pt.partial")
    os.replace(f"{args.out}/final.pt.partial", f"{args.out}/final.pt")
    json.dump(ep_stats, open(f"{args.out}/train_episodes.json", "w"))


if __name__ == "__main__":
    main()
