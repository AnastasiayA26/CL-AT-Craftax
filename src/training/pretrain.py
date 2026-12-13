"""Pretrain an SLM from scratch on the teacher corpus (next-token prediction).

  python -m src.training.pretrain --model gpt2   --out reproduction/ckpt/gpt2
  python -m src.training.pretrain --model hnet   --out reproduction/ckpt/hnet
  python -m src.training.pretrain --model hybrid --out reproduction/ckpt/hybrid

All three models see the same samples in the same order (same shuffling seed, same batch size,
same number of updates). Loss = mean CE over response tokens + w_in * mean CE over input tokens
(+ alpha * H-Net ratio loss for the H-Net models, paper default alpha=0.03).
"""
import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F

from src.models.architectures import n_params, ratio_loss
from src.models.policy import Policy, pad_batch
from src.tokenization.codec import Codec


def load(path):
    return [json.loads(l) for l in open(path)]


def batches(data, bs, rng, idx=None):
    if idx is None:
        idx = list(range(len(data)))
    rng.shuffle(idx)
    for i in range(0, len(idx) - bs + 1, bs):
        yield [data[j] for j in idx[i: i + bs]]


def step_loss(pol, codec, batch, args, device):
    seqs, plen, alen = [], [], []
    for d in batch:
        p, t = codec.pair(d["input"], d["target"])
        seqs.append(p + t)
        plen.append(len(p))
        # first token of the "<action>...</action>" part of the response (tokens before it are the reasoning)
        alen.append(len(p) + len(codec.encode(d["target"][: d["target"].rindex("<action>")])) if "<action>" in d["target"] else len(p + t))
    ids, mask = pad_batch(seqs, device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if pol.kind == "gpt2":
            logits = pol.lm(input_ids=ids, attention_mask=mask.long()).logits
            rout = None
        else:
            rout = pol.lm(ids, mask)
            logits = rout.logits
    ce = F.cross_entropy(logits.float()[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1),
                         reduction="none").view(ids.shape[0], -1)
    valid = mask[:, 1:]
    pos = torch.arange(ids.shape[1] - 1, device=device)[None]
    is_resp = (pos >= torch.tensor(plen, device=device)[:, None] - 1) & valid
    is_inp = valid & ~is_resp
    resp = (ce * is_resp).sum() / is_resp.sum()
    inp = (ce * is_inp).sum() / is_inp.sum()
    is_act = (pos >= torch.tensor(alen, device=device)[:, None] - 1) & valid
    act = (ce * is_act).sum() / is_act.sum().clamp(min=1)
    if args.w_action != 1.0:  # response loss with the action tokens weighted w_action times (weighted mean)
        w = is_resp.float() + (args.w_action - 1.0) * is_act.float()
        loss = (ce * w).sum() / w.sum() + args.w_input * inp
    else:
        loss = resp + args.w_input * inp
    stats = {"resp_ce": resp.item(), "inp_ce": inp.item(), "act_ce": act.item(),
             "resp_tokens": is_resp.sum().item(), "inp_tokens": is_inp.sum().item(),
             "bytes": sum(len((d["input"] + "\n" + d["target"]).encode()) for d in batch)}
    if rout is not None:
        rl = ratio_loss(rout.boundary_prob, rout.boundary_mask, mask if rout.forced is None else mask & ~rout.forced, args.ratio_N)
        loss = loss + args.alpha * rl
        stats.update(ratio_loss=rl.item(), chunks=rout.n_chunks.sum().item(), seq_bytes=mask.sum().item())
    return loss, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["gpt2", "hnet", "hybrid"], required=True)
    ap.add_argument("--data", default="reproduction/data_f")
    ap.add_argument("--bpe", default="src/tokenization/gptoss.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--w-input", type=float, default=0.1)
    ap.add_argument("--alpha", type=float, default=0.03)
    ap.add_argument("--ratio-N", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-updates", type=int, default=0)
    ap.add_argument("--pos2d", action="store_true", help="H-Net models: line / column embeddings for every byte")
    ap.add_argument("--line-bounds", action="store_true", help="H-Net models: force a chunk boundary at every line start")
    ap.add_argument("--chunk-pos2d", action="store_true", help="H-Net models: line / column embeddings for every chunk (main network input)")
    ap.add_argument("--grid-lines", default=None, help="H-Net models: 'a,b' = every byte on input lines a..b is its own chunk")
    ap.add_argument("--dropout", type=float, default=0.0,
                    help="residual dropout in the main network (GPT-2 blocks / H-Net main transformer); training only")
    ap.add_argument("--w-action", type=float, default=1.0,
                    help="weight of the <action>...</action> tokens inside the response loss (1 = plain mean over response tokens)")
    ap.add_argument("--wd", type=float, default=0.1, help="AdamW weight decay")
    ap.add_argument("--val", default=None, help="validation file (default: <data>/validation.jsonl)")
    ap.add_argument("--pickaxe-windows", help="repeat table-to-wood-pickaxe training steps twice at fixed updates")
    ap.add_argument("--init", default=None,
                    help="continue from this checkpoint (weights only; fresh optimizer + warm-up/cosine schedule). "
                         "Reported updates / bytes / time are cumulative over both stages.")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = "cuda"
    torch.manual_seed(args.seed)
    codec = Codec("bpe", os.path.abspath(args.bpe)) if args.model == "gpt2" else Codec("bytes")
    opts = {k: True for k in ("pos2d", "line_bounds", "chunk_pos2d") if getattr(args, k)} if args.model != "gpt2" else {}
    if args.grid_lines and args.model != "gpt2":
        opts["grid_lines"] = [int(x) for x in args.grid_lines.split(",")]
    if args.dropout > 0:
        opts["dropout"] = args.dropout
    pol = Policy(args.model, codec, opts).to(device)
    prior = {"updates": 0, "bytes_seen": 0, "train_time_s": 0.0}
    if args.init:
        ck0 = torch.load(args.init, map_location="cpu", weights_only=False)
        assert ck0["kind"] == args.model
        pol.load_state_dict(ck0["state_dict"], strict=True)
        s0 = json.load(open(os.path.join(os.path.dirname(args.init), "summary.json")))
        prior = {k: s0[k] for k in prior}
    train, val = load(f"{args.data}/train.jsonl"), load(args.val or f"{args.data}/validation.jsonl")
    sampler = None
    if args.pickaxe_windows:
        import hashlib
        from pathlib import Path
        from src.training.pickaxe_sampling import TransitionSampler
        manifest = json.loads(Path(args.pickaxe_windows).read_text())
        with open(f"{args.data}/train.jsonl", "rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != manifest["train_sha256"]:
                raise ValueError("Training data changed since transition selection")
        sampler = TransitionSampler(train, manifest)
    steps_per_epoch = len(train) // args.bs
    total = steps_per_epoch * args.epochs if not args.max_updates else args.max_updates
    opt = torch.optim.AdamW(pol.lm.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / args.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / total)))))
    meta = dict(vars(args), params_total=n_params(pol.lm), params_value_head=n_params(pol.value_head),
                n_train=len(train), n_val=len(val), total_updates=total, prior=prior)
    print(json.dumps(meta), flush=True)
    log = open(f"{args.out}/train_log.jsonl", "w")
    rng = random.Random(args.seed)
    upd, t0, seen_bytes, best = 0, time.time(), 0, float("inf")

    def evaluate():
        pol.eval()
        agg, n = {}, 0
        with torch.no_grad():
            for i in range(0, len(val) - args.bs + 1, args.bs):
                _, s = step_loss(pol, codec, val[i: i + args.bs], args, device)
                for k, v in s.items():
                    agg[k] = agg.get(k, 0) + v
                n += 1
        pol.train()
        out = {k: v / n for k, v in agg.items()}
        if "chunks" in out:
            out["bytes_per_chunk"] = out["seq_bytes"] / out["chunks"]
        return out

    def save(tag, extra):
        torch.save({"kind": args.model, "model_opts": opts, "state_dict": pol.state_dict(), "bpe_path": os.path.abspath(args.bpe),
                    "meta": meta, **extra}, f"{args.out}/{tag}.pt")

    pol.train()
    done = False
    for ep in range(args.epochs):
        indices = sampler.epoch_indices(args.bs, rng) if sampler else None
        for batch in batches(train, args.bs, rng, indices):
            loss, s = step_loss(pol, codec, batch, args, device)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(pol.lm.parameters(), 1.0)
            opt.step()
            sched.step()
            upd += 1
            seen_bytes += s["bytes"]
            if upd % 50 == 0:
                rec = {"update": upd, "epoch": ep, "loss": loss.item(), "lr": sched.get_last_lr()[0],
                       "grad_norm": gn.item(), "bytes_seen": seen_bytes, "time": time.time() - t0, **s}
                if "chunks" in s:
                    rec["bytes_per_chunk"] = s["seq_bytes"] / s["chunks"]
                log.write(json.dumps(rec) + "\n")
                log.flush()
            if upd % 500 == 0:
                print(f"upd {upd}/{total} ep {ep} loss {loss.item():.4f} resp {s['resp_ce']:.4f} "
                      f"{('bpc %.2f' % (s['seq_bytes'] / s['chunks'])) if 'chunks' in s else ''} "
                      f"{time.time() - t0:.0f}s", flush=True)
            if upd >= total:
                done = True
                break
        v = evaluate()
        v.update(epoch=ep, update=upd, time=time.time() - t0, bytes_seen=seen_bytes)
        log.write(json.dumps({"val": v}) + "\n")
        log.flush()
        print("VAL", json.dumps(v), flush=True)
        extra = {"val": v, "updates": prior["updates"] + upd, "bytes_seen": prior["bytes_seen"] + seen_bytes,
                 "train_time_s": prior["train_time_s"] + time.time() - t0}
        save("last", extra)
        if v["resp_ce"] < best:
            best = v["resp_ce"]
            save("best", extra)
        if done:
            break
    json.dump({"updates": prior["updates"] + upd, "bytes_seen": prior["bytes_seen"] + seen_bytes,
               "train_time_s": prior["train_time_s"] + time.time() - t0, "best_val_resp_ce": best,
               "stage_updates": upd, "stage_bytes_seen": seen_bytes,
               **meta}, open(f"{args.out}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
