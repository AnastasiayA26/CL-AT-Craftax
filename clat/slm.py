"""Shared SLM utilities: encoding, model construction/loading, batched generation and log-probs.

Sequence layout (all models):  <input text> "\n" <target text> <EOS>
  GPT-2  : BPE ids, EOS = "<|eos|>" (id 0)
  H-Net* : UTF-8 bytes, EOS = byte 0 (never present in the text)
"""
import json
from pathlib import Path
import re

import torch
import torch.nn.functional as F

from models import HNetLM, make_gpt2

STOP = "</action>"


class Codec:
    def __init__(self, kind, bpe_path=None):
        self.kind = kind
        if kind == "bpe":
            from tokenizers import Tokenizer
            self.tok = Tokenizer.from_file(bpe_path)
            self.eos = self.tok.token_to_id("<|eos|>")
            self.vocab = self.tok.get_vocab_size()
        else:
            self.eos, self.vocab = 0, 256

    def encode(self, s):
        return self.tok.encode(s).ids if self.kind == "bpe" else list(s.encode("utf-8"))

    def decode(self, ids):
        ids = [i for i in ids if i != self.eos]
        return self.tok.decode(ids) if self.kind == "bpe" else bytes(ids).decode("utf-8", errors="replace")

    def pair(self, inp, target=None):
        """Return (prompt_ids, target_ids). target_ids end with EOS."""
        p = self.encode(inp + "\n")
        if target is None:
            return p, None
        return p, self.encode(target) + [self.eos]


def build(kind, codec_vocab=None, opts=None):
    opts = opts or {}
    if kind == "gpt2":
        return make_gpt2(codec_vocab, dropout=opts.get("dropout", 0.0))
    if kind == "hnet":
        return HNetLM(inner="hnet", **opts)
    if kind == "hybrid":
        return HNetLM(inner="gpt2", **opts)
    raise ValueError(kind)


class Policy(torch.nn.Module):
    """LM + scalar value head. The value is read from the final hidden state at the last prompt
    position (i.e. estimated before the response is generated)."""

    def __init__(self, kind, codec, opts=None):
        super().__init__()
        self.kind, self.codec, self.opts = kind, codec, dict(opts or {})
        self.lm = build(kind, codec.vocab, self.opts)
        d = 256 if kind == "gpt2" else self.lm.d_outer
        self.value_head = torch.nn.Sequential(torch.nn.Linear(d, 128), torch.nn.Tanh(), torch.nn.Linear(128, 1))
        torch.nn.init.zeros_(self.value_head[2].weight)
        torch.nn.init.zeros_(self.value_head[2].bias)

    def hidden_and_logits(self, ids, mask):
        """Returns logits (b,l,V), last hidden states (b,l,d), and H-Net routing outputs (or None)."""
        if self.kind == "gpt2":
            out = self.lm(input_ids=ids, attention_mask=mask.long(), output_hidden_states=True)
            return out.logits, out.hidden_states[-1], None
        cache = {}
        hook = self.lm.decoder.register_forward_hook(lambda m, i, o: cache.__setitem__("h", o))
        out = self.lm(ids, mask)
        hook.remove()
        return out.logits, cache["h"], out


def pad_batch(seqs, pad=0, device="cuda"):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.bool)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        mask[i, : len(s)] = True
    return ids.to(device), mask.to(device)


def seq_logprobs(policy, prompts, responses, device="cuda", with_routing=False, return_tokens=False, detach_value=False):
    """Sum of log-probs of each response under ``policy`` + value at last prompt position.
    Also returns per-token entropy mean and (for H-Net) routing outputs on the full sequences."""
    seqs = [p + r for p, r in zip(prompts, responses)]
    ids, mask = pad_batch(seqs, device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits, hid, rout = policy.hidden_and_logits(ids, mask)
    logp = F.log_softmax(logits.float()[:, :-1], dim=-1)
    tgt = ids[:, 1:]
    tok_lp = logp.gather(-1, tgt[..., None]).squeeze(-1)
    rmask = torch.zeros_like(tgt, dtype=torch.bool)
    for i, (p, r) in enumerate(zip(prompts, responses)):
        rmask[i, len(p) - 1: len(p) - 1 + len(r)] = True
    lp_sum = (tok_lp * rmask).sum(-1)
    ent = -(logp.exp() * logp).sum(-1)
    ent = (ent * rmask).sum(-1) / rmask.sum(-1).clamp(min=1)
    last = torch.tensor([len(p) - 1 for p in prompts], device=device)
    h_last = hid.float()[torch.arange(len(seqs), device=device), last]
    v = policy.value_head(h_last.detach() if detach_value else h_last).squeeze(-1)
    if return_tokens:  # per-token log-probs of the response tokens (zeros elsewhere) and their mask
        return lp_sum, v, ent, (rout, mask) if with_routing else None, tok_lp * rmask, rmask
    return lp_sum, v, ent, (rout, mask) if with_routing else None


@torch.no_grad()
def generate(policy, prompts, max_new=320, temperature=0.0, device="cuda", generator=None):
    """Batched autoregressive generation until EOS or '</action>'. Returns list of response id lists.
    GPT-2 uses a KV cache (left-padded); H-Net models use clat/fastgen.py (incremental)."""
    policy.eval()
    codec = policy.codec
    stop_ids = codec.encode(STOP)
    n = len(prompts)
    outs = [[] for _ in range(n)]
    alive = list(range(n))

    def pick(logits):
        if temperature <= 0:
            return logits.argmax(-1)
        probs = F.softmax(logits.float() / temperature, dim=-1)
        return torch.multinomial(probs, 1, generator=generator).squeeze(-1)

    def finished(i):
        o = outs[i]
        if o and o[-1] == codec.eos:
            return True
        if len(o) >= max_new:
            return True
        if codec.kind == "bytes":
            return len(o) >= len(stop_ids) and o[-len(stop_ids):] == stop_ids
        return STOP in codec.decode(o[-8:])

    if policy.kind == "gpt2":
        L = max(len(p) for p in prompts)
        ids = torch.zeros((n, L), dtype=torch.long)
        att = torch.zeros((n, L), dtype=torch.long)
        for i, p in enumerate(prompts):
            ids[i, L - len(p):] = torch.tensor(p)
            att[i, L - len(p):] = 1
        ids, att = ids.to(device), att.to(device)
        pos = (att.cumsum(-1) - 1).clamp(min=0)
        past, cur, cur_pos = None, ids, pos
        done = torch.zeros(n, dtype=torch.bool, device=device)
        for _ in range(max_new):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = policy.lm(input_ids=cur, attention_mask=att, position_ids=cur_pos, past_key_values=past,
                                use_cache=True)
            past = out.past_key_values
            nxt = pick(out.logits[:, -1])
            for i in range(n):
                if not done[i]:
                    outs[i].append(int(nxt[i]))
                    if finished(i):
                        done[i] = True
            if done.all():
                break
            cur = nxt[:, None]
            att = torch.cat([att, torch.ones((n, 1), dtype=torch.long, device=device)], 1)
            cur_pos = cur_pos[:, -1:] + 1
        return outs

    # H-Net models: incremental decoding with cached encoder/decoder SSM states and main-network KV cache
    # (clat/fastgen.py; verified equal to full re-computation up to 2e-5 in logits).
    from fastgen import hnet_generate
    return hnet_generate(policy.lm, prompts, finished, outs, pick, max_new)


def load_policy(ckpt_path, device="cuda"):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if ck["kind"] == "gpt2":
        saved = Path(ck["bpe_path"])
        # Released weights reference the original host. Match the tokenizer by corpus.
        local = Path(__file__).resolve().parents[1] / saved.parent.name / saved.name
        tokenizer = local if str(saved).startswith("/workspace/craftax/project/") else saved
        codec = Codec("bpe", str(tokenizer))
    else:
        codec = Codec("bytes")
    pol = Policy(ck["kind"], codec, ck.get("model_opts"))
    pol.load_state_dict(ck["state_dict"], strict=True)
    return pol.to(device), ck


def response_text(codec, ids):
    return codec.decode(ids)
