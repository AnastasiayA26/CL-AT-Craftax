"""Recompute the boundary illustration on CPU with the released Qwen student policies."""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/qwen/boundaries.json"


def example(data):
    # Identical ASCII text for all models, with one byte per visible character.
    answer = data["qwen"]["GPT-2"][0]["example"]
    prompt = data["example"]["input"]
    assert prompt.isascii() and answer.isascii()
    return prompt + "\n", answer


def trace():
    import torch

    sys.path.insert(0, str(ROOT))
    from src.models.policy import load_policy

    torch.set_num_threads(1)
    data = json.loads((ROOT / "results/metrics.json").read_text())
    manifest = json.loads((ROOT / "configs/qwen_release.json").read_text())
    prompt, answer = example(data)
    text = prompt + answer
    result = {
        "seed": data["example"]["seed"],
        "text": "metrics.json: example.input + newline + qwen.GPT-2[0].example, excluding EOS",
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "prompt_bytes": len(prompt),
        "answer_bytes": len(answer),
        "precision": "CPU float32",
        "models": {},
    }
    for key in ("gpt2-pre.pt", "hnet-pre.pt", "hybrid-pre.pt"):
        item = manifest[key]
        path = ROOT / "artifacts" / item["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Checkpoint mismatch: {key}")
        pol, _ = load_policy(path, device="cpu")
        pol.eval()
        if pol.kind == "gpt2":
            # Pair components are encoded separately, just as in training.
            starts = []
            offset = 0
            for phrase in (prompt, answer):
                for token in pol.codec.encode(phrase):
                    piece = pol.codec.decode([token])
                    assert piece and text.startswith(piece, offset)
                    starts.append(offset)
                    offset += len(piece)
            assert offset == len(text)
            forced = []
        else:
            ids = torch.tensor([pol.codec.encode(text)])
            with torch.inference_mode():
                h = pol.lm.encoder(pol.lm.embed_ids(ids))
                _, boundaries = pol.lm.routing(h, torch.ones_like(ids, dtype=torch.bool), ids)
                forced = pol.lm.forced_bounds(ids)[0].nonzero().flatten().tolist()
                starts = boundaries[0].nonzero().flatten().tolist()
        result["models"][key] = {
            "starts": starts,
            "forced": forced,
            "prompt_units": sum(i < len(prompt) for i in starts),
            "answer_units": sum(i >= len(prompt) for i in starts),
        }
        print(key, len(starts), "units including", len(forced), "fixed boundaries")
    return result


if __name__ == "__main__":
    OUT.write_text(json.dumps(trace(), ensure_ascii=False, separators=(",", ":")) + "\n")
