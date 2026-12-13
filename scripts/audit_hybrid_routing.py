"""Measure model-selected and fixed boundaries on the GPT-OSS validation split."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "reproduction" / "routing"
CHECKPOINTS = ("hybrid_f_s2", "hybrid_f_grid", "hybrid_f_plain")


def audit():
    import torch

    sys.path.insert(0, str(ROOT))
    from src.models.policy import load_policy

    RUN.mkdir(parents=True, exist_ok=True)
    with (ROOT / "reproduction" / "data_f" / "validation.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream]
    with torch.inference_mode():
        for name in CHECKPOINTS:
            path = RUN / (name + ".json")
            if path.exists():
                continue
            source = ROOT / "artifacts" if name == "hybrid_f_s2" else ROOT / "reproduction"
            policy, _ = load_policy(source / "ckpt" / name / "best.pt", device="cpu")
            lm = policy.lm.eval()
            # Routing ends before the inner GPT-2 and decoder in HNetLM.forward.
            for key in ("embed", "encoder", "q_proj", "k_proj", "line_emb", "col_emb"):
                if hasattr(lm, key):
                    getattr(lm, key).cuda()
            totals = {s: {"positions": 0, "boundaries": 0, "forced": 0} for s in ("input", "response")}
            for i, row in enumerate(rows, 1):
                prompt, target = policy.codec.pair(row["input"], row["target"])
                ids = torch.tensor([prompt + target], device="cuda")
                mask = torch.ones_like(ids, dtype=torch.bool)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    encoded = lm.encoder(lm.embed_ids(ids))
                    _, boundaries = lm.routing(encoded, mask, ids)
                    forced = lm.forced_bounds(ids)
                if forced is None:
                    forced = torch.zeros_like(mask)
                for segment, bounds in (
                    ("input", slice(0, len(prompt))),
                    ("response", slice(len(prompt), None)),
                ):
                    counts = totals[segment]
                    counts["positions"] += boundaries[:, bounds].numel()
                    counts["boundaries"] += int(boundaries[:, bounds].sum())
                    counts["forced"] += int(forced[:, bounds].sum())
            for counts in totals.values():
                counts["positions_per_boundary"] = counts["positions"] / max(1, counts["boundaries"])
                counts["free_boundary_fraction"] = (counts["boundaries"] - counts["forced"]) / (
                    counts["positions"] - counts["forced"]
                )
            result = {
                "checkpoint": name + "/best.pt",
                "split": "data_f/validation.jsonl",
                "examples": len(rows),
                "positions_include_prompt_newline_and_response_eos": True,
                "segments": totals,
            }
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, indent=2) + "\n")
            tmp.replace(path)
            del policy, lm
            torch.cuda.empty_cache()
            print(f"{name} complete", flush=True)


if __name__ == "__main__":
    audit()
