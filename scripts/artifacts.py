"""Install the verified checkpoints or episodes for this release. No overwrite of different local files."""

import argparse
import hashlib
import subprocess
import json
from pathlib import Path
import re
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FILES = json.loads((ROOT / "configs/release.json").read_text())
FILES["qwen-weights"] = json.loads((ROOT / "configs/qwen_release.json").read_text())
QWEN_MODELS = "fansic04/craftax-cl-at-qwen-policies"
QWEN_REVISION = "6ba2e0bd0654981e88d01993ec89a97ca9b756ae"
DATA = "fansic04/craftax-cl-at"
MODELS = "fansic04/craftax-cl-at-policies"


ARTIFACTS = ROOT / "artifacts"
EVIDENCE_REV = "460c43edd92e222842c0a031a3492ab378e857aa"


def evidence_file(filename):
    """Reuse the original immutable Git objects, even for a shallow checkout."""
    target = ARTIFACTS / filename
    if target.is_file():
        return target
    if not (ROOT / ".git").exists():
        raise SystemExit(
            "Full audit needs a Git clone or the three original ZIPs in artifacts/evidence/. See ARTIFACTS.md."
        )
    git = ["git", "-C", str(ROOT)]
    found = subprocess.run(
        [*git, "cat-file", "-e", EVIDENCE_REV + "^{commit}"], stderr=subprocess.DEVNULL
    )
    if found.returncode:
        subprocess.run([*git, "fetch", "--no-tags", "--depth=1", "origin", EVIDENCE_REV], check=True)
    data = subprocess.check_output([*git, "show", f"{EVIDENCE_REV}:{filename}"])
    if hashlib.sha256(data).hexdigest() != FILES["evidence"][filename]["sha256"]:
        raise ValueError(f"Bad evaluation archive: {filename}")
    install(filename, data)
    return target


def install(dest, content):
    path = ARTIFACTS / dest
    if not path.resolve().is_relative_to(ARTIFACTS.resolve()):
        raise ValueError(f"Outside the project: {path}")
    if path.exists():
        if path.read_bytes() != content:
            raise FileExistsError(f"Local file differs: {dest}")
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as stream:
        stream.write(content)


def retrieve(kind, filename, info, local):
    if kind == "evidence":
        source = evidence_file(filename)
    elif local:
        source = (
            local
            / {"weights": "models", "qwen-weights": "qwen-models", "datasets": "dataset"}[kind]
            / filename
        )
    else:
        from huggingface_hub import hf_hub_download

        model = kind in ("weights", "qwen-weights")
        source = Path(
            hf_hub_download(
                repo_id=QWEN_MODELS if kind == "qwen-weights" else MODELS if model else DATA,
                filename=filename,
                repo_type="model" if model else "dataset",
                revision=QWEN_REVISION
                if kind == "qwen-weights"
                else "86d8ca0f0ea09bd2ed8c31fdebcc18ab6519a763"
                if model
                else "e4315dbdb28bd0b42e74d9b56e8b6ba36c0dafa0",
            )
        )
    if hashlib.sha256(source.read_bytes()).hexdigest() != info["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {filename}")
    if kind in ("weights", "qwen-weights"):
        install(info["path"], source.read_bytes())
    else:
        with zipfile.ZipFile(source) as archive:
            members = archive.namelist()
            if len(set(members)) != len(members) or len(members) != info.get("size", 1000):
                raise ValueError(f"Wrong episode count: {filename}")
            for name in members:
                if not re.fullmatch(r"runs/[A-Za-z0-9_]+/episodes/seed_[0-9]+\.json\.gz", name):
                    raise ValueError(f"Unexpected member: {name}")
                if kind == "datasets" and Path(name).parent.as_posix() != info["dir"]:
                    raise ValueError(name)
                install(name, archive.read(name))
    print("Verified", filename)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "group", choices=["all", "weights", "qwen-weights", "datasets", "gptoss", "qwen", "evidence"]
    )
    parser.add_argument(
        "--local",
        type=Path,
        help="Folder containing dataset/, models/ and qwen-models/ instead of Hub access",
    )
    args = parser.parse_args()
    for kind, entries in FILES.items():
        for filename, info in entries.items():
            if args.group in ("all", kind) or (kind == "datasets" and args.group == Path(filename).stem):
                retrieve(kind, filename, info, args.local)
