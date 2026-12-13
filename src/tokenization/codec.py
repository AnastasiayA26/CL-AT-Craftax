"""BPE for GPT-2 and UTF-8 bytes for the two adaptive models."""

from pathlib import Path

VOCABULARIES = {
    "data": Path(__file__).with_name("qwen.json"),
    "data_g_all": Path(__file__).with_name("gptoss.json"),
}


def resolve_vocabulary(path):
    """Relocate vocabulary paths embedded in the original GPU checkpoints."""
    path = Path(path)
    if path.name == "bpe2048.json" and path.parent.name in VOCABULARIES:
        return VOCABULARIES[path.parent.name]
    return path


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
        return (
            self.tok.decode(ids) if self.kind == "bpe" else bytes(ids).decode("utf-8", errors="replace")
        )

    def pair(self, inp, target=None):
        """Return (prompt_ids, target_ids). target_ids end with EOS."""
        p = self.encode(inp + "\n")
        if target is None:
            return p, None
        return p, self.encode(target) + [self.eos]
