"""Engram hash constants for xe-serve, computed like DeepSeek's inference/engram.py (same results as xe-serve's
tools/dsv41_engram_meta.py, without PyTorch). Usage: engram_meta.py MODEL_DIR ENGRAM_DIR"""
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np
from tokenizers import Regex, Tokenizer, normalizers

SPACE = "\ue000"        # keeps a token that is one space apart from the empty string


def token_map(tok: Tokenizer) -> tuple[list[int], int]:
    """Tokens that read alike (case, accents, spaces) share an id."""
    norm = normalizers.Sequence([
        normalizers.NFKC(), normalizers.NFD(), normalizers.StripAccents(), normalizers.Lowercase(),
        normalizers.Replace(Regex(r"[ \t\r\n]+"), " "), normalizers.Replace(Regex(r"^ $"), SPACE),
        normalizers.Strip(), normalizers.Replace(SPACE, " ")])
    ids: dict[str, int] = {}
    out = []
    for i in range(tok.get_vocab_size(with_added_tokens=True)):
        text = tok.decode([i], skip_special_tokens=False)
        key = tok.id_to_token(i) if "\ufffd" in text else norm.normalize_str(text) or text
        out.append(ids.setdefault(key, len(ids)))
    return out, len(ids)


def is_prime(n: int) -> bool:
    return n > 1 and all(n % d for d in range(2, int(n ** 0.5) + 1))


def main() -> None:
    model, engram = Path(sys.argv[1]), Path(sys.argv[2])
    cfg = json.loads((engram / "config.json").read_text())
    c = cfg.get("text_config", cfg)
    layers, ngram, heads = c["engram_layer_ids"], c["engram_max_ngram_size"], c["engram_n_heads"]
    tmap, size = token_map(Tokenizer.from_file(str(model / "tokenizer.json")))
    if size != c["engram_compressed_vocab_size"]:
        sys.exit(f"the tokenizer gives {size} compressed ids, the model expects {c['engram_compressed_vocab_size']}: "
                 "model and Engram table don't belong together")
    primes, seen = [], set()
    for _ in layers:
        for _ in range(ngram - 1):
            n = c["engram_vocab_size"] - 1
            for _ in range(heads):
                n += 1
                while n in seen or not is_prime(n):
                    n += 1
                seen.add(n)
                primes.append(n)
    p = np.array(primes, np.int64).reshape(len(layers), ngram - 1, heads)
    flat = p.reshape(len(layers), -1)
    offsets = np.cumsum(flat, axis=1) - flat
    for end, rows in zip((offsets + flat).max(axis=1), c["engram_num_embeddings"], strict=True):
        if end > rows:
            sys.exit(f"bucket ranges end at {end}, the table has {rows} rows")
    bound = max(1, (np.iinfo(np.int64).max // size) // 2)
    mult = np.stack([np.random.default_rng(10007 * x).integers(0, bound, size=(ngram,), dtype=np.int64) * 2 + 1 for x in layers])
    pad = tmap[c.get("engram_pad_token_id", 2)]
    tensors = {"engram.token_map": np.array(tmap + [pad] * (c["vocab_size"] - len(tmap)), np.int32),
               "engram.hash_multipliers": mult, "engram.hash_primes": p, "engram.hash_offsets": offsets,
               "engram.pad_id": np.array([pad], np.int32)}
    head, data = {}, b""
    for name, a in sorted(tensors.items(), key=lambda x: -x[1].itemsize):      # 8-byte values first: aligned
        raw = a.tobytes()
        head[name] = {"dtype": {4: "I32", 8: "I64"}[a.itemsize], "shape": list(a.shape), "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    h = json.dumps(head).encode()
    h += b" " * (-len(h) % 8)
    tmp = model / "engram_meta.tmp"
    tmp.write_bytes(struct.pack("<Q", len(h)) + h + data)
    os.replace(tmp, model / "engram_meta.safetensors")
    print(f"engram_meta.safetensors: {len(tmap)} tokens, {size} compressed")


if __name__ == "__main__":
    main()
