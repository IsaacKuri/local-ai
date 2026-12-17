#!/usr/bin/env python3
"""Verify local xe-serve model files against Hugging Face (size + LFS sha256)."""
import hashlib, json, os, sys, urllib.request
# Same defaults / env overrides as engine.sh (models root: MODELS_DIR, else ~/models)
models_root = os.path.expanduser(os.environ.get("MODELS_DIR", "~/models"))
tier = os.environ.get("TIER", "XeBit4.3")
model_dir = os.environ.get("MODEL_DIR", os.path.join(models_root, f"Qwen4-35B-A3B-{tier}"))
ple_dir = os.environ.get("PLE_DIR", os.path.join(models_root, "Qwen4-35B-A3B-PLE"))
ple_file = os.environ.get("PLE_FILE", "ngram_int8_row128.bin")
checks = [(f"SergiioB/Qwen4-35B-A3B-{tier}", model_dir, None),
          ("SergiioB/Qwen4-35B-A3B-PLE", ple_dir, {ple_file})]
do_hash = "--sha" in sys.argv
bad = 0
for repo, d, only in checks:
    tree = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/tree/main?recursive=1"))
    for f in tree:
        if f["type"] != "file" or f["path"].startswith(".") or (only and f["path"] not in only):
            continue
        p = os.path.join(d, f["path"]); exp = f.get("size", 0)
        sha = (f.get("lfs") or {}).get("oid")
        if not os.path.exists(p):
            print(f"MISSING  {repo}/{f['path']}"); bad += 1; continue
        got = os.path.getsize(p)
        status = "OK" if got == exp else "SIZE-MISMATCH"
        if status == "OK" and do_hash and sha:
            h = hashlib.sha256()
            with open(p, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 24), b""): h.update(chunk)
            status = "OK+sha256" if h.hexdigest() == sha else "SHA-MISMATCH"
        if not status.startswith("OK"): bad += 1
        print(f"{status:13s} {got/2**30:7.2f} / {exp/2**30:7.2f} GiB  {repo.split('/')[1]}/{f['path']}")
print("ALL GOOD" if bad == 0 else f"{bad} PROBLEM(S)")
sys.exit(1 if bad else 0)
