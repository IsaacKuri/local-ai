#!/usr/bin/env python3
"""engines/xe-serve/helpers/catalog.py — turn `xe-serve launcher`'s recipe list (GET /api/state)
into the CLI's model catalog format (engines/README.md "Model catalog").

Usage: catalog.py <state.json> <models-dir> <engine-version>   (prints JSON; run by `engine.sh catalog`)

xe-serve builds its recipes for the card it sees (VRAM, host RAM, disk), so the result is the list
this build supports on this machine. What the launcher does not say is filled in from xe-serve's
documentation [ref: xe-serve-quant-tiers]: which families take parallel requests and KV
quantization (Qwen4 MoE), and the smaller n-gram (PLE) table offered next to the INT8 one.
"""
import json
import re
import sys
import time

# The flags the setup turns into settings; the rest goes to EXTRA_ARGS.
DROP = {"--host", "--port", "--tp", "--tp-collective-dtype", "--devices", "--device", "--compact-threshold"}
DEFAULTS = {"--max-seq": "MAX_SEQ", "--kv-quant": "KV_QUANT", "--mtp-k": "MTP_K", "--max-concurrent": "MAX_CONCURRENT",
            "--prefill-layer-slice": "PREFILL_SLICE"}
ENV = {"--kv-dtype": "KV_DTYPE", "--dspark": "DSPARK", "--suffix-draft": "SUFFIX_DRAFT", "--dflash": "DFLASH",
       "--dflash-k": "DFLASH_K"}
FLAGS = {"--no-vision"}                      # switches without a value
# xe-serve's abilities per recipe family (helpers/engine.sh: only Qwen4 MoE batches requests).
# "vision" = the checkpoint carries a vision tower xe-serve runs: Qwen4 and Muse Glimmer have GPU
# vision encoders in 0.17 (src/qwen4_vision.*, src/muse_glimmer_vision.*); Gemma-4 is served text only
# (no Gemma vision encoder: images get HTTP 400), so are Inkling-2 and the rest. Recipes that pass
# --no-vision lose "vision". Checked live on 0.17.1 with GET /v1/capabilities [ref: m-xe-capabilities].
FAMILY = {
    "qwen4": {"caps": ["tools", "reasoning", "vision"], "features": ["parallel", "kv-quant"]},
    "muse_glimmer": {"caps": ["tools", "reasoning", "vision"], "features": []},
    "deepseek_v41": {"caps": ["tools", "reasoning"], "features": []},
    "glm5_next": {"caps": ["tools", "reasoning"], "features": []},
    "nemochonk": {"caps": ["tools", "reasoning"], "features": []},
    "qwen3_hybrid": {"caps": ["tools", "reasoning"], "features": []},
    "qwen38": {"caps": ["tools", "reasoning"], "features": []},      # name before 0.17
    "gemma4": {"caps": ["tools", "reasoning"], "features": [], "thinking": "off-by-default"},
    # Llama-3.1: xe-serve has no native tool calling for it (Tokenizer::supports_tool_calling needs a ChatML
    # template); the provider does tool calling through the prompt instead
    "llama": {"caps": [], "features": []},
    "llama31": {"caps": [], "features": []},                         # name before 0.17
}
# PLE table ladder (QUANTIZATION-TIERS.md section 3): the 4-bit table halves the host RAM
PLE_ALT = {"ngram_int8_row128.bin": ("lm4", "4-bit table (ngram_lm4_row128.bin) · 9.5 GiB RAM", "ngram_lm4_row128.bin", 9.54)}


def rel(path: str, models: str) -> str:
    return "{models}" + path[len(models):] if path.startswith(models) else path


def split_name(name: str) -> tuple[str, str]:
    m = re.match(r"^(.*?)\s+((?:EXL3|XeBit|NVFP4|MXFP8|INT4|INT8).*)$", name)
    return (m.group(1), m.group(2)) if m else (name, "")


def source(part: dict, models: str) -> dict:
    s = {"repo": part["repo"], "dest": part["target_subdir"], "include": part.get("include") or ["*"],
         "size_gib": part.get("size_gb", 0)}
    if part.get("revision"):
        s["revision"] = part["revision"]
    if part.get("exclude"):
        s["exclude"] = part["exclude"]
    return s


def entry(r: dict, models: str) -> dict:
    fam_info = FAMILY.get(r.get("family", ""), {"caps": [], "features": []})
    family, quant = split_name(r.get("name", r["id"]))
    label = next((p.get("label", "") for p in r.get("downloads", []) if p.get("id") == "model"), "")
    bits = re.search(r"(\d+(?:\.\d+)?)\s*bpw", label)
    if bits and not re.search(r"\d\.\d", quant):   # "EXL3" -> "EXL3 4.00 bpw": the size is in the part's label
        quant = f"{quant} {bits.group(1)} bpw".strip()
    env, defaults, extra = {}, {}, []
    args = list(r.get("serve_args", []))[1:]          # drop "serve"
    i = 0
    while i < len(args):
        a = args[i]
        v = args[i + 1] if i + 1 < len(args) and not args[i + 1].startswith("--") else None
        if a in FLAGS or v is None:
            if a not in DROP:
                extra.append(a)
            i += 1
            continue
        if a == "--model":
            env["MODEL_DIR"] = rel(v, models)
        elif a == "--ngram-table":
            d, f = v.rsplit("/", 1)
            env["PLE_DIR"], env["PLE_FILE"] = rel(d, models), f
        elif a in DEFAULTS:
            defaults[DEFAULTS[a]] = v
        elif a in ENV:
            env[ENV[a]] = rel(v, models)
        elif a not in DROP:
            extra += [a, rel(v, models)]
        i += 2
    if extra:
        env["EXTRA_ARGS"] = " ".join(extra)
    feats = list(fam_info["features"])
    caps = [c for c in fam_info["caps"] if not (c == "vision" and "--no-vision" in extra)]
    if "MTP_K" in defaults or r.get("defaults", {}).get("spec_mode") == "mtp":
        feats.append("mtp")
    parts = r.get("downloads", [])
    main = [p for p in parts if p.get("id") == "model"] or parts[:1]
    others = [p for p in parts if p not in main]
    options = []
    sources = [source(p, models) for p in main]
    for p in others:
        if p.get("id") == "ple" and env.get("PLE_FILE"):
            table = env["PLE_FILE"]
            ch = [{"id": "default", "label": f"{p.get('label', 'n-gram table')} · {p.get('size_gb', 0):.1f} GiB RAM",
                   "sources": [source(p, models)], "env": {"PLE_FILE": table}, "host_gib": p.get("size_gb", 0),
                   "default": True}]
            if table in PLE_ALT:
                cid, label, f, gib = PLE_ALT[table]
                alt = source(p, models)
                alt["include"] = [f if x == table else x for x in alt["include"]]
                alt["size_gib"] = gib
                ch.append({"id": cid, "label": label, "sources": [alt], "env": {"PLE_FILE": f}, "host_gib": gib})
            options.append({"id": "table", "label": "N-gram (PLE) table in host RAM", "choices": ch,
                            "help": "Qwen4's per-layer n-gram embeddings live in host RAM, not VRAM."})
        else:
            sources.append(source(p, models))
    desc = " · ".join(x for x in (r.get("subtitle", ""), r.get("speed_hint", ""), r.get("fit_note", "")) if x)
    return {"id": r["id"], "name": f"{family} · {quant}" if quant else family, "family": family, "quant": quant,
            "format": "exl3" if "EXL3" in quant else "safetensors", "description": desc,
            "badge": r.get("badge", ""), "capabilities": caps, "features": feats,
            **({"thinking": fam_info["thinking"]} if fam_info.get("thinking") else {}),
            "sources": sources, "env": env, "defaults": defaults,
            "fit": {"vram_gib": r.get("vram_gb", 0), "at_context": int(defaults.get("MAX_SEQ", 0) or 0),
                    "host_gib": r.get("ram_gb", 0), "file_gib": sum(p.get("size_gb", 0) for p in main)},
            "options": options, "notes": r.get("notes", []) + ([r["provenance"]] if r.get("provenance") else []),
            "fits_here": bool(r.get("fits")), "recommended_here": bool(r.get("recommended"))}


def main() -> None:
    state_file, models, version = sys.argv[1], sys.argv[2].rstrip("/"), sys.argv[3]
    st = json.load(open(state_file))
    hw = st.get("hardware", {})
    out = {"format": 1, "engine": "xe-serve", "engine_version": st.get("version") or version,
           "generated": time.strftime("%Y-%m-%d"), "generated_on": hw.get("card_label", ""),
           "source": "xe-serve launcher recipe catalog (GET /api/state)",
           # recipes without a published download can't be set up (the launcher lists them as plans)
           "models": [entry(r, models) for r in st.get("recipes", []) if r.get("downloads")]}
    json.dump(out, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
