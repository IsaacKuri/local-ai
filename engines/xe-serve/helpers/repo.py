#!/usr/bin/env python3
"""repo.py REPO REVISION ENGINE_SRC — what xe-serve can run from a Hugging Face repository, as JSON on stdout
(engines/README.md "Repositories"; run by `engine.sh repo`). Reads small files and headers, never weights.

  a checkpoint in a format xe-serve loads (EXL3 mul1, XeBit, ...)  -> judged by the build's own checker
  a LoRA for Qwen4-35B-A3B (GGUF adapter or PEFT)                  -> runs on the XeBit4.3 weights (lora.py)
  16-bit weights of a model exl3.py converts (CONVERTS)            -> converted here, after the download
  a GGUF repository with a LoRA for such a model                   -> its original with the LoRA, converted here
  only GGUF weights, another model                                 -> an error that says what to do instead
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import struct
import sys
import tomllib
import urllib.error
import urllib.parse
from pathlib import Path

from catalog import FAMILY, PLE_ALT
from lora import Unsupported, check_gguf, check_peft, dense_name, fetch, gguf_header, vision_bits

HF = "https://huggingface.co"
GIB = 2**30
MIN_WEIGHTS = 50 << 20
QWEN4 = Path(__file__).resolve().parent.parent / "models" / "qwen4-35b-a3b-xebit4.3.toml"      # what LoRAs run on
TABLE = {"repo": "SergiioB/Qwen4-35B-A3B-PLE", "dest": "Qwen4-35B-A3B-PLE", "file": "ngram_int8_row128.bin", "gib": 19.37}
# Drafts for Qwen4 EXL3 weights: with the drafter inside those checkpoints xe-serve 0.19.0 stops at the first request
# [ref: m-xe-lora]. Its own catalog uses this file for them too.
DRAFTER = {"file": "qwen4_mtp_1207_xebit4.safetensors", "gib": 0.43}
# config.json model_type -> (family in catalog.py, quantizations the engine loads for it)
TYPES = {
    "qwen4_moe": ("qwen4", {"exl3", "hf_int4_g16"}),
    "gemma4": ("gemma4", {"exl3", "hf_int4_g16"}), "gemma4_unified": ("gemma4", {"exl3", "hf_int4_g16"}),
    "muse_glimmer": ("muse_glimmer", {"exl3", "fractional_q4"}),
    "qwen3_5": ("qwen3_hybrid", {"exl3", "hf_int4_g16"}),
}
# Models exl3.py was tried with, start to finish. Others would need a look at their layers first.
CONVERTS = {"muse_glimmer"}
# Meta's drafter for Muse Glimmer 1.5 30B, as this manifest sets it up, and the (width, layers) of the model it belongs to
MUSE, MUSE_SHAPE = QWEN4.with_name("muse-glimmer-15-30b-int4.toml"), (6656, 52)
HOURS = 3
BITS = (4, 5, 3)                                 # offered sizes, the usual one first
DOCS = {"readme.md", "license", "license.md", "notice", ".gitattributes"}


def api(path: str):
    return json.loads(fetch(f"{HF}/api/models/{path}"))


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9._]+", "-", text.lower()).strip("-")


def table_choices(own: dict | None = None) -> dict:
    """The n-gram table in host RAM: the original one (shared by all Qwen4 models), its 4-bit form, or the repo's own."""
    def shared(cid: str, label: str, file: str, gib: float) -> dict:
        return {"id": cid, "label": label, "host_gib": gib, "env": {"PLE_DIR": "{models}/" + TABLE["dest"], "PLE_FILE": file},
                "sources": [{"repo": TABLE["repo"], "dest": TABLE["dest"], "include": [file], "size_gib": gib}]}
    out = [{**shared("default", f"Original table, INT8 · {TABLE['gib']:.1f} GiB RAM", TABLE["file"], TABLE["gib"]), "default": True},
           shared(*PLE_ALT[TABLE["file"]])]
    if own:
        out.append(own)
    return {"id": "table", "label": "N-gram (PLE) table in host RAM", "choices": out,
            "help": "Qwen4's n-gram embeddings live in host RAM. All Qwen4 models can share the original table; take the "
                    "repository's own if its author changed it."}


class Repo:
    def __init__(self, repo: str, revision: str) -> None:
        self.id, self.rev = repo, revision
        self.short = repo.split("/")[1]
        self.title = re.sub(r"[-_](UD[-_])?(GGUF|LoRA|EXL3|XeBit)([-_.].*|\d.*)?$", "", self.short, flags=re.I)
        rev = urllib.parse.quote(revision, safe="")
        self.files = {f["path"]: int(f.get("size", 0) or 0) for f in api(f"{repo}/tree/{rev}?recursive=1") if f.get("type") == "file"}
        card = api(repo).get("cardData") or {}
        base = card.get("base_model")
        self.base = str((base[0] if isinstance(base, list) and base else base) or "")
        self.license = str(card.get("license") or "")
        self.dest = os.environ.get("IK_REPO_DEST") or self.short + ("" if revision == "main" else "-" + revision.replace("/", "-"))

    def read(self, name: str, last: int | None = None) -> bytes:
        url = f"{HF}/{self.id}/resolve/{urllib.parse.quote(self.rev, safe='')}/{urllib.parse.quote(name)}"
        return fetch(url) if last is None else fetch(url, 0, last)

    def source(self, include: list[str], size: int) -> dict:
        s = {"repo": self.id, "dest": self.dest, "include": include, "size_gib": round(size / GIB, 3)}
        return s if self.rev == "main" else {**s, "revision": self.rev}

    def entry(self, name: str, quant: str, **kw) -> dict:
        return {"id": slug(f"{self.title}-{quant}"), "name": f"{name} · {quant}", "family": name, "quant": quant,
                "publisher": self.id.split("/")[0], "license": self.license, **kw}

    # ------------------------------------------------------------- LoRAs --
    def loras(self) -> list[dict]:
        out, why = [], []
        found = [f for f in self.files if re.search(r"lora|adapter", f, re.I) and f.endswith(".gguf")]
        if "adapter_config.json" in self.files and "adapter_model.safetensors" in self.files:
            found.append("adapter_model.safetensors")
        # several LoRAs are told apart by their folder; those that share one, by their file name
        folders = [f.rpartition("/")[0] for f in found]
        names = [d if d and folders.count(d) == 1 else f.rsplit(".", 1)[0] for f, d in zip(found, folders)]
        for f, name in zip(found, names):
            try:
                if f.endswith(".gguf"):
                    meta, tensors, _ = gguf_header(self.read(f, min(self.files[f], 4 << 20) - 1))
                    check_gguf(meta, tensors)
                else:
                    n = struct.unpack("<Q", self.read(f, 7))[0]
                    head = json.loads(self.read(f, 7 + n)[8:])
                    check_peft(json.loads(self.read("adapter_config.json")), [k for k in head if k != "__metadata__"])
                out.append(self.lora_entry(f, slug(name) if len(found) > 1 else ""))
            except (Unsupported, struct.error) as exc:
                why.append(f"{f}: {exc}")
        if why and not out:
            raise Unsupported("; ".join(why))
        return out

    def lora_entry(self, file: str, which: str) -> dict:
        """`which` tells the LoRAs of one repository apart; "" when it has a single one."""
        base = tomllib.loads(QWEN4.read_text())
        m, fit = base["model"], base["fit"]
        peft = not file.endswith(".gguf")
        done = f"xe-serve-{slug(file.rsplit('.', 1)[0])}"
        folder = "{models}/" + self.dest
        e = self.entry(self.title, f"{m['quant']}+LoRA" + (f"-{which}" if which else ""), format=m["format"], params=m["params"])
        size = self.files[file]
        e.update(
            description=f"{m['family']} {m['quant']} with the LoRA from {self.id}. "
                        "Same weights on disk as the original model; the LoRA is converted once after the download.",
            capabilities=[*m["capabilities"], "vision"], features=[*m["features"], "lora"],
            sources=[{**base["source"][0], "size_gib": fit["file_gib"]},
                     self.source([file, *(["adapter_config.json"] if peft else []), f"{done}/*"], size)],
            env={"MODEL_DIR": base["env"]["MODEL_DIR"], "LORA": folder if peft else f"{folder}/{file}", "LORA_DIR": f"{folder}/{done}"},
            defaults=base.get("defaults", {}), options=[table_choices()],
            # its measured VRAM; the setup adds 0.75 GiB to unmeasured models
            fit={"file_gib": round(fit["gpu_gib"] - 0.75, 2), "max_context": fit["max_context"]},
            notes=["made for the original Qwen4-35B-A3B; replies are a little slower than without the LoRA [ref: m-xe-lora]"])
        if any(f.endswith(".gguf") and f not in (file,) and "mmproj" not in f and s > GIB for f, s in self.files.items()):
            e["notes"].insert(0, "xe-serve can't read the repository's GGUF weights; this applies its LoRA to the original model instead")
        return e

    # ------------------------------------------------------- conversions --
    def tensors(self) -> dict[str, list[int]]:
        """name -> shape of every weight, from the headers of the safetensors files."""
        out = {}
        for f in (f for f in self.files if f.endswith(".safetensors") and "/" not in f):
            n = struct.unpack("<Q", self.read(f, 7))[0]
            out |= {k: v["shape"] for k, v in json.loads(self.read(f, 7 + n)[8:]).items() if k != "__metadata__"}
        return out

    def convertible(self) -> bool:
        if "config.json" not in self.files or not any(f.endswith(".safetensors") for f in self.files):
            return False
        cfg = json.loads(self.read("config.json"))
        return cfg.get("model_type") in CONVERTS and not cfg.get("quantization_config") and "quantization_config.json" not in self.files

    def conversions(self, edited: Repo | None = None, lora: str = "") -> list[dict]:
        """This 16-bit model as EXL3 made on this machine; with `lora`, a file of `edited`, added to it first."""
        me = edited or self
        cfg = json.loads(self.read("config.json"))
        kind, text = cfg["model_type"], cfg.get("text_config", {})
        keep = head = layers = 0
        for name, shape in self.tensors().items():
            size = 2 * math.prod(shape)
            if bits := vision_bits(name, shape):             # each group of 32 has a 2-byte scale; 4 bits also an offset
                keep += math.prod(shape) * (17 / 16 if bits == 8 else 5 / 8)
            elif "vision" in name or "embed_tokens" in name or len(shape) != 2:
                keep += size
            elif name.startswith("lm_head"):
                head += size
            else:
                layers += size
        weights = [f for f in self.files if f.lower() not in DOCS and "/" not in f and not f.startswith(".")]
        size = sum(self.files[f] for f in weights)
        sources = [{**self.source(weights, size), "dest": self.short, "temporary": True}]
        env = {"CONVERT_FROM": "{models}/" + self.short}
        notes = [f"made on this machine from the 16-bit original: about {HOURS} hours on an Arc Pro B60 with nothing else on the GPU; you can stop and resume"]
        if lora:
            sources.append({**me.source([lora], me.files[lora]), "temporary": True})
            env["CONVERT_LORA"] = "{models}/" + f"{me.dest}/{lora}"
            q8 = next((f for f in me.files if re.search(r"Q8_0\.gguf$", f, re.I) and not re.search("mmproj|dflash|mtp", f, re.I)), "")
            if q8:
                env["CONVERT_STRENGTH_FROM"] = f"{HF}/{me.id}/resolve/{urllib.parse.quote(me.rev, safe='')}/{urllib.parse.quote(q8)}"
            notes.insert(0, "xe-serve can't read the repository's GGUF weights; this applies its LoRA to the original model and converts that")
        drafter = 0.0
        if (text.get("hidden_size"), text.get("num_hidden_layers")) == MUSE_SHAPE:
            muse = tomllib.loads(MUSE.read_text())
            sources.append(muse["source"][1])
            env |= {k: muse["env"][k] for k in ("DFLASH", "DFLASH_K")}
            drafter = muse["source"][1]["size_gib"]
        info = FAMILY[TYPES[kind][0]]
        out = []
        for bits in BITS:
            made = (keep + head * 6 / 16 + layers * bits / 16) * 1.004
            folder = f"{me.title}-EXL3-{bits}bpw"
            out.append(me.entry(me.title, f"EXL3 {bits} bpw", format="exl3",
                description=f"{me.id}, converted on this machine to EXL3 with {bits} bits per weight.",
                capabilities=info["caps"], features=info["features"], sources=sources,
                env={"MODEL_DIR": "{models}/" + folder, "CONVERT_BITS": str(bits), **env}, defaults={}, options=[],
                fit={"file_gib": round(made / GIB + drafter, 2)}, notes=notes,
                convert={"to": folder, "note": f"Converting takes about {HOURS} hours on an Arc Pro B60 and needs the whole GPU."}))
        return out

    def edited_original(self) -> list[dict]:
        """A GGUF repository with a LoRA: its original model with that LoRA, if exl3.py can convert it."""
        loras = [f for f in self.files if f.endswith(".gguf") and re.search(r"lora|adapter", f, re.I)]
        if not loras or not re.fullmatch(r"[\w.-]+/[\w.-]+", self.base):
            return []
        try:
            base = Repo(self.base, "main")
        except urllib.error.HTTPError:
            return []
        if not base.convertible():
            return []
        for f in loras:
            _, tensors, _ = gguf_header(self.read(f, min(self.files[f], 4 << 20) - 1))
            if odd := next((t for t in tensors if not dense_name(t.rsplit(".lora_", 1)[0])), None):
                raise Unsupported(f"{f} changes {odd}, which the conversion can't add to the original model")
        return [e for f in loras[:1] for e in base.conversions(self, f)]

    # ------------------------------------------------------- checkpoints --
    def checkpoint(self, checker) -> dict | None:
        weights = {f: s for f, s in self.files.items() if f.endswith(".safetensors") and "/" not in f
                   and f not in ("ngram_embedding.safetensors", "adapter_model.safetensors")}
        if "config.json" not in self.files or sum(weights.values()) < MIN_WEIGHTS:
            return None
        cfg = json.loads(self.read("config.json"))
        kind = str(cfg.get("model_type", ""))
        if kind not in TYPES:
            raise Unsupported(f"its architecture ({kind or 'unknown'}) can't be set up from a repository. For xe-serve's other "
                              "model families, see its own list")
        fam, methods = TYPES[kind]
        r = checker.inspect_target(self.id, revision=self.rev)
        q, stats = r["quant"], r["weight_stats"]
        method = q.get("quant_method") or (cfg.get("quantization_config") or {}).get("quant_method")
        if not method:
            raise Unsupported("it holds unquantized weights, which xe-serve doesn't load. Look for an EXL3 version of it")
        if method not in methods:
            raise Unsupported(f"its quantization ({method}) isn't one xe-serve loads for this model ({', '.join(sorted(methods))})")
        problems = list(r["compatibility"]["errors"])
        if method == "exl3" and not stats.get("mul1_entries"):
            problems.append("no EXL3 'mul1' weights found in it")
        if problems:
            raise Unsupported("; ".join(problems))
        tier = (cfg.get("quantization_config") or {}).get("tier")
        quant = f"EXL3 {float(q['bits']):g} bpw" if method == "exl3" and q.get("bits") else tier or "INT4"
        info = FAMILY[fam]
        mtp, table = bool(stats.get("has_mtp")), "ngram_embedding.safetensors"
        keep = [f for f in self.files if f != table and f.lower() not in DOCS and "/" not in f]
        size = sum(self.files[f] for f in keep)
        caps = [c for c in info["caps"] if c != "vision" or stats.get("has_vision") or "qwen4_vision.safetensors" in self.files]
        e = self.entry(self.title, quant, format="exl3" if method == "exl3" else "safetensors",
                       description=f"{self.id}, {size / GIB:.1f} GiB.", capabilities=caps,
                       features=info["features"] + (["mtp"] if mtp and fam == "qwen4" else []),
                       sources=[self.source(keep, size)], env={"MODEL_DIR": "{models}/" + self.dest}, defaults={}, options=[],
                       fit={"file_gib": round(sum(weights.values()) / GIB, 2)},
                       notes=["xe-serve's checker accepts its format; it hasn't been run here yet"])
        if info.get("thinking"):
            e["thinking"] = info["thinking"]
        if fam == "qwen4":
            own = None
            if table in self.files and (r.get("ngram_status") or {}).get("native_supported"):
                gib = self.files[table] / GIB
                own = {"id": "own", "label": f"This repository's table · {gib:.1f} GiB RAM", "host_gib": round(gib, 2),
                       "sources": [self.source([table], self.files[table])], "env": {"PLE_DIR": "{models}/" + self.dest, "PLE_FILE": table}}
            e["options"] = [table_choices(own)]
            e["defaults"] = {"KV_QUANT": "int8", **({"MTP_K": "2"} if mtp else {})}
            if not mtp:
                e["env"]["MTP_K"] = "0"                 # nothing to draft with
            elif method == "exl3":
                e["env"]["EXTRA_ARGS"] = f"--mtp-weights {{models}}/{TABLE['dest']}/{DRAFTER['file']}"
                e["sources"].append({"repo": TABLE["repo"], "dest": TABLE["dest"], "include": [DRAFTER["file"]], "size_gib": DRAFTER["gib"]})
        elif kind == "gemma4_unified" and method == "exl3":
            e["env"]["KV_DTYPE"] = "bf16-shared"
            e["notes"] = ["may not run: xe-serve 0.19.0 stopped with a GPU error after the first replies of the 4-bit version "
                          "on an Arc Pro B60 [ref: m-xe-lora]"]
        return e

    def branches(self) -> list[dict]:
        """EXL3 repositories often keep every size on a branch of its own."""
        out = []
        for b in api(f"{self.id}/refs").get("branches", []):
            if b["name"] != self.rev:
                tree = api(f"{self.id}/tree/{urllib.parse.quote(b['name'], safe='')}?recursive=1")
                size = sum(int(f.get("size", 0) or 0) for f in tree if f["path"].endswith(".safetensors"))
                if size > MIN_WEIGHTS:
                    out.append({"name": b["name"], "size_gib": round(size / GIB, 1)})
        return out


def look(repo: str, revision: str, src: Path) -> dict:
    path = src / "tools" / "xe_check_hf_quant.py"
    if not path.is_file():
        raise Unsupported("install xe-serve first: its build decides which checkpoints it can run")
    spec = importlib.util.spec_from_file_location("xe_check_hf_quant", path)
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    r = Repo(repo, revision)
    if made := r.conversions() if r.convertible() else r.edited_original():
        return {"models": made}
    found, why = [], []
    for look_for in (lambda: [r.checkpoint(checker)], r.loras):         # one may run although the other doesn't
        try:
            found += [e for e in look_for() if e]
        except Unsupported as exc:
            why.append(str(exc))
    if found:
        return {"models": found}
    if why:
        raise Unsupported("; ".join(why))
    if any(f.endswith(".gguf") for f in r.files):
        raise Unsupported("it holds GGUF files, which xe-serve can't read. Run it with llama.cpp, or look for an EXL3 version of it")
    if revision == "main" and (b := r.branches()):
        return {"branches": b}
    raise Unsupported("it holds no model weights")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    try:
        print(json.dumps(look(sys.argv[1], sys.argv[2], Path(sys.argv[3]))))
    except urllib.error.HTTPError as exc:
        print(json.dumps({"error": "not found on Hugging Face (or private)" if exc.code in (401, 404) else f"Hugging Face: {exc}"}))
    except (Unsupported, OSError, RuntimeError, ValueError, KeyError) as exc:
        print(json.dumps({"error": str(exc) or type(exc).__name__}))
