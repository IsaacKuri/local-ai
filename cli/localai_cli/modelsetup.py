"""Guided model setup, shared by the UI (setup_ui.py) and the agent CLI (setup_cli.py).

  1. engine     engine.toml [setup] models: "catalog" (only what the build lists: catalog.py),
                "gguf" (any GGUF on Hugging Face: hf.py) or "manifests" (curated ones only);
                repos = true: the engine's helper also reads Hugging Face repositories
  2. model      a candidate per quantization, with its fit on the selected GPU (recommend.evaluate)
  3. options    companion files: n-gram/engram tables, vision projector, MTP drafter
  4. add        writes ~/.config/ik-local-ai/models/<engine>/<id>.toml (same format as curated ones)
  5. download   models.download (resumable, size-checked)
  6. preset     engine.toml [[setup.param]] with safe defaults for this machine, written to
                ~/.config/ik-local-ai/profiles/<engine>/<card>.toml

Nothing here knows an engine or a model: everything comes from engine.toml, the catalog, the
GGUF metadata or the model's config.json. Steps for people and agents: docs/MODEL-SETUP.md.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

from . import __version__, activity, hf, modelinfo
from . import catalog as cat
from . import recommend as rec
from .config import (write_atomic, CACHE_DIR, USER_CARDS_DIR, USER_MODELS_DIR, Context, Engine, ModelFit, ModelManifest, ModelSource,
                     Preset, QuantFit, SetupParam, _name_preset, load_cards, slug)
from .describe import Facts, facts
from .platforms import HOST

SAFE_MAX_CONTEXT = 131_072      # a safe default never plans more than this (bigger is a choice, not a default)
MIN_CONTEXT = 4096


# ================================================================== model ==
@dataclass
class Choice:
    """One way to fill an option: a table size, a projector precision, or none."""
    id: str
    label: str
    sources: list[ModelSource] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    file_gib: float = 0                   # on the GPU
    host_gib: float = 0                   # in host RAM
    feature: str = ""                     # turns on a model feature (vision, mtp)
    default: bool = False


@dataclass
class OptionGroup:
    id: str                               # table | vision | mtp | ...
    label: str
    choices: list[Choice]
    help: str = ""

    def default(self) -> Choice:
        return next((c for c in self.choices if c.default), self.choices[0])


@dataclass
class Candidate:
    """A model the setup can add: one quantization, plus its options."""
    engine: str
    id: str                               # manifest id it gets
    name: str
    family: str
    quant: str
    origin: str                           # curated | added | catalog | huggingface
    description: str = ""
    params: str = ""
    format: str = ""
    publisher: str = ""
    license: str = ""
    badge: str = ""
    sources: list[ModelSource] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    defaults: dict[str, str] = field(default_factory=dict)
    capabilities: list[str] = field(default_factory=list)
    features: list[str] = field(default_factory=list)
    thinking: str = ""                    # "always" | "off-by-default" | "" (manifest `thinking`)
    file_gib: float = 0
    host_gib: float = 0
    fit: ModelFit | None = None
    options: list[OptionGroup] = field(default_factory=list)
    manifest: ModelManifest | None = None   # curated/added: already a manifest
    notes: list[str] = field(default_factory=list)
    engine_fit: bool | None = None        # catalog: the engine's own verdict for this machine
    made: str = ""                        # the folder the engine makes the model in ([convert] in the manifest)
    made_note: str = ""
    repaired: bool = False                # check_sources picked a branch the listing didn't name

    @property
    def size_gib(self) -> float:
        return self.file_gib + self.host_gib


def resolve(c: Candidate, picks: dict[str, str] | None = None) -> tuple[list[ModelSource], dict[str, str], float, float, list[str]]:
    """Sources, env, GPU GiB, host GiB and features with the picked options (default where not picked)."""
    picks = picks or {}
    sources, env, gpu, host, feats = list(c.sources), dict(c.env), c.file_gib, c.host_gib, list(c.features)
    for g in c.options:
        ch = next((x for x in g.choices if x.id == picks.get(g.id)), g.default())
        sources += ch.sources
        env.update(ch.env)
        gpu += ch.file_gib
        host += ch.host_gib
        if ch.feature and ch.feature not in feats:
            feats.append(ch.feature)
    merged: dict[tuple[str, str, str], ModelSource] = {}
    for s in sources:                     # one source per repo+folder+revision, includes merged
        k = (s.repo, s.dest, s.revision)
        if k in merged:
            merged[k].include = list(dict.fromkeys(merged[k].include + s.include))
            merged[k].size_gib = 0 if not (merged[k].size_gib and s.size_gib) else merged[k].size_gib + s.size_gib
        else:
            merged[k] = replace(s, include=list(s.include), exclude=list(s.exclude))
    return list(merged.values()), env, gpu, host, feats


def evaluate(ctx: Context, eng: Engine, c: Candidate, picks: dict[str, str] | None = None) -> rec.QuantResult | None:
    """Fit on the selected GPU with these options (None without a GPU or memory data)."""
    if not ctx.gpu or not c.fit:
        return None
    _, _, gpu, host, _ = resolve(c, picks)
    fd = c.fit
    if c.manifest and c.manifest.fit and c.manifest.fit.gpu_gib:      # measured: keep its overhead
        gpu = c.manifest.fit.file_gib or gpu
    ram = rec.system_info(ctx).ram_gib
    r = rec.evaluate(QuantFit(c.quant, gpu, host, model_id=c.manifest.id if c.manifest else ""), fd, eng,
                     ctx.gpu, ram, measured=bool(c.manifest and c.manifest.fit and c.manifest.fit.gpu_gib))
    if c.engine_fit and r.fit == rec.NONE:        # the engine plans it (host-RAM experts etc.) where we can't
        r = rec.QuantResult(r.quant, r.gpu, rec.PARTIAL, min(r.vram_gib, ctx.gpu.vram_gib * rec.COMFORT), r.host_gib,
                            fd.max_context or 0, True, f"{eng.name} plans it for this machine itself: {r.note}")
    return r


def base_gib(c: Candidate, picks: dict[str, str] | None = None) -> float:
    """VRAM before any context: weights (+ GPU-side options) and overhead."""
    _, _, gpu, _, _ = resolve(c, picks)
    if c.manifest and c.manifest.fit and c.manifest.fit.gpu_gib:
        return c.manifest.fit.gpu_gib
    return gpu + (c.fit.overhead_est if c.fit else 0.75)


# ------------------------------------------------------------ candidates --
def from_manifest(eng: Engine, m: ModelManifest) -> Candidate:
    fd = m.fit
    return Candidate(engine=eng.id, id=m.id, name=m.name, family=m.base_model, quant=m.quant or m.id,
                     origin="added" if m.origin == "user" else "curated", description=m.description,
                     params=m.params, format=m.format, publisher=m.publisher, license=m.license,
                     sources=m.sources, env=m.env_raw, defaults=m.defaults, capabilities=m.capabilities,
                     features=m.features + (["vision"] if m.can_see else []), thinking=m.thinking,
                     made=m.made, made_note=m.made_note,
                     file_gib=fd.file_gib if fd else m.size_gib, host_gib=fd.host_gib if fd else 0, fit=fd, manifest=m)


def _sources(items: list[dict]) -> list[ModelSource]:
    return [ModelSource(str(s["repo"]), str(s.get("dest") or s["repo"].split("/")[-1]),
                        [str(x) for x in s.get("include") or ["*"]], str(s.get("revision", "")),
                        [str(x) for x in s.get("exclude", [])], float(s.get("size_gib", 0) or 0),
                        bool(s.get("temporary", False))) for s in items]


def _arch_cached(key: str, fetch) -> modelinfo.ArchInfo | None:
    p = CACHE_DIR / "modelinfo2" / f"{re.sub(r'[^A-Za-z0-9._-]+', '_', key)[:180]}.json"   # 2: + vocab, hidden
    if p.is_file():
        try:
            return modelinfo.ArchInfo(**json.loads(p.read_text()))
        except (ValueError, TypeError):
            pass
    try:
        info = fetch()
    except Exception:                     # no network, gated repo, not a transformers model
        return None
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(info.__dict__))
    return info


def _fit(eng: Engine, info: modelinfo.ArchInfo | None, file_gib: float, host_gib: float, uses: list[str],
         known_vram: float = 0, at_context: int = 0, max_context: int = 0) -> ModelFit:
    kv = info.kv_kib_per_token(eng.kv_bytes) if info else 0
    overhead = 0.75 + (info.window_gib(eng.kv_bytes) if info else 0)
    fd = ModelFit(file_gib=round(file_gib, 2), host_gib=round(host_gib, 2), kv_kib_per_token=round(kv, 2),
                  max_context=max_context or (info.context if info else 0), layers=info.layers if info and info.experts else 0,
                  offload_share=0.9, uses=uses, overhead_est=round(overhead, 2),
                  read_gib=round(file_gib, 2) if info and not info.experts else 0)       # dense: all of it
    if known_vram and at_context and kv:          # the engine's own number at its default context
        fd.overhead_est = round(max(0.3, known_vram - file_gib - kv * at_context / 2**20), 2)
    elif known_vram and not kv:                   # no KV data: the engine's plan at its context is all we know
        fd.overhead_est = round(max(0.3, known_vram - file_gib), 2)
        fd.max_context = at_context or fd.max_context
    return fd


def from_catalog(eng: Engine, e: dict, origin: str = "catalog") -> Candidate:
    fit = e.get("fit") or {}
    srcs = _sources(e.get("sources", []))
    gpu = float(fit.get("file_gib", 0) or sum(float(s.get("size_gib", 0)) for s in e.get("sources", [])))
    host = float(fit.get("host_gib", 0) or 0)
    opts = []
    for o in e.get("options", []):
        chs = [Choice(id=str(c["id"]), label=str(c.get("label", c["id"])), sources=_sources(c.get("sources", [])),
                      env={k: str(v) for k, v in c.get("env", {}).items()}, file_gib=float(c.get("file_gib", 0)),
                      host_gib=float(c.get("host_gib", 0)), feature=str(c.get("feature", "")),
                      default=bool(c.get("default", False))) for c in o.get("choices", [])]
        if chs:
            opts.append(OptionGroup(str(o["id"]), str(o.get("label", o["id"])), chs, str(o.get("help", ""))))
    first = srcs[0] if srcs else None
    info = _arch_cached(f"cfg-{first.repo}-{first.revision}", lambda: modelinfo.from_config(
        modelinfo.config_remote(first.repo, first.revision or "main"))) if first else None
    caps = [str(x) for x in e.get("capabilities", [])]
    c = Candidate(engine=eng.id, id=str(e["id"]), name=str(e.get("name", e["id"])), family=str(e.get("family", "")),
                  quant=str(e.get("quant", "")), origin=origin, description=str(e.get("description", "")),
                  params=str(e.get("params", "")), format=str(e.get("format", "")),
                  publisher=str(e.get("publisher", first.repo.split("/")[0] if first else "")),
                  license=str(e.get("license", "")), badge=str(e.get("badge", "")), sources=srcs,
                  env={k: str(v) for k, v in e.get("env", {}).items()},
                  defaults={k: str(v) for k, v in e.get("defaults", {}).items()}, capabilities=caps,
                  features=[str(x) for x in e.get("features", [])], thinking=str(e.get("thinking", "")),
                  file_gib=gpu, host_gib=0, options=opts,
                  notes=[str(n) for n in e.get("notes", [])], made=str((e.get("convert") or {}).get("to", "")),
                  made_note=str((e.get("convert") or {}).get("note", "")),
                  engine_fit=bool(e["fits_here"]) if "fits_here" in e else None)
    if w := buffer_warning(eng, info):
        c.notes.insert(0, "⚠ may not run here: " + w)
    # the table option carries the host RAM; without options the entry's own host_gib applies
    c.host_gib = 0 if opts else host
    c.fit = _fit(eng, info, gpu, 0 if opts else host, _uses(caps, c.features),
                 known_vram=float(fit.get("vram_gib", 0) or 0), at_context=int(fit.get("at_context", 0) or 0),
                 max_context=int(fit.get("max_context", 0) or 0))
    return c


def _uses(caps: list[str], feats: list[str]) -> list[str]:
    return (["chat"] + (["agents", "coding"] if "tools" in caps else []) + (["reasoning"] if "reasoning" in caps else [])
            + (["vision"] if "vision" in feats or "vision" in caps else []))


def candidates(ctx: Context, eng: Engine) -> list[Candidate]:
    """Curated and added manifests first, then the catalog entries not added yet."""
    out = [from_manifest(eng, m) for m in eng.models.values() if not (m.vendors and ctx.gpu and ctx.gpu.vendor not in m.vendors)]
    if eng.setup_models == "catalog":
        c = cat.load(eng)
        have = set(eng.models)
        for e in (c.models if c else []):
            if str(e["id"]) not in have:
                out.append(from_catalog(eng, e))
    return out


# ------------------------------------------------------------ Hugging Face --
def gguf_info(repo: str, path: str, revision: str = "main") -> modelinfo.ArchInfo | None:
    holder: dict = {}

    def fetch():
        meta = modelinfo.gguf_meta_remote(repo, path, revision)
        holder["template"] = str(meta.get("tokenizer.chat_template", ""))
        info = modelinfo.from_gguf(meta)
        tpl = holder["template"]
        info.notes += (["template: tools"] if re.search(r"tool_call|tools", tpl) else []) + \
                      (["template: reasoning"] if re.search(r"enable_thinking|<think>|reasoning|thought", tpl) else [])
        return info
    return _arch_cached(f"gguf-{repo}-{revision}-{path}", fetch)


def _family(repo: hf.GgufRepo) -> str:
    """The base model's name for a plain conversion, the repository's own for a finetune of it."""
    strip = lambda s: re.sub(r"([-_.](ud|i1))?[-_.]gguf$", "", s.split("/")[-1], flags=re.I)
    plain = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    own, base = strip(repo.id), strip(repo.base_model or repo.id)
    return base if plain(own).endswith(plain(base)) else own


def _dest(ctx: Context, repo: str, revision: str) -> str:
    """The download folder: the repository's name, with its owner when another repository has that folder."""
    owner, name = repo.split("/", 1)
    rev = revision or "main"
    name += "" if rev == "main" else "-" + rev.replace("/", "-")
    users = {(s.repo, s.ref) for e in ctx.engines.values() for m in e.models.values() for s in m.sources if s.dest == name}
    return name if users <= {(repo, rev)} else f"{owner}--{name}"


def _own_id(eng: Engine, repo: str, cid: str) -> str:
    """`cid`, or a longer id when a curated model or one from another repository has it."""
    owner = slug(repo.split("/")[0])
    for x in (cid, f"{cid}-hf" if cid in eng.models and eng.models[cid].origin == "repo" else f"{cid}-{owner}", f"{cid}-{owner}"):
        known = eng.models.get(x)
        if not known or (known.origin == "user" and repo in {s.repo for s in known.sources}):
            return x
    return f"{cid}-{slug(repo.replace('/', '-'))}"


def repo_info(repo: hf.GgufRepo) -> modelinfo.ArchInfo | None:
    """The model's layout from one quantization's header (the same for every quant of a repo)."""
    return gguf_info(repo.id, repo.quants[0].first, repo.revision) if repo.quants else None


def gguf_candidates(ctx: Context, eng: Engine, repo: hf.GgufRepo) -> list[Candidate]:
    info = repo_info(repo)
    return [from_gguf(ctx, eng, repo, q, info) for q in repo.quants]


class PickBranch(ValueError):
    """The repository keeps each size on its own branch: one of them has to be named."""

    def __init__(self, repo: str, branches: list[dict]) -> None:
        self.branches = branches
        super().__init__(f"{repo} keeps each size on its own branch: " + ", ".join(f"{b['name']} ({b['size_gib']} GiB)" for b in branches))


def repo_candidates(ctx: Context, eng: Engine, repo: str, revision: str = "main") -> list[Candidate]:
    """What the engine can run from a Hugging Face repository. ValueError says why nothing."""
    if eng.setup_models == "gguf":
        found = gguf_candidates(ctx, eng, hf.gguf_repo(repo, revision))
        if not found:
            raise ValueError(f"{repo} has no GGUF files")
        return found
    if not eng.setup_repos:
        raise ValueError(f"{eng.name} doesn't take models from Hugging Face repositories")
    r = eng.run(["repo", repo, revision], {**ctx.env_for(eng), "IK_REPO_DEST": _dest(ctx, repo, revision)}, timeout=300)
    try:
        d = json.loads(r.stdout)
    except ValueError:
        raise ValueError(f"{eng.name} could not read {repo}: {(r.stderr or r.stdout).strip()[-300:]}") from None
    if d.get("error"):
        raise ValueError(f"{repo}: {d['error']}")
    if d.get("branches"):
        raise PickBranch(repo, d["branches"])
    out = []
    for e in d.get("models", []):
        out.append(from_catalog(eng, {**e, "id": _own_id(eng, repo, str(e["id"]))}, "huggingface"))
    return out


def from_gguf(ctx: Context, eng: Engine, repo: hf.GgufRepo, q: hf.GgufQuant,
              info: modelinfo.ArchInfo | None = None) -> Candidate:
    """A GGUF quantization as a candidate for an engine with [setup] models = "gguf"."""
    info = info or gguf_info(repo.id, q.first, repo.revision)
    fam = _family(repo)
    dest = _dest(ctx, repo.id, repo.revision)
    me = eng.model_env
    caps = []
    if info and "template: tools" in info.notes:
        caps.append("tools")
    if info and "template: reasoning" in info.notes:
        caps.append("reasoning")
    env = {me.get("model", "MODEL_FILE"): "{models}/" + f"{dest}/{q.first}"}
    opts = []
    if repo.vision and "vision" in me:
        v = repo.vision
        opts.append(OptionGroup("vision", "Vision projector (image input)", [
            Choice(f"v{i}", f"{f.path.rsplit('/', 1)[-1]} · {f.size / 2**30:.2f} GiB",
                   [ModelSource(repo.id, dest, [f.path], repo.revision if repo.revision != "main" else "", [], f.size / 2**30)],
                   {me["vision"]: "{models}/" + f"{dest}/{f.path}"}, f.size / 2**30, feature="vision", default=i == 0)
            for i, f in enumerate(v[:3])] + [Choice("none", "None (text only)")],
            "Lets the model read images; the projector stays on the GPU."))
    if repo.mtp and "mtp" in me:
        opts.append(OptionGroup("mtp", "Multi-token-prediction drafter", [
            Choice(f"m{i}", f"{f.path.rsplit('/', 1)[-1]} · {f.size / 2**30:.2f} GiB",
                   [ModelSource(repo.id, dest, [f.path], repo.revision if repo.revision != "main" else "", [], f.size / 2**30)],
                   {me["mtp"]: "{models}/" + f"{dest}/{f.path}"}, f.size / 2**30, feature="mtp", default=i == 0)
            for i, f in enumerate(repo.mtp[:2])] + [Choice("none", "None")],
            "A small draft model that guesses several tokens at once: faster decode, same output."))
    feats = list(info.features) if info else []
    fid = _own_id(eng, repo.id, slug(f"{fam}-{q.name}"))
    c = Candidate(engine=eng.id, id=fid, name=f"{fam} · {q.name} GGUF", family=fam, quant=q.name, origin="huggingface",
                  description=f"{repo.id} ({q.name}, {q.gib:.1f} GiB)" + (f"; {repo.pipeline}" if repo.pipeline else ""),
                  params=info.params if info else "", format="gguf", publisher=repo.id.split("/")[0],
                  license=repo.license, sources=[ModelSource(repo.id, dest, [f.path for f in q.files],
                                                             repo.revision if repo.revision != "main" else "", [], q.gib)],
                  env=env, capabilities=caps, features=feats, file_gib=q.gib, options=opts,
                  notes=list(info.notes) if info else ["no metadata: memory estimated from the file size only"])
    c.fit = _fit(eng, info, q.gib, 0, _uses(caps, feats))
    return c


# ================================================================== add ==
def _tv(v) -> str:
    """A TOML value: str, bool, int, float, list of those, or an inline table."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(round(v, 3)) if isinstance(v, float) else str(v)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_tv(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{_tk(k)} = {_tv(x)}" for k, x in v.items()) + " }"
    return json.dumps(str(v), ensure_ascii=False).replace("\x7f", "\\u007f")


def _tk(k: str) -> str:
    return k if re.fullmatch(r"[A-Za-z0-9_-]+", k) else json.dumps(k)


def manifest_text(c: Candidate, picks: dict[str, str] | None = None) -> str:
    srcs, env, gpu, host, feats = resolve(c, picks)
    vis_env = next((ch.env for g in c.options if g.id == "vision" for ch in g.choices
                    if ch.id == (picks or {}).get("vision", g.default().id) and ch.feature == "vision"), {})
    vision = list(vis_env.values())
    fd = c.fit or ModelFit()
    lines = [f"# Added with the guided model setup (ik-local-ai-cli {__version__}) on {time.strftime('%Y-%m-%d')}",
             f"# from {c.origin}: " + ", ".join(f"hf.co/{s.repo}" + (f"@{s.revision}" if s.revision else "") for s in srcs),
             "# Memory numbers are estimates from the model's metadata until you measure them.", "",
             "[model]"]
    model = {"id": c.id, "name": c.name, "family": c.family, "params": c.params, "quant": c.quant,
             "format": c.format, "publisher": c.publisher, "license": c.license, "capabilities": c.capabilities,
             "features": [f for f in feats if f != "vision"], "thinking": c.thinking, "description": c.description,
             "size_gib": round(gpu + host, 2), "min_vram_gib": round(fd.base_gib + 1, 1) if fd.base_gib else 0,
             "min_ram_gib": round(host + 8, 0) if host else 0}
    if vision:
        model["vision"] = vision
    for k, v in model.items():
        if v not in ("", [], 0) or k in ("id", "name"):
            lines.append(f"{k:<12} = {_tv(v)}")
    for s in srcs:
        lines += ["", "[[source]]", f"repo    = {_tv(s.repo)}", f"dest    = {_tv(s.dest)}", f"include = {_tv(s.include)}"]
        if s.revision:
            lines.append(f"revision = {_tv(s.revision)}")
        if s.exclude:
            lines.append(f"exclude = {_tv(s.exclude)}")
        if s.size_gib:
            lines.append(f"size_gib = {_tv(round(s.size_gib, 3))}")
        if s.temporary:
            lines.append("temporary = true   # only needed for the conversion")
    if c.made:
        lines += ["", "[convert]   # the engine makes the model from the sources", f"to   = {_tv(c.made)}", f"note = {_tv(c.made_note)}"]
    if env:
        lines += ["", "[env]"] + [f"{_tk(k)} = {_tv(v)}" for k, v in env.items()]
    if c.defaults:
        lines += ["", "[defaults]   # what the engine recommends for this model"] + \
                 [f"{_tk(k)} = {_tv(v)}" for k, v in c.defaults.items()]
    lines += ["", "[fit]", f"file_gib         = {_tv(round(gpu, 2))}", f"overhead_gib     = {_tv(fd.overhead_est)}",
              f"host_gib         = {_tv(round(host, 2))}", f"kv_kib_per_token = {_tv(fd.kv_kib_per_token)}"]
    if fd.read_gib:
        lines.append(f"read_gib         = {_tv(fd.read_gib)}")
    if fd.max_context:
        lines.append(f"max_context      = {fd.max_context}")
    if fd.layers:
        lines += [f"layers           = {fd.layers}", f"offload_share    = {_tv(fd.offload_share)}"]
    if fd.uses:
        lines.append(f"uses             = {_tv(fd.uses)}")
    return "\n".join(lines) + "\n"


# ========================================================= source checks ==
@dataclass
class SourceCheck:
    ok: bool = True
    problems: list[str] = field(default_factory=list)
    fixes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)   # it downloads, but may not run here
    remote_gib: float = 0


MIN_SHARE = 0.5          # a source bringing less than half its expected size is the wrong branch/files
MIN_WEIGHTS = 50 << 20   # a weights file smaller than this is a calibration trace, not the model


def _remote(s: ModelSource, revision: str) -> tuple[float, bool]:
    least = min(MIN_WEIGHTS, s.size_gib * 2**30 / 2) if s.size_gib else MIN_WEIGHTS       # a LoRA can be small
    files = [f for f in hf.tree(s.repo, revision or "main") if s.wants(f["path"])]
    size = sum(int(f.get("size", 0) or 0) for f in files)
    weights = any(hf.WEIGHTS_RE.search(f["path"]) and int(f.get("size", 0) or 0) >= least for f in files)
    return size / 2**30, weights


def _bits(text: str) -> str:
    m = re.search(r"(\d+(?:\.\d+)?)\s*bpw", text, re.I)
    return f"{float(m.group(1)):.2f}bpw" if m else ""


def buffer_warning(eng: Engine, info: modelinfo.ArchInfo | None) -> str:
    """The engine's known single-buffer limit against the model's embedding table (from its metadata)."""
    if not (eng.max_buffer_gib and info and info.embed_gib > eng.max_buffer_gib) or info.arch in eng.max_buffer_ok:
        return ""
    return (f"its embedding table ({info.vocab:,} tokens × {info.hidden:,}) is one {info.embed_gib:.2f} GiB buffer, over the "
            f"{eng.max_buffer_gib:g} GiB {eng.name} handles here" + (f": {eng.max_buffer_note}" if eng.max_buffer_note else ""))


def check_sources(c: Candidate, picks: dict[str, str] | None = None, log=lambda s: None,
                  eng: Engine | None = None) -> tuple[Candidate, SourceCheck]:
    """Ask Hugging Face what every source really holds before anything is downloaded.

    A source without a revision whose main branch has no weights (EXL3 repos keep each size on its own
    branch) is repaired: the branch whose wanted files match the expected size best, among those named
    with the quant's bits when it has them. Anything still short gets a problem and must not be added."""
    import copy
    c = copy.deepcopy(c)
    res = SourceCheck()
    srcs = list(c.sources) + [s for g in c.options for ch in g.choices
                              if ch.id == (picks or {}).get(g.id, g.default().id) for s in ch.sources]
    _, _, gpu0, host0, _ = resolve(c, picks)
    for s in srcs:
        if not s.size_gib and len(srcs) == 1:     # one source: it carries the whole model
            s.size_gib = gpu0 + host0
        try:
            got, weights = _remote(s, s.revision)
        except Exception as exc:
            res.problems.append(f"hf.co/{s.repo}: can't list files ({exc})")
            continue
        short = s.size_gib and got < MIN_SHARE * s.size_gib
        if (short or not weights) and not s.revision:
            want, bits = s.size_gib or got, _bits(f"{c.quant} {c.name}")
            try:
                names = [b for b in hf.branches(s.repo) if b != "main"]
            except Exception:
                names = []
            pool = [b for b in names if bits and bits.lower() in b.lower()] or names
            found = []
            for b in pool[:40]:
                try:
                    g, w = _remote(s, b)
                except Exception:
                    continue
                if w and (not s.size_gib or g >= MIN_SHARE * s.size_gib):
                    found.append((abs(g - want) if want else -g, b, g))
            best = None
            if found:                     # closest size; within 5 % of it, the branch Hugging Face lists first
                top = min(f[0] for f in found)
                best = next(f for f in found if f[0] <= top + 0.05 * max(want, 1))
            if best:
                log(f"{s.repo}: main has {got:.2f} GiB without weights; using branch {best[1]} ({best[2]:.1f} GiB)")
                res.fixes.append(f"hf.co/{s.repo}: the main branch has no weights ({got * 1024:.0f} MiB); "
                                 f"using branch {best[1]} ({best[2]:.1f} GiB)")
                s.revision, got, weights, short = best[1], best[2], True, False
        if short or not weights:
            res.problems.append(f"hf.co/{s.repo}{'@' + s.revision if s.revision else ''} holds {got:.2f} GiB"
                                + (f" of the ~{s.size_gib:.1f} GiB expected" if s.size_gib else "")
                                + ("" if weights else " and no model weights"))
        res.remote_gib += got
    if eng and eng.max_buffer_gib and c.sources and c.format != "gguf":
        s0 = c.sources[0]
        info = _arch_cached(f"cfg-{s0.repo}-{s0.revision}", lambda: modelinfo.from_config(
            modelinfo.config_remote(s0.repo, s0.revision or "main")))
        if w := buffer_warning(eng, info):
            res.warnings.append(w)
    _, _, gpu, host, _ = resolve(c, picks)
    if not c.made and not res.problems and gpu + host and res.remote_gib < MIN_SHARE * (gpu + host):
        res.problems.append(f"the sources hold {res.remote_gib:.2f} GiB of the ~{gpu + host:.1f} GiB this model needs")
    res.ok = not res.problems
    if res.fixes:
        c.repaired = True
        c.notes.append("; ".join(res.fixes))
        c.description = (c.description + " · " if c.description else "") + "branch picked by the setup: " + \
            ", ".join(s.revision for s in srcs if s.revision)
    return c, res


def add(ctx: Context, eng: Engine, c: Candidate, picks: dict[str, str] | None = None, source: str = "ui") -> ModelManifest:
    """Write the manifest (models you added) and reload. Curated/added candidates are returned as is."""
    if c.manifest:
        if c.repaired and c.manifest.origin == "user":   # a model you added earlier: write the branch fix into it
            _patch_sources(c.manifest.file, c.sources)
            activity.record("repair", c.name, engine=eng.id, path=c.manifest.file, source=source, detail="; ".join(c.notes[-1:]))
            ctx.reload()
            return ctx.engines[eng.id].models[c.id]
        return c.manifest
    path = USER_MODELS_DIR / eng.id / f"{c.id}.toml"
    write_atomic(path, manifest_text(c, picks))
    activity.record("add", c.name, engine=eng.id, path=path, source=source,
                    detail=", ".join(f"{k}={v}" for k, v in (picks or {}).items()))
    ctx.reload()
    eng2 = ctx.engines[eng.id]
    if c.id not in eng2.models:
        raise ValueError(f"{path} did not load: {'; '.join(w for w in ctx.warnings if c.id in w or str(path) in w)}")
    return eng2.models[c.id]


def check_value(p: SetupParam, v: str) -> None:
    """ValueError unless the setting takes this value."""
    if p.kind == "choice" and p.choices and v not in p.choices:
        raise ValueError(f"{p.id} must be one of {p.choices}")
    if p.kind in ("int", "context", "bool"):
        if not v.isdigit():
            raise ValueError(f"{p.id} must be a whole number")
        if p.max and not p.min <= int(v) <= p.max:
            raise ValueError(f"{p.id} must be {p.min}..{p.max}")


def apply_overrides(ctx: Context, eng: Engine, p: Preset, sets: dict[str, str]) -> tuple[Preset, dict[str, str]]:
    """A copy of the preset with settings changed. Keys are setting ids (`model params`) or env vars.
    Returns the preset and the overrides as env vars."""
    m = eng.models.get(p.model)
    ps = params(eng, m, ctx.cfg.models_dir) if m else []
    env, done = dict(p.env), {}
    for k, v in sets.items():
        prm = next((x for x in ps if k in (x.id, x.env)), None)
        if prm:
            if v:                       # empty = the engine's default
                check_value(prm, v)
            key = prm.env
        elif re.fullmatch(r"[A-Z][A-Z0-9_]*", k):
            key = k                     # an engine env var the setup doesn't list (EXTRA_ARGS, GGML_*, …)
        else:
            raise ValueError(f"'{k}' is not a setting of {p.model or p.id} (have: {', '.join(x.id for x in ps)};"
                             " or give an engine env var in CAPITALS)")
        if v == "":
            env.pop(key, None)
        else:
            env[key] = v
        done[key] = v
    q = replace(p, env=env, tuning=dict(p.tuning), name=p.variant or p.name)
    _name_preset(eng, q)
    return q, done


def _patch_sources(path: Path, sources: list[ModelSource]) -> None:
    """Set revision/size_gib of matching [[source]] blocks in a manifest, keeping the rest of the file."""
    text = path.read_text()
    parts = re.split(r"(?m)^(?=\[\[source\]\]|\[(?!\[))", text)
    out = []
    for part in parts:
        if part.startswith("[[source]]"):
            for s in sources:
                if re.search(rf'(?m)^repo\s*=\s*"{re.escape(s.repo)}"', part) and \
                        re.search(rf'(?m)^dest\s*=\s*"{re.escape(s.dest)}"', part):
                    part = re.sub(r"(?m)^(revision|size_gib)\s*=.*\n", "", part)
                    extra = (f"revision = {_tv(s.revision)}\n" if s.revision else "") + \
                            (f"size_gib = {_tv(round(s.size_gib, 2))}\n" if s.size_gib else "")
                    part = part.rstrip("\n") + "\n" + extra + "\n"
        out.append(part)
    write_atomic(path, "".join(out))


def remove_presets(eng_id: str, model_id: str) -> list[str]:
    """Delete your presets (profiles/<engine>/*.toml) that run this model; returns their ids."""
    from .config import USER_PROFILES_DIR
    gone = []
    for f in sorted((USER_PROFILES_DIR / eng_id).glob("*.toml")):
        blocks = _blocks(f.read_text())
        keep = []
        for b in blocks:
            if b.lstrip().startswith("[[preset]]") and re.search(rf'(?m)^model\s*=\s*"{re.escape(model_id)}"\s*$', b):
                m = re.search(r'(?m)^id\s*=\s*"([^"]+)"', b)
                gone.append(m.group(1) if m else "?")
            else:
                keep.append(b)
        if len(keep) != len(blocks):
            write_atomic(f, "".join(keep).rstrip("\n") + "\n")
    return gone


def remove(ctx: Context, eng: Engine, m: ModelManifest, source: str = "ui", files: bool = False) -> list[str]:
    """Forget a model you added: its manifest and your presets that run it (it can't run without it).
    files=True also deletes its files (those another model uses stay). Returns the removed preset ids."""
    if m.origin != "user":
        raise PermissionError(f"{m.id} is a curated model; it can't be removed")
    if files:
        from . import models as _mdl
        _mdl.delete(ctx, eng, m, source=source)
    m.file.unlink(missing_ok=True)
    presets = remove_presets(eng.id, m.id)
    activity.record("remove", m.name, engine=eng.id, path=m.file, source=source,
                    detail=("files deleted" if files else "files kept")
                    + (f"; presets removed: {', '.join(presets)}" if presets else ""))
    ctx.reload()
    return presets


# ================================================================ preset ==
def params(eng: Engine, m: ModelManifest, models_dir: Path | None = None) -> list[SetupParam]:
    """The engine's settings that apply to this model ([[setup.param]], else context + slots)."""
    ps = list(eng.setup_params)
    if not ps:
        if eng.context_env:
            ps.append(SetupParam("context", "Context (tokens)", eng.context_env, "context", affects="context"))
        if eng.slots_env:
            ps.append(SetupParam("slots", "Parallel requests", eng.slots_env, "int", min=1, max=8, default="1",
                                 affects="slots"))
    have = set(m.features) | set(m.capabilities) | ({"vision"} if m.can_see else set()) \
        | ({"offload"} if eng.cpu_offload and m.fit and m.fit.layers else set())
    return [p for p in ps if not p.needs or p.needs in have]


def _preset(eng: Engine, m: ModelManifest, values: dict[str, str], pid: str = "setup:preview", variant: str = "") -> Preset:
    p = Preset(id=pid, engine=eng.id, name=variant or "Custom", model=m.id,
               env={k: v for k, v in values.items() if v != ""}, origin="custom", variant=variant or "Custom")
    _name_preset(eng, p)
    return p


def estimate(ctx: Context, eng: Engine, m: ModelManifest, values: dict[str, str]) -> Facts:
    return facts(eng, _preset(eng, m, values), ctx.gpu, ctx.cfg.models_dir)


def safe_values(ctx: Context, eng: Engine, m: ModelManifest) -> tuple[dict[str, str], list[str]]:
    """Defaults for this machine: the engine's defaults, the model's [defaults], then the largest context
    that keeps the model within the plan (88 % of VRAM, capped at SAFE_MAX_CONTEXT), one request at a
    time, CPU offload only when it is needed, and features on when their files are there."""
    why: list[str] = []
    ps = params(eng, m, ctx.cfg.models_dir)
    vals = {p.env: p.default for p in ps}
    vals.update({k: v for k, v in m.defaults.items() if k in vals})
    plan = None
    if ctx.gpu and m.fit:
        plan = evaluate(ctx, eng, from_manifest(eng, m))
    for p in ps:
        if p.kind == "context":
            cap = min(x for x in (m.fit.max_context if m.fit else 0, SAFE_MAX_CONTEXT,
                                  int(m.defaults.get(p.env, 0) or 0)) if x)
            want = plan.context if plan and plan.context else (eng.context_default or 32768)
            vals[p.env] = str(max(MIN_CONTEXT, min(want, cap) // 4096 * 4096))
            why.append(f"{p.label}: {int(vals[p.env]) // 1024}K = the most that fits the plan"
                       + (f" (capped at {cap // 1024}K)" if want > cap else ""))
        elif p.affects == "slots":
            vals[p.env] = str(max(1, p.min or 1))
        elif p.affects == "offload":
            n = plan.offload_layers if plan and plan.fit == rec.PARTIAL else 0
            vals[p.env] = str(n)
            if n:
                why.append(f"{p.label}: {n} (the weights don't fit the GPU otherwise)")
        elif p.needs == "vision":
            vals[p.env] = "1" if m.can_see else "0"          # on whenever the model can see
        elif p.needs == "reasoning":
            vals[p.env] = p.choices[0] if p.choices else "1"   # on ("on" / "1") whenever the model reasons
        elif p.needs == "mtp" and p.kind == "bool":
            vals[p.env] = "1"
            why.append(f"{p.label}: on (the model has a drafter/MTP head; turn it off if the engine rejects it)")
    # shrink the context until the estimate fits the plan
    ctx_p = next((p for p in ps if p.kind == "context"), None)
    f = estimate(ctx, eng, m, vals)
    while ctx_p and f.comfortable is False and int(vals[ctx_p.env]) > MIN_CONTEXT:
        vals[ctx_p.env] = str(max(MIN_CONTEXT, int(vals[ctx_p.env]) // 2 // 4096 * 4096))
        f = estimate(ctx, eng, m, vals)
    if f.comfortable is False:
        why.append(f"⚠ even {int(vals[ctx_p.env]) // 1024 if ctx_p else 0}K needs ~{f.vram_gib:.1f} GiB, over the "
                   f"{f.plan_gib:.1f} GiB plan")
    return vals, why


def card_id(ctx: Context, eng: Engine) -> str:
    """The card this machine's presets are filed under; writes a user card header when gpu-db lacks one."""
    prof = eng.profile_for(ctx.gpu)
    if prof:
        return prof.dir.name
    g = ctx.gpu
    if not g:
        raise ValueError(f"no GPU selected ({HOST.installer} gpus)")
    cards = load_cards([])
    for c in cards.values():
        if g.profile == c.id or (g.pci and g.pci.lower() in c.pci_ids):
            return c.id
    cid = slug(f"{g.vendor}-{g.name}")
    f = USER_CARDS_DIR / f"{cid}.toml"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(f"# Written by the guided model setup for a GPU gpu-db/cards doesn't list.\n[card]\n"
                     f"name = {_tv(g.name)}\nvendor = {_tv(g.vendor)}\narchs = {_tv([g.arch])}\n"
                     f"pci_ids = {_tv([g.pci] if g.pci else [])}\nvram_gib = {g.vram_gib:g}\nverified = false\n")
    return cid


def _blocks(text: str) -> list[str]:
    out, cur = [], []
    for line in text.splitlines(keepends=True):
        if line.strip().startswith(("[[preset]]", "[profile]")) and cur:
            out.append("".join(cur))
            cur = []
        cur.append(line)
    if cur:
        out.append("".join(cur))
    return out


def suggest_name(ctx: Context, eng: Engine, m: ModelManifest, values: dict[str, str]) -> str:
    """<model> · <purpose> in the curated presets' style, from the settings, unique among this model's presets on this card:
    1 slot -> Chat (Long context from 128K), 2 -> Agent + subagent, 3+ -> Agents; a non-default KV type adds
    "· INT8 KV"; MTP on adds "· MTP <depth>". A taken name gets " #2", " #3", ..."""
    ps = params(eng, m, ctx.cfg.models_dir)
    def val(p: SetupParam) -> str:
        return str(values.get(p.env, p.default) or "")
    def num(p: SetupParam | None) -> int:
        try:
            return int(val(p)) if p else 0
        except ValueError:
            return 0
    by = {p.affects: p for p in ps if p.affects}
    slots = max(1, num(by.get("slots")) or 1)
    ctx_tokens = num(by.get("context"))
    if slots >= 3:
        parts = ["Agents"]
    elif slots == 2:
        parts = ["Agent + subagent"]
    else:
        parts = ["Long context" if ctx_tokens >= 131072 else "Chat"]
    kv = by.get("kv")
    if kv and val(kv) and kv.default and val(kv) != kv.default:
        parts.append(f"{val(kv).upper().replace('_0', '')} KV")
    mtp = next((p for p in ps if p.needs == "mtp" and p.kind == "bool"), None)
    if mtp and val(mtp) in ("1", "true", "on", "yes"):
        depth = next((p for p in ps if p.needs == "mtp" and p.kind == "int"), None)
        parts.append(f"MTP {val(depth)}" if depth and val(depth) else "MTP")
    base = " · ".join([m.base_model or m.name] + parts)     # the model first, so the name says what it runs
    card = card_id(ctx, eng)
    taken = {(x.variant or "").lower() for prof in eng.profiles if prof.dir.name == card
             for x in prof.presets if x.model == m.id}
    name, n = base, 2
    while name.lower() in taken:
        name, n = f"{base} #{n}", n + 1
    return name


def save_preset(ctx: Context, eng: Engine, m: ModelManifest, values: dict[str, str], variant: str = "",
                pid: str = "", source: str = "ui", description: str = "", measured: dict[str, float] | None = None,
                tuning: dict[str, str] | None = None, id_suffix: str = "") -> tuple[str, Path]:
    """Add (or replace, same id) a preset for this card in profiles/<engine>/<card>.toml.
    `measured` (vram_gib, decode_tps, prefill_tps) and `tuning` (AI-tuned presets) are stored with it."""
    card = card_id(ctx, eng)
    from .config import USER_PROFILES_DIR
    path = USER_PROFILES_DIR / eng.id / f"{card}.toml"
    p = _preset(eng, m, values, variant=variant)
    if not pid:
        base = slug(f"{m.id}-{p.context // 1024}k" + (f"-{p.slots}slots" if p.slots > 1 else "") + id_suffix)
        taken = {x.id for e in ctx.engines.values() for prof in e.profiles for x in prof.presets
                 if prof.dir.name == card}
        pid, n = base, 2
        while pid in taken:
            pid, n = f"{base}-{n}", n + 1
    env = {k: v for k, v in values.items() if v != ""}
    block = (f"[[preset]]\nid          = {_tv(pid)}\nname        = {_tv(variant or 'Custom')}\n"
             f"model       = {_tv(m.id)}\n"
             f"description = {_tv(description or 'Made with the guided setup; memory estimated, not measured yet.')}\n"
             + "".join(f"{k:<11} = {_tv(v)}\n" for k, v in (measured or {}).items() if v)
             + (f"tuning      = {_tv(tuning)}\n" if tuning else "")
             + f"env = {_tv(env)}\n\n")
    text = path.read_text() if path.exists() else (
        f"# Your presets for {card} ({eng.name}). Kept by updates; saved by `ik-local-ai-cli settings export`.\n"
        "# Same format as engines/<id>/gpu-profiles/<card>/_default.toml: the same id replaces a curated preset.\n\n")
    kept = [b for b in _blocks(text) if not re.search(rf'(?m)^id\s*=\s*"{re.escape(pid)}"\s*$', b)]
    write_atomic(path, "".join(kept).rstrip("\n") + "\n\n" + block)
    activity.record("preset", f"{pid} ({p.name})", engine=eng.id, path=path, source=source,
                    detail=" ".join(f"{k}={v}" for k, v in env.items()))
    ctx.reload()
    return pid, path
