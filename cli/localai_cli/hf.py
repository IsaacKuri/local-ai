"""Hugging Face Hub: search GGUF repositories and list the quantizations in one.

Plain HTTPS against the public API (no token, no extra packages) [ref: hf-hub-api]. A GGUF repo
usually holds one file per quantization (or `-00001-of-0000N` shards), plus companions the setup
offers as options: `mmproj-*.gguf` (vision projector) and `mtp-*.gguf` (a multi-token-prediction
drafter).
"""
from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

from .config import CACHE_DIR

API = "https://huggingface.co/api"
UA = {"User-Agent": "ik-local-ai-cli"}
CACHE_TTL = 3600
KINDS = {"exl3": "EXL3", "gguf": "GGUF", "lora": "LoRA", "safetensors": "safetensors"}   # tags worth showing
SHARD_RE = re.compile(r"^(?P<base>.+)-(?P<i>\d{5})-of-(?P<n>\d{5})\.gguf$")
# quantization names as publishers write them: Q4_K_M, UD-Q4_K_XL, IQ4_XS, MXFP4, BF16, F16, Q8_0, TQ1_0 ...
QUANT_RE = re.compile(r"(?:^|[-_.])((?:UD-)?(?:I?Q\d[\w]*|TQ\d[\w]*|MXFP\d[\w]*|NVFP\d[\w]*|BF16|F16|F32))$", re.I)
VISION_PREF = ("F16", "BF16", "Q8_0", "F32")       # projector precision, best supported first
MTP_PREF = ("Q8_0", "F16", "BF16")


@dataclass
class RepoHit:
    id: str
    downloads: int = 0
    likes: int = 0
    updated: str = ""
    pipeline: str = ""
    kind: str = ""                        # KINDS found in its tags


@dataclass
class GgufFile:
    path: str
    size: int


@dataclass
class GgufQuant:
    name: str                             # Q4_K_M
    files: list[GgufFile]                 # one, or every shard in order
    size: int = 0

    @property
    def first(self) -> str:
        return self.files[0].path

    @property
    def gib(self) -> float:
        return self.size / 2**30


@dataclass
class GgufRepo:
    id: str
    revision: str = "main"
    quants: list[GgufQuant] = field(default_factory=list)
    vision: list[GgufFile] = field(default_factory=list)     # mmproj files, preferred first
    mtp: list[GgufFile] = field(default_factory=list)        # drafter files, preferred first
    license: str = ""
    base_model: str = ""
    pipeline: str = ""
    tags: list[str] = field(default_factory=list)


def _get(url: str, cache_key: str | None = None, pages: bool = False):
    """The JSON answer, kept for an hour under `cache_key`. `pages`: a list that comes in parts, joined."""
    path = CACHE_DIR / "hf" / f"{cache_key}.json" if cache_key else None
    if path and path.is_file() and time.time() - path.stat().st_mtime < CACHE_TTL:
        try:
            return json.loads(path.read_text())
        except ValueError:
            pass
    data, more = None, url
    while more:
        with urllib.request.urlopen(urllib.request.Request(more, headers=UA), timeout=60) as r:
            part, link = json.load(r), r.headers.get("Link") or ""
        data = data + part if data else part
        following = re.search(r'<(https://[^>]+)>; *rel="next"', link) if pages else None
        more = following[1] if following else ""
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
    return data


def _key(*parts: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", "__".join(parts))[:180]


def search(query: str, limit: int = 20, tags: list[str] | None = None) -> list[RepoHit]:
    """Repos matching `query`, most downloaded first: those with the first tag, then with the next ("" = any)."""
    hits: dict[str, RepoHit] = {}
    for tag in tags or ["gguf"]:
        q = {"search": query, "sort": "downloads", "direction": "-1", "limit": str(limit)} | ({"filter": tag} if tag else {})
        for d in _get(f"{API}/models?{urllib.parse.urlencode(q)}", _key("search2", query, str(limit), tag)):
            have = {str(t).lower() for t in d.get("tags", [])}
            hits.setdefault(d["id"], RepoHit(d["id"], int(d.get("downloads", 0) or 0), int(d.get("likes", 0) or 0),
                                             str(d.get("lastModified", ""))[:10], str(d.get("pipeline_tag", "") or ""),
                                             " ".join(label for t, label in KINDS.items() if t in have)))
    return list(hits.values())


def repo_id(text: str) -> str:
    """owner/name from an id or a Hugging Face link; "" when it is neither."""
    m = re.fullmatch(r"(?:https?://)?(?:huggingface\.co/|hf\.co/)?([\w.-]+/[\w.-]+)(?:/(?:tree|blob|resolve)/.*)?/?", text.strip())
    return m.group(1) if m else ""


def branches(repo: str) -> list[str]:
    """Branch names, newest listing order as Hugging Face returns them."""
    data = _get(f"{API}/models/{repo}/refs", _key("refs", repo))
    return [b["name"] for b in data.get("branches", [])]


def tree(repo: str, revision: str = "main", fresh: bool = False) -> list[dict]:
    """Files (path, size) of a repo at a revision. `fresh`: as it is now, not from the cache."""
    rev = urllib.parse.quote(revision or "main", safe="")
    return [f for f in _get(f"{API}/models/{repo}/tree/{rev}?recursive=1",
                             None if fresh else _key("tree2", repo, revision or "main"), pages=True)
            if f.get("type") == "file"]


WEIGHTS_RE = re.compile(r"\.(safetensors|gguf|bin|pt|pth|trellis)$", re.I)


def quant_name(path: str) -> str:
    stem = path.rsplit("/", 1)[-1].removesuffix(".gguf")
    m = SHARD_RE.match(path.rsplit("/", 1)[-1])
    if m:
        stem = m.group("base")
    q = QUANT_RE.search(stem)
    return q.group(1) if q else stem


def _prefer(files: list[GgufFile], prefs: tuple[str, ...]) -> list[GgufFile]:
    def rank(f: GgufFile) -> tuple:
        up = f.path.upper()
        hit = next((i for i, p in enumerate(prefs) if p in up), len(prefs))
        return ("/" in f.path, hit, f.size)       # files at the repo root first
    return sorted(files, key=rank)


def gguf_repo(repo: str, revision: str = "main") -> GgufRepo:
    """The quantizations (single files and shard sets) and companion files of a GGUF repo."""
    files = [GgufFile(f["path"], int(f.get("size", 0) or 0)) for f in tree(repo, revision) if f["path"].lower().endswith(".gguf")]
    out = GgufRepo(repo, revision or "main")
    groups: dict[str, list[GgufFile]] = {}
    for f in files:
        name = f.path.rsplit("/", 1)[-1].lower()
        if name.startswith("mmproj") or "mmproj" in name:
            out.vision.append(f)
        elif name.startswith("mtp"):          # mtp-<model>.gguf at the root or in MTP/
            out.mtp.append(f)
        elif "imatrix" in name or name.startswith(("eagle", "dflash", "draft")):   # calibration data, other drafters
            continue
        else:
            m = SHARD_RE.match(f.path.rsplit("/", 1)[-1])
            key = (f.path.rsplit("/", 1)[0] + "/" if "/" in f.path else "") + (m.group("base") if m else f.path)
            groups.setdefault(key, []).append(f)
    for key, fs in groups.items():
        fs.sort(key=lambda f: f.path)
        out.quants.append(GgufQuant(quant_name(fs[0].path), fs, sum(f.size for f in fs)))
    out.quants.sort(key=lambda q: q.size)
    out.vision = _prefer(out.vision, VISION_PREF)
    out.mtp = _prefer(out.mtp, MTP_PREF)
    try:
        info = _get(f"{API}/models/{repo}?expand[]=cardData&expand[]=pipeline_tag&expand[]=tags",
                    _key("info", repo))
        card = info.get("cardData") or {}
        out.license = str(card.get("license", "") or "")
        base = card.get("base_model", "")
        out.base_model = base[0] if isinstance(base, list) and base else str(base or "")
        out.pipeline = str(info.get("pipeline_tag", "") or "")
        out.tags = [str(t) for t in info.get("tags", [])]
    except (OSError, ValueError):
        pass
    return out
