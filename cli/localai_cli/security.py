"""API keys for the model provider (optional on this computer, always required from the network).

Keys are generated here (`ik-` + 43 random URL-safe characters, 256 bits) and shown once; only
their SHA-256 is stored, in ~/.config/ik-local-ai/provider-keys.json (mode 600, not in
settings exports). Clients send a key as `Authorization: Bearer <key>` (OpenAI, Ollama and LM
Studio clients), `x-api-key: <key>` (Anthropic clients) or `api-key: <key>`.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from dataclasses import asdict, dataclass

from .config import CONFIG_DIR
from .platforms import HOST

KEYS_FILE = CONFIG_DIR / "provider-keys.json"
PREFIX = "ik-"
MIN_CUSTOM = 20                      # characters, for keys the user types instead of generating
_lock = threading.Lock()
_flush_every = 60.0                  # seconds between writes of last-used times


@dataclass
class ApiKey:
    id: str
    name: str
    sha256: str
    hint: str                        # "ik-Ab…xY9z": enough to recognise it, useless to use
    created: str
    last_used: str = ""
    uses: int = 0


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def generate() -> str:
    return PREFIX + secrets.token_urlsafe(32)


class KeyStore:
    def __init__(self) -> None:
        self.keys: list[ApiKey] = []
        self._mtime = 0.0
        self._dirty_at = 0.0
        self.unreadable = False
        self.failures = 0            # rejected requests since start (shown in the UI)
        self.last_failure = ""
        self.load()

    # -- file
    def load(self) -> None:
        try:
            st = KEYS_FILE.stat()
            data = json.loads(HOST.read_text(KEYS_FILE))
            self.keys = [ApiKey(**{k: v for k, v in x.items() if k in ApiKey.__dataclass_fields__})
                         for x in data.get("keys", [])]
            self._mtime, self.unreadable = st.st_mtime, False
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            self.keys, self._mtime = [], 0.0
            self.unreadable = not isinstance(exc, FileNotFoundError)

    def _maybe_reload(self) -> None:
        try:
            if KEYS_FILE.stat().st_mtime != self._mtime:   # changed by the CLI or another process
                self.load()
        except OSError:
            if self.keys:
                self.keys = []

    def _reload_to_change(self) -> None:
        """Before the file is written anew: what couldn't be read would be lost."""
        self._maybe_reload()
        if self.unreadable:
            raise ValueError(f"{KEYS_FILE} can't be read, so nothing was changed. Repair it, or delete it to start without keys")

    def save(self) -> None:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        tmp = KEYS_FILE.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as fh:
            json.dump({"keys": [asdict(k) for k in self.keys]}, fh, indent=1)
        os.chmod(tmp, 0o600)
        HOST.replace(tmp, KEYS_FILE)
        self._mtime = KEYS_FILE.stat().st_mtime
        self._dirty_at = 0.0

    # -- management
    def add(self, name: str, value: str = "") -> tuple[ApiKey, str]:
        """New key; returns it and the secret (shown once). `value`: the user's own (>= MIN_CUSTOM chars)."""
        name = name.strip() or "key"
        with _lock:
            self._reload_to_change()
            if any(k.name == name for k in self.keys):
                raise ValueError(f"a key named '{name}' exists; revoke it first or pick another name")
            if value and len(value) < MIN_CUSTOM:
                raise ValueError(f"a key you choose must have at least {MIN_CUSTOM} characters")
            if not value.isascii() or any(c.isspace() for c in value):
                raise ValueError("a key you choose can only have plain letters, digits and symbols, without spaces")
            secret = value or generate()
            if any(hmac.compare_digest(k.sha256, _hash(secret)) for k in self.keys):
                raise ValueError("that key is already in use")
            k = ApiKey(id=secrets.token_hex(3), name=name, sha256=_hash(secret),
                       hint=f"{secret[:5]}…{secret[-4:]}", created=time.strftime("%Y-%m-%d %H:%M"))
            self.keys.append(k)
            self.save()
            return k, secret

    def revoke(self, name_or_id: str) -> ApiKey:
        with _lock:
            self._reload_to_change()
            k = next((x for x in self.keys if name_or_id in (x.name, x.id)), None)
            if not k:
                raise ValueError(f"no key '{name_or_id}'")
            self.keys.remove(k)
            self.save()
            return k

    # -- checking
    @staticmethod
    def presented(header) -> str:
        """The key a request carries, from any of the usual headers (`header(name)` -> value)."""
        auth = header("authorization")
        if auth.lower().startswith("bearer "):
            return auth[7:].strip()
        return (header("x-api-key") or header("api-key")).strip()

    def check(self, key: str) -> ApiKey | None:
        if not key:
            return None
        self._maybe_reload()
        h = _hash(key)
        for k in self.keys:
            if hmac.compare_digest(k.sha256, h):
                k.uses += 1
                k.last_used = time.strftime("%Y-%m-%d %H:%M")
                now = time.time()
                if not self._dirty_at:
                    self._dirty_at = now
                elif now - self._dirty_at > _flush_every:
                    self._save_usage()
                return k
        return None

    def _save_usage(self) -> None:
        """Write use counts into the file as it is now: a key revoked meanwhile (CLI, another process) stays gone."""
        with _lock:
            mine = {k.id: k for k in self.keys}
            try:
                self.load()
                if self.unreadable:
                    return
                for k in self.keys:
                    if k.id in mine:
                        k.uses = max(k.uses, mine[k.id].uses)
                        k.last_used = max(k.last_used, mine[k.id].last_used)
                self.save()
            except OSError:
                pass

    def flush(self) -> None:
        if self._dirty_at:
            self._save_usage()


_store: KeyStore | None = None


def store() -> KeyStore:
    global _store
    if _store is None:
        _store = KeyStore()
    return _store
