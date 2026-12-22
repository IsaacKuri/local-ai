"""`ik-local-ai-cli provider …`: API keys and LAN access of the model provider, without the UI.

  ik-local-ai-cli provider status                    keys, LAN access, Windows forwarding, local key rule
  ik-local-ai-cli provider key new NAME [--value K]  generate a key (printed once); --value: your own (>= 20 chars)
  ik-local-ai-cli provider key list                  names, fingerprints, last use (never the keys)
  ik-local-ai-cli provider key revoke NAME|ID        clients using it stop working at once
  ik-local-ai-cli provider lan setup [--allow LIST]  once: Windows forwarding + firewall (administrator prompt)
  ik-local-ai-cli provider lan on|off                LAN access (keys required from the network)
  ik-local-ai-cli provider lan remove                undo the Windows setup (administrator prompt)
  ik-local-ai-cli provider local-key on|off          also require a key on this computer

Settings changed here apply when the UI or `--headless` starts; the UI's Network & keys view
applies them at once. Every command takes --json. Exit codes: 0 done, 1 error, 2 usage.
"""
from __future__ import annotations

import argparse
import json
import sys

from . import lanwin, security
from .config import Context, is_wsl
from .idle import Settings


def _out(a, data, text: str) -> None:
    print(json.dumps(data, indent=1, default=str) if a.json else text)


def run(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="ik-local-ai-cli provider", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def cmd(parent, name, help_):
        p = parent.add_parser(name, help=help_)
        p.add_argument("--json", action="store_true")
        return p
    cmd(sub, "status", "security and network state")
    kp = sub.add_parser("key", help="API keys").add_subparsers(dest="sub", required=True)
    p = cmd(kp, "new", "generate a key")
    p.add_argument("name")
    p.add_argument("--value", default="", help=f"use this key instead of a generated one (>= {security.MIN_CUSTOM} chars)")
    cmd(kp, "list", "list keys")
    p = cmd(kp, "revoke", "revoke a key")
    p.add_argument("name")
    lp = sub.add_parser("lan", help="LAN access").add_subparsers(dest="sub", required=True)
    p = cmd(lp, "setup", "Windows forwarding + firewall (administrator)")
    p.add_argument("--allow", default="", help="firewall remote addresses (default: LocalSubnet or the saved list)")
    cmd(lp, "on", "turn LAN access on")
    cmd(lp, "off", "turn LAN access off")
    cmd(lp, "remove", "remove the Windows forwarding (administrator)")
    cmd(lp, "status", "LAN state")
    lk = sub.add_parser("local-key", help="require a key on this computer").add_subparsers(dest="sub", required=True)
    cmd(lk, "on", "require it")
    cmd(lk, "off", "don't")
    a = ap.parse_args(argv[1:] if argv[:1] == ["provider"] else argv)
    try:
        return _run(a)
    except (ValueError, OSError) as exc:
        print(json.dumps({"error": str(exc)}) if a.json else f"error: {exc}", file=sys.stderr)
        return 1


def _status(s: Settings) -> dict:
    ks = security.store()
    w = lanwin.status(s.lan_port)
    return {"keys": [{"id": k.id, "name": k.name, "hint": k.hint, "created": k.created, "last_used": k.last_used,
                      "uses": k.uses} for k in ks.keys],
            "lan_enabled": s.lan_enabled, "lan_port": s.lan_port, "gateway_port": lanwin.gateway_port(s.lan_port),
            "lan_allow": s.lan_allow, "require_key_local": s.require_key_local,
            "windows": {"available": w.available, "forward": w.forward, "firewall": w.firewall, "allow": w.allow,
                        "profiles": w.profiles, "addresses": [{"interface": i, "ip": ip, "category": c}
                                                              for i, ip, c in w.addresses], "error": w.error},
            "lan_urls": [f"http://{ip}:{s.lan_port}/v1" for _, ip, _ in w.addresses]}


def _run(a) -> int:
    s = Settings.load()
    if a.cmd == "status" or (a.cmd == "lan" and a.sub == "status"):
        d = _status(s)
        w = d["windows"]
        _out(a, d, f"API keys: {len(d['keys'])}" + "".join(f"\n  {k['name']:<20} {k['hint']}  used {k['uses']}×"
                                                         for k in d["keys"])
             + f"\nLAN access: {'on' if s.lan_enabled else 'off'} (port {s.lan_port}, allowed {s.lan_allow})"
             + (f"\nWindows: forwarding {'✔' if w['forward'] else '✖'}, firewall {'✔' if w['firewall'] else '✖'}"
                if w["available"] else f"\nWindows: {w['error']}")
             + "".join(f"\n  {u}" for u in d["lan_urls"] if s.lan_enabled)
             + f"\nKey required on this computer: {'yes' if s.require_key_local else 'no'}")
        return 0
    if a.cmd == "key":
        ks = security.store()
        if a.sub == "new":
            k, secret = ks.add(a.name, a.value)
            port = Context().cfg.provider_port
            _out(a, {"name": k.name, "id": k.id, "key": secret, "hint": k.hint},
                 f"API key for {k.name} (shown once, keep it safe):\n\n  {secret}\n\n"
                 f"Clients send it as 'Authorization: Bearer <key>' (Anthropic clients: 'x-api-key').\n"
                 f"This computer: http://127.0.0.1:{port}/v1" + (f"   network: port {s.lan_port}" if s.lan_enabled else ""))
            return 0
        if a.sub == "list":
            rows = [{"id": k.id, "name": k.name, "hint": k.hint, "created": k.created, "last_used": k.last_used,
                     "uses": k.uses} for k in ks.keys]
            _out(a, rows, "\n".join(f"{r['id']}  {r['name']:<20} {r['hint']}  created {r['created']}  "
                                    f"last used {r['last_used'] or 'never'} ({r['uses']}×)" for r in rows) or "no keys")
            return 0
        k = ks.revoke(a.name)
        note = ""
        if not ks.keys and (s.lan_enabled or s.require_key_local):
            s.lan_enabled = s.require_key_local = False
            s.save()
            note = "; that was the last key, so LAN access and the local key rule are off"
        _out(a, {"revoked": k.name, "id": k.id, "settings_off": bool(note)}, f"Revoked {k.name} ({k.hint}){note}")
        return 0
    if a.cmd == "local-key":
        if a.sub == "on" and not security.store().keys:
            raise ValueError("create a key first: ik-local-ai-cli provider key new NAME")
        s.require_key_local = a.sub == "on"
        s.save()
        _out(a, {"require_key_local": s.require_key_local},
             f"Key required on this computer: {'yes' if s.require_key_local else 'no'} (applies when the UI or headless starts)")
        return 0
    # lan
    if a.sub in ("setup", "remove", "on") and not is_wsl():
        raise ValueError("LAN access goes through Windows and needs WSL; not available on native Linux yet")
    if a.sub == "setup":
        if a.allow:
            if err := lanwin.valid_allow(a.allow):
                raise ValueError(err)
            s.lan_allow = a.allow
            s.save()
        print("Windows asks for administrator rights now (check the taskbar if no prompt appears)…", file=sys.stderr)
        err = lanwin.setup(s.lan_port, s.lan_allow)
        if err:
            raise ValueError(f"Windows setup: {err}")
        d = _status(s)
        _out(a, d["windows"], f"Windows forwarding {'ready' if d['windows']['forward'] and d['windows']['firewall'] else 'incomplete'}: "
             f"port {s.lan_port} -> 127.0.0.1:{lanwin.gateway_port(s.lan_port)} (allowed {s.lan_allow}, Private networks)")
        return 0 if d["windows"]["forward"] and d["windows"]["firewall"] else 1
    if a.sub == "remove":
        s.lan_enabled = False
        s.save()
        err = lanwin.remove(s.lan_port)
        if err:
            raise ValueError(f"Windows removal: {err}")
        _out(a, {"removed": True}, "Windows forwarding and firewall rule removed; LAN access is off.")
        return 0
    if a.sub == "on" and not security.store().keys:
        raise ValueError("create a key first: ik-local-ai-cli provider key new NAME")
    s.lan_enabled = a.sub == "on"
    s.save()
    w = lanwin.status(s.lan_port) if s.lan_enabled else None
    hint = "" if not w or w.ready else "\nWindows forwarding is not set up yet: ik-local-ai-cli provider lan setup"
    _out(a, {"lan_enabled": s.lan_enabled, "windows_ready": bool(w and w.ready)},
         f"LAN access: {'on' if s.lan_enabled else 'off'} (applies when the UI or headless starts){hint}")
    return 0
