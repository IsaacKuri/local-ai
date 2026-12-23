"""Network & keys view: LAN access on/off, the one-time Windows forwarding, API keys.

Inside WSL the provider and the LAN gateway listen on 127.0.0.1 only; Windows forwards the LAN
port to the gateway (lanwin.py). Turning LAN access on or off opens or closes the gateway, so it
needs no administrator after the one-time Windows setup. Keys: security.py.
"""
from __future__ import annotations

import contextlib
import shutil
import subprocess
import threading

from rich.text import Text

from . import lanwin, security
from .config import is_wsl
from .screens import ConfirmScreen, InputScreen
from .views import MenuPane


def copy_to_clipboard(text: str) -> bool:
    """Windows clipboard under WSL (clip.exe), else wl-copy / xclip when present."""
    for cmd in (["clip.exe"] if is_wsl() else []) + [["wl-copy"], ["xclip", "-selection", "clipboard"]]:
        cmd = cmd if isinstance(cmd, list) else [cmd]
        if shutil.which(cmd[0]):
            try:
                subprocess.run(cmd, input=text.encode("utf-16-le" if cmd[0] == "clip.exe" else "utf-8"),
                               timeout=5, check=True)
                return True
            except (OSError, subprocess.SubprocessError):
                continue
    return False


class NetworkMixin:
    """Mixed into the App: #net-menu and #net-detail."""

    net_win: lanwin.WinStatus | None = None
    _net_checking = False

    # ------------------------------------------------------------ state --
    def net_refresh_windows(self) -> None:
        if self._net_checking:
            return
        self._net_checking = True

        def run() -> None:
            st = lanwin.status(self.settings.lan_port)
            self._net_checking = False
            with contextlib.suppress(RuntimeError):         # the UI was closed meanwhile
                self._on_ui(self._net_set_status, st)
        threading.Thread(target=run, daemon=True).start()

    def _net_set_status(self, st: lanwin.WinStatus) -> None:
        self.net_win = st
        self.rebuild_menus()
        self.tick()

    def net_apply(self) -> None:
        if not self.router:
            return
        if problem := lanwin.apply(self.router, self.settings):
            self.notify(f"LAN access is not open: {problem}", severity="warning", timeout=10)
        self.rebuild_menus()
        self.tick()

    def _net_save(self) -> None:
        try:
            self.settings.save()
        except OSError as exc:
            self.notify(f"Could not save the settings: {exc}", severity="error")

    # ------------------------------------------------------------- menu --
    def network_view(self) -> MenuPane:
        return MenuPane("network", "net", 46, key=self.net_menu_key, build=self.build_network_menu, detail=self.network_detail,
                        act=self.network_action, opened=self.net_refresh_windows)

    def net_menu_key(self) -> tuple:
        ks = security.store()
        w = self.net_win
        return (self.settings.lan_enabled, self.settings.require_key_local, self.settings.lan_allow,
                bool(self.router and self.router.lan_port), len(self.provider_models), tuple((k.id, k.uses) for k in ks.keys),
                (w.ready, w.forward, w.firewall, tuple(w.addresses)) if w else None, self._net_checking)

    def build_network_menu(self) -> list:
        from textual.widgets.option_list import Option
        ks = security.store()
        w = self.net_win
        lan_on = bool(self.router and self.router.lan_port)
        local = Option(Text.assemble("  Require a key here too  ", ("ON", "bold green") if self.settings.require_key_local
                                     else ("OFF", "bold")), id="net:local")
        opts: list = [Option(Text("This computer", style="bold"), id="net:hdr:local", disabled=True),
                      Option(Text.assemble("  Model provider  ", (f"{len(self.provider_models)} models" if self.router
                                                                  else "not served here", "dim")), id="net:provider"),
                      local, None, Option(Text("Network access", style="bold"), id="net:hdr:lan", disabled=True)]
        if self.settings.lan_enabled and lan_on:
            lab = Text.assemble(("  ● LAN access  ", ""), ("ON", "bold green"))
        elif self.settings.lan_enabled:
            lab = Text.assemble(("  ● LAN access  ", ""), ("ON, not open", "bold yellow"))
        else:
            lab = Text.assemble(("  ○ LAN access  ", ""), ("OFF", "bold"))
        opts.append(Option(lab, id="net:lan"))
        if w is None:
            wl = Text("  ◫ Windows forwarding  checking…", style="dim")
        elif not w.available:
            wl = Text("  ◫ Windows forwarding  not available (WSL only)", style="dim")
        else:
            wl = Text.assemble("  ◫ Windows forwarding  ", ("ready", "green") if w.ready else ("not set up", "yellow"))
        opts.append(Option(wl, id="net:win"))
        opts.append(Option(Text(f"  ◌ Allowed devices  {self._allow_label()}"), id="net:allow"))
        opts += [None, Option(Text(f"API keys ({len(ks.keys)})", style="bold"), id="net:hdr:keys", disabled=True),
                 Option(Text("  ✚ New API key…"), id="net:new")]
        for k in ks.keys:
            opts.append(Option(Text.assemble("  • ", (f"{k.name[:18]:<18}", "bold"), f" {k.hint}  ",
                                             (f"used {k.uses}×" if k.uses else "unused", "dim")), id=f"net:key:{k.id}"))
        return opts

    def _allow_label(self) -> str:
        a = self.settings.lan_allow
        return "your subnet (LocalSubnet)" if a == "LocalSubnet" else a

    def _lan_urls(self) -> list[str]:
        w = self.net_win
        ips = [ip for _, ip, _ in w.addresses] if w else []
        return [f"http://{ip}:{self.settings.lan_port}/v1" for ip in ips]

    # ----------------------------------------------------------- detail --
    def network_detail(self, oid: str | None) -> Text:
        t = Text()
        ks = security.store()
        w = self.net_win
        lan_on = bool(self.router and self.router.lan_port)
        if oid == "net:provider":
            self._provider_detail(t)
        elif oid in (None, "net:lan", "net:win", "net:allow"):
            t.append("LAN access\n", style="bold")
            t.append("  Other devices on your network use the model provider through Windows. Every\n"
                     "  request from the network needs an API key; this computer keeps using\n"
                     f"  http://127.0.0.1:{self.ctx.cfg.provider_port}/v1.\n\n")
            t.append("  State     ")
            t.append("open\n" if lan_on else "closed\n", style="green" if lan_on else "")
            if w and w.available:
                t.append("  Windows   ")
                t.append(f"forwarding {'✔' if w.forward else '✖'}  firewall {'✔' if w.firewall else '✖'}"
                         + (f"  ({w.allow or '?'}, {w.profiles or '?'} networks)" if w.firewall else "") + "\n",
                         style="green" if w.ready else "yellow")
                for iface, ip, cat in w.addresses:
                    t.append(f"  Network   {iface}: {ip}  ({cat or '?'})", style="")
                    if cat and cat != "Private":
                        t.append("  ⚠ not Private: the firewall rule doesn't apply here", style="yellow")
                    t.append("\n")
            elif w and not w.available:
                t.append(f"  {w.error}\n", style="yellow")
            if lan_on and self._lan_urls():
                t.append("\nUse from another device\n", style="bold")
                for u in self._lan_urls():
                    t.append(f"  {u}\n", style="bold cyan")
                t.append("  OpenAI, Anthropic, Ollama and LM Studio clients: base URL above (Ollama and\n"
                         "  LM Studio: without /v1) and an API key as 'Authorization: Bearer <key>'\n"
                         "  ('x-api-key' for Anthropic clients).\n")
            if oid == "net:lan":
                t.append("\nEnter toggles LAN access. ", style="dim")
                if not (w and w.ready):
                    t.append("Turning it on first sets up the Windows forwarding\n(one administrator prompt).", style="dim")
            elif oid == "net:win":
                t.append("\nEnter: set up / remove / check again. Setup and removal show a Windows\n"
                         "administrator (UAC) prompt once; turning LAN access on and off later doesn't.\n", style="dim")
            elif oid == "net:allow":
                t.append("\nWhich devices the Windows firewall admits on the LAN port: your subnet, or a list\n"
                         "of addresses. Changing it runs the Windows setup again.\n", style="dim")
        elif oid == "net:new":
            t.append("New API key\n", style="bold")
            t.append("  A random key (ik-…, 256 bits) is generated, shown once and copied to the\n"
                     "  clipboard. Only its fingerprint is stored. Give each device or app its own key\n"
                     "  so you can revoke one without touching the others.\n")
        elif oid and oid.startswith("net:key:"):
            k = next((x for x in ks.keys if x.id == oid.split(":")[2]), None)
            if k:
                t.append(f"{k.name}\n", style="bold")
                t.append(f"  key        {k.hint}  (the full key was shown once, when it was made)\n"
                         f"  created    {k.created}\n  last used  {k.last_used or 'never'}  ({k.uses} requests)\n"
                         "\nEnter: revoke it (clients using it stop working at once).\n")
        elif oid == "net:local":
            t.append("Require a key on this computer\n", style="bold")
            t.append(f"  Off: apps on this computer use http://127.0.0.1:{self.ctx.cfg.provider_port}/v1 without a key.\n"
                     "  On: they must send a key too (protects against other programs and users on this\n"
                     "  machine). Some clients (Ollama apps) can't send one. The benchmark page keeps working.\n")
        if ks.failures:
            t.append(f"\nRejected requests: {ks.failures} (last: {ks.last_failure})\n", style="yellow")
        return t

    # ----------------------------------------------------------- actions --
    def _provider_detail(self, t: Text) -> None:
        r, st = self.router, self.manager.state
        t.append("Model provider\n", style="bold")
        if not r:
            t.append(f"  not served by this window: {self.provider_note}\n", style="yellow")
            return
        t.append(f"{r.url}\n", style="bold underline")
        t.append(f"requests {r.requests} · switches {r.switches} · running {r.inflight} · waiting {r.waiting}\n",
                 style="dim")
        if r.last_error:
            t.append(f"  last error: {r.last_error}\n", style="red")
        t.append("\nModels (ready presets)\n", style="bold")
        loaded = st.preset.id if st.owned and st.preset else None
        for e in self.provider_models:
            mark, style = ("●", "green") if e.preset.id == loaded and st.phase == "ready" else \
                          ("◐", "yellow") if e.preset.id == loaded else ("○", "")
            t.append(f"{mark} {e.id}\n", style=style or "bold")
            t.append(f"  {e.preset.name}\n", style="dim")
            t.append(f"  {e.base_model or e.model_name} · {e.engine.name}")
            t.append(" · text+image" if e.vision else " · text only", style="" if e.vision else "yellow")
            if e.support != "supported":
                t.append(f"  ({e.support})", style="yellow")
            t.append("\n")
        if not self.provider_models:
            t.append("  none yet: install an engine in Engine settings and download a model\n", style="yellow")
        t.append("\nClients send \"model\": \"<id>\" to the endpoint. A request for a model that isn't "
                 "loaded waits for running requests to finish, then the loaded model is swapped (one model "
                 "fits the GPU at a time). Only installed engines with downloaded models are listed. "
                 "Enter: rescan.", style="dim")

    def network_action(self, oid: str) -> None:
        if oid == "net:provider":
            self._invalidate_catalog()
            self._provider_scan_at = 0.0
            self.notify("Rescanning the models the provider offers…")
            self.tick()
        elif oid == "net:lan":
            self._net_toggle_lan()
        elif oid == "net:win":
            self._net_windows_menu()
        elif oid == "net:allow":
            self._net_allow()
        elif oid == "net:new":
            self._net_new_key()
        elif oid.startswith("net:key:"):
            self._net_revoke(oid.split(":")[2])
        elif oid == "net:local":
            self._net_toggle_local()

    def _net_toggle_lan(self) -> None:
        if self.settings.lan_enabled:
            self.settings.lan_enabled = False
            self._net_save()
            self.net_apply()
            self.notify("LAN access is off: the provider is reachable from this computer only.")
            return
        if not is_wsl():
            self.notify("LAN access goes through Windows and needs WSL; not available on native Linux yet.",
                        severity="warning")
            return
        if not security.store().keys:
            self.notify("Create an API key first (New API key…): the network always needs one.", severity="warning")
            return

        def turn_on() -> None:
            self.settings.lan_enabled = True
            self._net_save()
            self.net_apply()
            if self.router and self.router.lan_port:
                urls = ", ".join(self._lan_urls()) or f"port {self.settings.lan_port}"
                self.notify(f"LAN access is on: {urls} (API key required)", timeout=12)
        w = self.net_win
        if w and w.ready:
            turn_on()
        else:
            self._net_setup(then=turn_on)

    def _net_setup(self, then=None) -> None:
        body = Text.assemble(
            "Windows will ask for administrator rights once, to:\n\n",
            f"  • forward port {self.settings.lan_port} on all of Windows' network addresses to the\n"
            f"    provider's LAN gateway (127.0.0.1:{lanwin.gateway_port(self.settings.lan_port)}), and\n",
            f"  • allow port {self.settings.lan_port} in the firewall for {self._allow_label()}, on Private networks.\n\n",
            ("Nothing else changes; the provider keeps listening on 127.0.0.1 inside WSL. Later you turn\n"
             "LAN access on and off here without a prompt. Remove it with Windows forwarding → Remove.", "dim"))

        def go(r) -> None:
            if r != "go":
                return
            self.notify("Waiting for the Windows administrator prompt…", timeout=8)

            def run() -> None:
                err = lanwin.setup(self.settings.lan_port, self.settings.lan_allow)
                st = lanwin.status(self.settings.lan_port)
                self._on_ui(self._net_after_setup, err, st, then)
            threading.Thread(target=run, daemon=True).start()
        self.push_screen(ConfirmScreen("Set up LAN access in Windows", body,
                                       [("cancel", "Cancel", "bold"), ("go", "Continue (administrator prompt)", "bold green")]),
                         go)

    def _net_after_setup(self, err, st, then) -> None:
        self._net_set_status(st)
        if err:
            self.notify(f"Windows setup: {err}", severity="error", timeout=12)
        elif not st.ready:
            self.notify("Windows setup ran, but the forwarding or the firewall rule is missing; check again.",
                        severity="warning", timeout=12)
        elif then:
            then()
        else:
            self.notify("Windows forwarding is ready.")

    def _net_windows_menu(self) -> None:
        w = self.net_win
        items = [("check", "Check again", "")]
        if not (w and w.ready):
            items.insert(0, ("setup", "Set up (administrator prompt)", "green"))
        else:
            items += [("setup", "Set up again (administrator prompt)", ""),
                      ("remove", "Remove the forwarding and firewall rule (administrator prompt)", "red")]

        def done(r) -> None:
            if r == "check":
                self.net_win = None
                self.net_refresh_windows()
            elif r == "setup":
                self._net_setup()
            elif r == "remove":
                self.settings.lan_enabled = False
                self._net_save()
                self.net_apply()

                def run() -> None:
                    err = lanwin.remove(self.settings.lan_port)
                    st = lanwin.status(self.settings.lan_port)
                    self._on_ui(self._net_after_setup, err, st, lambda: self.notify("Windows forwarding removed."))
                threading.Thread(target=run, daemon=True).start()
        state = ("ready: the LAN port is forwarded and allowed in the firewall" if w and w.ready else
                 "not set up" if w and w.available else "unknown (not checked yet, or not WSL)")
        self.push_screen(ConfirmScreen("Windows forwarding", Text(f"Windows forwarding is {state}."),
                                       items + [("cancel", "Cancel", "")]), done)

    def _net_allow(self) -> None:
        def chosen(r) -> None:
            if r == "subnet":
                self._net_set_allow("LocalSubnet")
            elif r == "list":
                self.push_screen(InputScreen("Allowed devices", "IPv4 addresses or ranges, comma-separated "
                                             "(e.g. 192.168.1.20,192.168.1.21 or 192.168.1.0/24)",
                                             value="" if self.settings.lan_allow == "LocalSubnet" else self.settings.lan_allow,
                                             validate=lanwin.valid_allow), lambda v: v and self._net_set_allow(v))
        self.push_screen(ConfirmScreen("Allowed devices", Text(f"Now: {self._allow_label()}"),
                                       [("subnet", "Your subnet (any device on this network)", ""),
                                        ("list", "Only these addresses…", ""), ("cancel", "Cancel", "")]), chosen)

    def _net_set_allow(self, value: str) -> None:
        self.settings.lan_allow = value
        self._net_save()
        w = self.net_win
        if w and w.firewall:
            self._net_setup()            # rewrite the firewall rule with the new list
        else:
            self.rebuild_menus()
            self.tick()

    def _net_new_key(self) -> None:
        def named(name) -> None:
            if not name:
                return
            try:
                k, secret = security.store().add(name)
            except (ValueError, OSError) as exc:
                self.notify(str(exc), severity="error")
                return
            copied = copy_to_clipboard(secret)
            body = Text.assemble(("Your new API key for ", ""), (k.name, "bold"), ":\n\n", (f"  {secret}\n\n", "bold cyan"),
                                 ("Copied to the clipboard. " if copied else "Copy it now: "),
                                 "it is not shown again (only its fingerprint is kept).\n\n",
                                 ("In a client: base URL ", "dim"), (", ".join(self._lan_urls()) or
                                                                       f"http://127.0.0.1:{self.ctx.cfg.provider_port}/v1", "dim"),
                                 (", header 'Authorization: Bearer <key>'.", "dim"))
            self.push_screen(ConfirmScreen("API key created", body, [("ok", "Done", "bold")], wide=True), lambda r: None)
            self.rebuild_menus()
            self.tick()
        self.push_screen(InputScreen("New API key", "A name for the device or app that will use it",
                                     placeholder="laptop, phone, open-webui…",
                                     validate=lambda s: None if s and len(s) <= 40 else "1–40 characters"), named)

    def _net_revoke(self, kid: str) -> None:
        k = next((x for x in security.store().keys if x.id == kid), None)
        if not k:
            return
        last = len(security.store().keys) == 1 and (self.settings.lan_enabled or self.settings.require_key_local)

        def go(r) -> None:
            if r != "revoke":
                return
            security.store().revoke(kid)
            if last:
                self.settings.lan_enabled = False
                self.settings.require_key_local = False
                self._net_save()
                self.net_apply()
                self.notify("Last key revoked: LAN access and the local key requirement are off.", severity="warning")
            else:
                self.notify(f"Revoked {k.name}.")
            self.rebuild_menus()
            self.tick()
        self.push_screen(ConfirmScreen(f"Revoke {k.name}?", Text(
            f"{k.hint}, used {k.uses}×, last {k.last_used or 'never'}.\nClients using it stop working at once."
            + ("\n\nIt is the last key: LAN access and the local key requirement turn off." if last else "")),
            [("cancel", "Cancel", "bold"), ("revoke", "Revoke", "red")]), go)

    def _net_toggle_local(self) -> None:
        if not self.settings.require_key_local and not security.store().keys:
            self.notify("Create an API key first (New API key…).", severity="warning")
            return
        self.settings.require_key_local = not self.settings.require_key_local
        self._net_save()
        self.net_apply()
        self.notify("Apps on this computer now need an API key too." if self.settings.require_key_local
                    else "Apps on this computer no longer need a key.")
