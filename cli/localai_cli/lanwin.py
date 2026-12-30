"""LAN access through Windows (WSL): forward a Windows port to the provider's LAN gateway.

Inside WSL every server stays on 127.0.0.1. WSL's localhost forwarding makes a port that
listens on 127.0.0.1 in WSL reachable on Windows' 127.0.0.1 [ref: wsl-networking]. A Windows
port proxy then listens on all of Windows' addresses on the LAN port and connects to that
loopback port [ref: netsh-portproxy], and a firewall rule admits the local subnet on Private
networks only.

    LAN device -> Windows 0.0.0.0:<lan_port> (portproxy) -> Windows 127.0.0.1:<lan_port + 1>
               -> (WSL localhost forwarding) -> WSL 127.0.0.1:<lan_port + 1> = LAN gateway (keys required)

The Windows part needs an administrator once (a UAC prompt from the UI or CLI). After that the
UI turns LAN access on and off by opening and closing the gateway: with the gateway closed,
the forward leads nowhere and connections are refused.
"""
from __future__ import annotations

import base64
import ipaddress
import json
import subprocess
from dataclasses import dataclass, field

from .platforms import HOST

RULE = "ik-local-ai LAN {port}"
DEFAULT_LAN_PORT = 18748              # the port devices use; the gateway listens on DEFAULT_LAN_PORT + 1


def gateway_port(lan_port: int) -> int:
    return lan_port + 1


@dataclass
class WinStatus:
    available: bool = False           # running under WSL with powershell.exe reachable
    forward: bool = False             # portproxy 0.0.0.0:<lan> -> 127.0.0.1:<lan+1>
    firewall: bool = False            # inbound rule for <lan>, enabled
    allow: str = ""                   # the rule's remote addresses
    profiles: str = ""                # the rule's network profiles
    addresses: list[tuple[str, str, str]] = field(default_factory=list)   # (interface, ip, network category)
    error: str = ""

    @property
    def ready(self) -> bool:
        return self.forward and self.firewall

    @property
    def urls(self) -> list[str]:
        return [ip for _, ip, _ in self.addresses]


def _ps(script: str, timeout: float = 30) -> subprocess.CompletedProcess:
    # Windows answers in its console code page unless told otherwise, and reports progress as XML on stderr
    script = ("$ProgressPreference = 'SilentlyContinue'\n"
              "try { [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding $false } catch {}\n" + script)
    enc = base64.b64encode(script.encode("utf-16-le")).decode()
    r = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand", enc],
                       capture_output=True, encoding="utf-8", errors="replace", timeout=timeout, stdin=subprocess.DEVNULL)
    r.stdout = r.stdout.lstrip("\ufeff")
    r.stderr = "\n".join(ln for ln in r.stderr.splitlines() if not ln.startswith(("#< CLIXML", "<Objs")))
    return r


def status(lan_port: int) -> WinStatus:
    st = WinStatus()
    if HOST.id != "wsl":
        st.error = "not running under WSL: LAN access through Windows is not available"
        return st
    script = f"""
$ErrorActionPreference = 'SilentlyContinue'
$fw = Get-NetFirewallRule -DisplayName '{RULE.format(port=lan_port)}'
$addr = ($fw | Get-NetFirewallAddressFilter).RemoteAddress -join ','
$ips = Get-NetIPAddress -AddressFamily IPv4 | Where-Object {{ $_.PrefixOrigin -in 'Dhcp','Manual' -and $_.InterfaceAlias -notlike 'vEthernet*' -and $_.IPAddress -notlike '169.254.*' }} |
  ForEach-Object {{ @{{ if = $_.InterfaceAlias; ip = $_.IPAddress; cat = [string](Get-NetConnectionProfile -InterfaceAlias $_.InterfaceAlias).NetworkCategory }} }}
@{{ proxy = (netsh interface portproxy show v4tov4 | Out-String); fw = [bool]($fw | Where-Object {{ $_.Enabled -eq 'True' }});
   allow = $addr; profiles = [string]$fw.Profile; ips = @($ips) }} | ConvertTo-Json -Compress -Depth 4
"""
    try:
        r = _ps(script)
        data = json.loads(r.stdout.strip() or "{}")
    except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
        st.error = f"cannot ask Windows: {exc}"
        return st
    st.available = True
    gw = gateway_port(lan_port)
    for line in (data.get("proxy") or "").splitlines():
        parts = line.split()
        if len(parts) == 4 and parts[0] in ("0.0.0.0", "*") and parts[1] == str(lan_port) \
                and parts[2] in ("127.0.0.1", "localhost") and parts[3] == str(gw):
            st.forward = True
    st.firewall = bool(data.get("fw"))
    st.allow, st.profiles = data.get("allow") or "", data.get("profiles") or ""
    for x in data.get("ips") or []:
        if isinstance(x, dict) and x.get("ip"):
            st.addresses.append((x.get("if", ""), x["ip"], x.get("cat", "")))
    return st


def effective(settings) -> tuple[bool, bool]:
    """(LAN open, key required on this computer) from Settings; IK_LAN / IK_REQUIRE_KEY_LOCAL (0/1) override
    them for one process (tuning trials turn both off on their test ports)."""
    import os

    def env(name: str, default: bool) -> bool:
        v = os.environ.get(name, "")
        return default if v == "" else v.lower() in ("1", "true", "on", "yes")
    return env("IK_LAN", settings.lan_enabled), env("IK_REQUIRE_KEY_LOCAL", settings.require_key_local)


def apply(router, settings) -> str | None:
    """Bring a running provider in line with the security settings. Returns a problem or None."""
    lan, need_key = effective(settings)
    router.require_key_local = need_key
    if not lan:
        router.close_lan()
        return None
    if HOST.id != "wsl":
        router.close_lan()
        return "LAN access goes through Windows and needs WSL; on native Linux it is not available yet"
    return router.open_lan(gateway_port(settings.lan_port))


def _elevated(script: str, timeout: float = 180) -> str | None:
    """Run a script as administrator (Windows shows a UAC prompt). Returns an error or None."""
    enc = base64.b64encode(script.encode("utf-16-le")).decode()
    outer = (f"$p = Start-Process powershell -Verb RunAs -Wait -PassThru -WindowStyle Hidden "
             f"-ArgumentList '-NoProfile','-NonInteractive','-EncodedCommand','{enc}'; exit $p.ExitCode")
    try:
        r = _ps(outer, timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"could not run the Windows step: {exc}"
    if r.returncode != 0:
        msg = (r.stderr or r.stdout).strip().splitlines()
        if any("canceled by the user" in m.lower() or "cancelled by the user" in m.lower() for m in msg):
            return "the administrator prompt was declined"
        return msg[-1] if msg else f"the Windows step failed (exit {r.returncode})"
    return None


def valid_allow(text: str) -> str | None:
    """Why this isn't a list of firewall addresses, or None."""
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if not parts:
        return "give at least one address"
    for p in parts:
        if p == "LocalSubnet":
            continue
        try:
            if "-" in p:
                a, b = p.split("-", 1)
                ipaddress.IPv4Address(a.strip())
                ipaddress.IPv4Address(b.strip())
            else:
                ipaddress.IPv4Network(p, strict=False)
        except ValueError:
            return f"'{p}' is not an IPv4 address, range or subnet"
    return None


def setup(lan_port: int, allow: str = "LocalSubnet") -> str | None:
    """Once, as administrator: the port proxy and a firewall rule (Private networks, `allow` remote addresses)."""
    if err := valid_allow(allow):          # it goes into a script that runs as administrator
        return err
    lan_port = int(lan_port)
    gw = gateway_port(lan_port)
    allow_list = ",".join(f"'{a.strip()}'" for a in allow.split(",") if a.strip()) or "'LocalSubnet'"
    script = f"""
$ErrorActionPreference = 'Stop'
netsh interface portproxy delete v4tov4 listenaddress=0.0.0.0 listenport={lan_port} | Out-Null
netsh interface portproxy add v4tov4 listenaddress=0.0.0.0 listenport={lan_port} connectaddress=127.0.0.1 connectport={gw}
if ($LASTEXITCODE -ne 0) {{ exit 2 }}
Remove-NetFirewallRule -DisplayName '{RULE.format(port=lan_port)}' -ErrorAction SilentlyContinue
New-NetFirewallRule -DisplayName '{RULE.format(port=lan_port)}' -Direction Inbound -Protocol TCP -LocalPort {lan_port} `
  -Action Allow -Profile Private -RemoteAddress @({allow_list}) | Out-Null
exit 0
"""
    return _elevated(script)


def remove(lan_port: int) -> str | None:
    script = f"""
netsh interface portproxy delete v4tov4 listenaddress=0.0.0.0 listenport={lan_port} | Out-Null
Remove-NetFirewallRule -DisplayName '{RULE.format(port=lan_port)}' -ErrorAction SilentlyContinue
exit 0
"""
    return _elevated(script)
