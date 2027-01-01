"""What the engines' helper programs share (engines/<id>/helpers/engine.py; contract: engines/README.md).

A helper is a subclass of Helper with one `cmd_<command>` method per command. The CLI runs it with the settings in the
environment. It also works on its own: what the environment doesn't say comes from config.toml and gpus.toml.
Standard library only, because a helper started by hand runs with the system's Python.
"""
from __future__ import annotations

import sys

if sys.version_info < (3, 11):
    raise SystemExit("error: this needs Python 3.11 or newer; the CLI's own one is cli/.venv/bin/python")

import hashlib
import inspect
import math
import os
import re
import shlex
import shutil
import subprocess
import time
import urllib.request
import zipfile
from http.client import HTTPException
from pathlib import Path

from . import activity, enginelog, patches
from .config import CLI_DIR, DATA_DIR, Context, Gpu, load_gpus, load_user_config
from .platforms import HOST

HANDED_OVER = ("PORT", "HOST", "MODELS_DIR", "GPU_VENDOR", "GPU_ARCH", "GPU_PCI", "GPU_NTH", "GPU_NAME")


# --------------------------------------------------------------- messages --
def log(text: str) -> None:
    print(f"\033[1;34m==>\033[0m {text}", flush=True)


def warn(text: str) -> None:
    print(f"\033[1;33mWARN:\033[0m {text}", file=sys.stderr, flush=True)


class Fail(Exception):
    """Ends the helper with this message."""


# --------------------------------------------------------------- settings --
def setting(name: str, default: object = "") -> str:
    """A setting from the environment. An empty one counts as not set."""
    return os.environ.get(name) or str(default)


def executable(path: Path | str) -> bool:
    return os.path.isfile(path) and os.access(path, os.X_OK)


def words(text: str) -> list[str]:
    """EXTRA_ARGS and the like: flags separated by spaces."""
    return text.split()


# --------------------------------------------------------------- commands --
def run(*cmd: object, cwd: Path | None = None, env: dict[str, str] | None = None, fail: str = "") -> None:
    """Run a command that prints for itself. When it fails, the helper ends: with the message `fail`, or else with the
    command's exit code, because it said why."""
    try:
        rc = subprocess.run([str(c) for c in cmd], cwd=cwd, env=env).returncode
    except OSError as exc:
        raise Fail(f"cannot run {cmd[0]}: {exc}") from None
    if rc and fail:
        raise Fail(fail)
    if rc:
        raise SystemExit(rc if rc > 0 else 128 - rc)


def ok(*cmd: object) -> bool:
    """Run a command quietly; whether it worked."""
    try:
        return subprocess.run([str(c) for c in cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    except OSError:
        return False


def read(*cmd: object, failed_too: bool = False) -> str:
    """What a command prints ("" when it isn't there or fails, unless failed_too)."""
    try:
        r = subprocess.run([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, errors="replace")
    except OSError:
        return ""
    return r.stdout.strip() if r.returncode == 0 or failed_too else ""


def http_get(url: str, timeout: float = 15) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def latest_release(releases: str) -> str:
    """The tag of a GitHub project's newest release (`releases`: its releases page). Through the redirect, not the API,
    which refuses after some requests."""
    try:
        with urllib.request.urlopen(urllib.request.Request(f"{releases}/latest", method="HEAD"), timeout=30) as r:
            return r.url.rpartition("/tag/")[2]
    except OSError as exc:
        raise Fail(f"could not ask {releases} for the latest version: {exc}") from None


def prebuilt(url: str, into: Path, size: int = 0, sha256: str = "", missing: str = "") -> None:
    """Download a release archive (.zip or .tar.gz), check it and unpack it into a folder, without the archive's own top
    folder. An interrupted download goes on where it stopped."""
    name, into = url.rpartition("/")[2], Path(into)
    into.mkdir(parents=True, exist_ok=True)
    f = into.parent / "downloads" / name
    f.parent.mkdir(exist_ok=True)
    log(f"Downloading {name}" + (f" ({size >> 20} MiB)" if size else ""))
    if subprocess.run(["curl", "-fL", "--retry", "3", "--retry-delay", "3", "-C", "-", "-o", str(f), url]).returncode:
        raise Fail(missing or f"could not download {url}")
    have = f.stat().st_size
    with open(f, "rb") as fh:
        digest = hashlib.file_digest(fh, "sha256").hexdigest() if sha256 else ""
    wrong = (f"{have} bytes, the release lists {size}" if size and have != size else "sha256 mismatch" if digest != sha256 else "")
    if wrong:
        f.unlink()
        raise Fail(f"{name}: {wrong}; run install again")
    if sha256:
        log("  sha256 ok")
    else:
        warn(f"  {name}: GitHub gave no checksum (API unreachable or an old release); only the archive was checked")
    try:
        if name.endswith(".zip"):
            with zipfile.ZipFile(f) as z:
                tops = {n.partition("/")[0] for n in z.namelist()}
                strip = len(tops.pop()) + 1 if len(tops) == 1 and all("/" in n for n in z.namelist()) else 0
                for i in z.infolist():
                    i.filename = i.filename[strip:]
                    if i.filename:
                        z.extract(i, into)
        elif subprocess.run(["tar", "-xzf", str(f), "-C", str(into), "--strip-components=1"]).returncode:
            raise zipfile.BadZipFile
    except zipfile.BadZipFile:
        raise Fail(f"{name} is not a valid archive") from None
    finally:
        f.unlink()
    if not any(f.parent.iterdir()):
        f.parent.rmdir()


# ------------------------------------------------------------------ source --
def git_describe(d: Path, ref: str = "") -> str:
    return read("git", "-C", d, "describe", "--tags", "--always", *([ref] if ref else []))


def git_checkout(url: str, d: Path, ref: str) -> None:
    """Clone (blobless) or fetch, then check out a tag, branch or commit.
    ENGINE_SEED = an older checkout whose history is copied instead of downloaded."""
    git = ("git", "-C", d)
    seed = Path(setting("ENGINE_SEED", "/nonexistent"))
    if not (d / ".git").is_dir():
        d.mkdir(parents=True, exist_ok=True)
        if (seed / ".git").is_dir():
            log(f"Copying the git history of {seed}")
            shutil.copytree(seed / ".git", d / ".git", symlinks=True)
        else:
            log(f"Cloning {url} into {d}")
            run("git", "init", "--quiet", d)                 # not `git clone`: the folder may already hold a build folder
            run(*git, "remote", "add", "origin", url)
            run(*git, "config", "remote.origin.promisor", "true")
            run(*git, "config", "remote.origin.partialclonefilter", "blob:none")
    run(*git, "fetch", "--quiet", "--tags", "--force", "origin")
    if ok(*git, "show-ref", "--verify", "--quiet", f"refs/remotes/origin/{ref}"):
        run(*git, "checkout", "--quiet", "--force", "-B", ref, f"origin/{ref}")                       # branch: track it
    else:
        run(*git, "-c", "advice.detachedHead=false", "checkout", "--quiet", "--force", ref)           # tag / commit
    # a new or copied checkout has no files yet; an existing one keeps your local changes
    if read(*git, "ls-files", "--deleted"):
        run(*git, "checkout", "--quiet", "--force", "--", ".")


def apply_patches(d: Path, engine: str) -> None:
    """Apply the engine's [[patch]] entries for this platform and GPU (patches.py picks them) and record their ids in
    .ik-patches. Fails when one doesn't fit."""
    if "IK_PATCHES" in os.environ:
        wanted = os.environ["IK_PATCHES"]
    else:                                                    # run by hand, without the CLI
        ctx = Context()
        wanted = patches.env(ctx, ctx.engines[engine])["IK_PATCHES"]
    record = d / patches.RECORD
    record.write_text("")
    for line in filter(None, wanted.splitlines()):
        pid, *files = line.split("\t")
        if any(ok("git", "-C", d, "apply", "--index", f) for f in files):
            how = "Applied"
        elif ok("git", "-C", d, "apply", "--3way", files[0]):          # the lines around the change moved: merge it like a commit
            how = "Merged"
        else:
            run("git", "-C", d, "reset", "--quiet", "--hard")
            record.write_text("")
            raise Fail(f"the optimization '{pid}' doesn't fit this version yet: choose another version, "
                       f"or build with it off (--without {pid})")
        with record.open("a") as fh:
            fh.write(pid + "\n")
        log(f"{how} optimization {pid}")


# ------------------------------------------------------------------- files --
def show_memory() -> None:
    if shutil.which("free"):
        run("free", "-g")
    else:
        log("RAM: {:.0f} GiB free of {:.0f} GiB".format(*HOST.mem_gib()))


def confirm(question: str) -> None:
    """Ends the helper unless the user agrees. YES=1 (-y on the command line) skips the question."""
    if os.environ.get("YES") == "1":
        return
    if not sys.stdin.isatty():
        raise Fail("refusing to delete without a terminal; re-run with -y")
    print(f"{question} [y/N] ", end="", flush=True)
    if sys.stdin.readline().strip().lower() != "y":
        raise Fail("aborted")


def safe_rm(*paths: Path) -> None:
    """Delete, but only inside the home folder and at least two levels deep, or inside this program's own folders, which
    can be on another drive. Never the home folder itself, and nothing because of an empty variable."""
    own = [d for d in (DATA_DIR, CLI_DIR.parent) if len(d.parts) > 1]
    for p in paths:
        if not str(p).strip() or str(p) == ".":
            raise Fail("safe_rm: empty path")
        if not os.path.lexists(p):
            continue
        real = Path(os.path.abspath(p))
        at_home = Path.home() in real.parents and len(real.relative_to(Path.home()).parts) >= 2
        if not at_home and not any(d in real.parents for d in own):
            raise Fail(f"safe_rm: refusing to delete '{real}' (outside $HOME/<dir>/<name>)")
        HOST.remove(p)
        log(f"Removed {p}")


def size_text(n: float) -> str:
    """1536 -> 1.5K, as `numfmt --to=iec` writes it."""
    units = iter(("", "K", "M", "G", "T"))
    unit = next(units)
    while n >= 1024:
        n, unit = n / 1024, next(units)
    return f"{math.ceil(n * 10) / 10:.1f}{unit}" if unit and n < 10 else f"{math.ceil(n)}{unit}"


def list_files(d: Path, *patterns: str, at_least: int = 0, shown_in: str = "") -> None:
    files = sorted({f for pat in patterns for f in d.glob(pat) if f.is_file()})
    for f in files:
        if f.stat().st_size > at_least:
            print(f"  {size_text(f.stat().st_size):>10} {shown_in}{f.relative_to(d)}")


def storage_report(*dirs: Path) -> None:
    for d in dirs:
        if d.exists():
            size = size_text(HOST.dir_size(d))
            print(f"  {size:>8}  {d}" + (f" -> {os.readlink(d)}" if d.is_symlink() else ""))
        else:
            print(f"  {'-':>8}  {d} (not downloaded)")
    log(f"Free space: {size_text(shutil.disk_usage(Path.home()).free)} for {Path.home()}")


# --------------------------------------------------------------- one engine --
class Helper:
    """Runs one engine. A subclass names it and adds its commands; `main` is the program."""
    id = ""
    commands: tuple[str, ...] = ()
    settings: tuple[str, ...] = ()       # what `start` hands over to the server in tmux
    default_port = 0

    def __init__(self) -> None:
        self.file = Path(inspect.getfile(type(self))).resolve()
        self.module_dir = self.file.parent.parent
        self.session = setting("SESSION", f"ik-{self.id}")
        self.log_dir = Path(setting("LOG_DIR", self.module_dir / "logs"))
        self.host = setting("HOST", "127.0.0.1")             # never expose an unauthenticated API on 0.0.0.0
        self.port = int(setting("PORT", self.default_port))
        self.cfg = load_user_config()
        self.models_dir = self.cfg.models_dir                # on the Linux disk, never /mnt/c (9P is slow)
        self.gpu = self._gpu()

    def _gpu(self) -> Gpu:
        """The selected card: what the CLI passes, else the one in gpus.toml."""
        gpus, selected = load_gpus()
        g = next((g for g in gpus if g.id == selected), Gpu("", "", "", arch=""))
        g.vendor, g.arch, g.pci = setting("GPU_VENDOR", g.vendor), setting("GPU_ARCH", g.arch), setting("GPU_PCI", g.pci)
        g.name, g.nth = setting("GPU_NAME", g.name), int(setting("GPU_NTH", g.nth))
        g.vram_gib = float(setting("GPU_VRAM_GIB", g.vram_gib))
        return g

    def src(self) -> Path:
        """Where the engine's source and build are: what the CLI passes, else the active side-by-side build
        (builds.py), else config.toml."""
        base = DATA_DIR / "engines" / self.id
        if given := setting("ENGINE_SRC"):
            return Path(given)
        if (base / "current").is_dir():
            return (base / "current").resolve()
        return Path(os.path.expanduser(self.cfg.engine_src.get(self.id) or base / "src"))

    # ------------------------------------------------------------ the card --
    @property
    def device_id(self) -> str:
        return self.gpu.pci.partition(":")[2].lower()

    def nth(self, found: list[str]) -> str:
        """Cards of the same model share a PCI id; GPU_NTH says which of them is meant. "" when none was found, and
        the runtime's default is used."""
        return (found[self.gpu.nth] if self.gpu.nth < len(found) else found[0]) if found else ""

    def cuda_index(self) -> str:
        """nvidia-smi lists cards in PCI bus order, the same order as CUDA with CUDA_DEVICE_ORDER=PCI_BUS_ID.
        pci.device_id is 0x<device><vendor>."""
        if not self.device_id:
            return ""
        rows = [r.split(",") for r in read("nvidia-smi", "--query-gpu=index,pci.device_id", "--format=csv,noheader").splitlines()]
        return self.nth([r[0].strip() for r in rows if len(r) == 2 and r[1].strip().lower().startswith(f"0x{self.device_id}")])

    def hip_index(self, nodes: Path = Path("/sys/class/kfd/kfd/topology/nodes")) -> str:
        """ROCm numbers the GPU nodes of the KFD topology in node order (CPU nodes have gpu_id 0). device_id there is
        decimal. Native Linux only: WSL has no KFD topology."""
        if not self.device_id or not nodes.is_dir():
            return ""
        cards = []
        for n in sorted((d for d in nodes.iterdir() if d.name.isdigit()), key=lambda d: int(d.name)):
            try:
                if (n / "gpu_id").read_text().strip() != "0":
                    cards.append(re.search(r"(?m)^device_id (\d+)", (n / "properties").read_text()))
            except OSError:
                continue
        return self.nth([str(i) for i, m in enumerate(cards) if m and int(m[1]) == int(self.device_id, 16)])

    def vulkan_index(self) -> str:
        found, index = [], ""
        for line in read("vulkaninfo", "--summary").splitlines() if self.device_id else []:
            if m := re.match(r"GPU(\d+):", line):
                index = m[1]
            elif re.search(rf"deviceid *= *0x{self.device_id}", line, re.I):
                found.append(index)
        return self.nth(found)

    def pin_card(self) -> None:
        """Show CUDA or HIP programs only the selected card. One that the user already chose stays."""
        if self.gpu.vendor == "nvidia":
            os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        name, index = {"nvidia": ("CUDA_VISIBLE_DEVICES", self.cuda_index), "amd": ("HIP_VISIBLE_DEVICES", self.hip_index)}.get(
            self.gpu.vendor, ("", str))
        if found := index():
            os.environ[name] = setting(name, found)

    @staticmethod
    def intel_driver() -> None:
        """Load only Intel's current Level Zero driver. Ubuntu's package also installs the one for older cards, which
        crashes every Level Zero program under WSL2."""
        os.environ["ZE_ENABLE_ALT_DRIVERS"] = setting("ZE_ENABLE_ALT_DRIVERS", "libze_intel_gpu.so.1")

    @staticmethod
    def intel_debug_key(key: str, value: str) -> None:
        """Set a debug key of Intel's driver; one that is already set stays, and an empty value sets nothing. Intel can
        change or drop these keys: test them again after a driver update."""
        if value:
            os.environ["NEOReadDebugKeys"] = "1"
            os.environ[key] = setting(key, value)

    # ---------------------------------------------------------- the server --
    def info(self) -> dict[str, object]:
        """What `info` prints: PORT HOST SESSION ENGINE_DIR BIN MODEL_DIRS LOG_FILE MODEL."""
        raise NotImplementedError

    @property
    def where(self) -> str:
        """Where `start` leaves the server, for people."""
        return f"port {self.port}" if HOST.id == "windows" else f"tmux '{self.session}' / port {self.port}"

    def base_info(self) -> dict[str, object]:
        return {"PORT": self.port, "HOST": self.host, "SESSION": self.session, "LOG_FILE": self.log_dir / "server.log"}

    def cmd_info(self) -> None:
        for k, v in self.info().items():
            print(f"{k}={v}")

    def _tmux(self, *args: str) -> bool:
        return ok("tmux", *args, "-t", self.session)

    def _engine_pids(self) -> list[int]:
        """The processes on the port that run from this engine's folders. The port may as well belong to another program
        of the user, which must never be stopped."""
        info = self.info()
        dirs = {f"{self.file.parent}{os.sep}", f"{DATA_DIR / 'engines' / self.id}{os.sep}"}
        dirs |= {f(str(info[k])) for k in ("ENGINE_DIR", "BIN") if str(info[k]) for f in (str, os.path.realpath)}
        dirs = {os.path.normcase(d) for d in dirs}
        return [p for p in HOST.port_pids(self.port) if any(d in os.path.normcase(a) for a in HOST.command(p) for d in dirs)]

    def ui_pids(self) -> list[int]:
        """The processes on the port that belong to the terminal UI: its wake proxy holds the public port while the engine
        runs on PORT+1 or the model is unloaded. It owns that server, so a helper doesn't stop it."""
        return [p for p in HOST.port_pids(self.port) if "localai_cli" in " ".join(HOST.command(p)[:-1])]

    def _ui_note(self, pids: list[int]) -> None:
        warn(f"Port {self.port} is held by the local-ai terminal UI (pid {' '.join(map(str, pids))}), which manages this server.")
        warn("Stop it from the UI (Model profiles -> Stop) or quit the UI. FORCE=1 overrides (kills the UI).")

    def _wait(self, pids, seconds: float = 10) -> list[int]:
        """Until `pids()` is empty; what is left after that time."""
        end = time.time() + seconds
        while (left := pids()) and time.time() < end:
            time.sleep(0.5)
        return left

    def cmd_stop(self) -> None:
        """The tmux session from `start`, plus this engine's server if one still holds the port (a `serve` in another
        terminal). First politely, then by force."""
        ui, stopped = self.ui_pids(), False
        if ui and os.environ.get("FORCE") != "1":
            self._ui_note(ui)
            raise SystemExit(1)
        if self._tmux("has-session"):
            ok("tmux", "send-keys", "-t", self.session, "C-c")
            self._wait(self._engine_pids)
            self._tmux("kill-session")
            stopped = True

        def ours() -> list[int]:
            return [*self._engine_pids(), *self.ui_pids()]
        if ours():
            for p in ours():
                HOST.end(p)
            for p in self._wait(ours):
                HOST.end(p, kill=True)
            stopped = True
        log("Server stopped" if stopped else "Server was not running")
        if others := HOST.port_pids(self.port):
            warn(f"Port {self.port} is used by another program (pid {' '.join(map(str, others))}), which was left alone.")

    def stop_or_fail(self) -> None:
        """Before the engine is deleted."""
        try:
            self.cmd_stop()
        except SystemExit:
            raise Fail("nothing was removed: the server is still running") from None

    def cmd_start(self) -> None:
        """Run `serve` in a detached tmux session."""
        if ui := self.ui_pids():
            self._ui_note(ui)
            raise SystemExit(1)
        if self._tmux("has-session") or HOST.port_pids(self.port):
            raise Fail(f"already running on port {self.port} ({self.file.name} status / stop)")
        if not shutil.which("tmux"):
            raise Fail("start needs tmux; without it, use serve (in this terminal) or ik-local-ai-cli --headless")
        exports = "".join(f"export {k}={shlex.quote(os.environ[k])}; " for k in (*self.settings, *HANDED_OVER) if k in os.environ)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        q = lambda x: shlex.quote(str(x))
        run("tmux", "new-session", "-d", "-s", self.session,
            f"{exports} IK_ENGINE_LOGGED=1 {q(sys.executable)} {q(self.file)} serve 2>&1 | tee {q(self.log_dir / 'server.log')} | "
            f"PYTHONPATH={q(CLI_DIR)} {shlex.join(self._log_cmd('server'))}")
        log(f"Started in tmux session '{self.session}' -> http://{self.host}:{self.port}  (log: {self.log_dir}/server.log)")

    def cmd_restart(self) -> None:
        self.cmd_stop()
        time.sleep(1)
        self.cmd_start()

    def healthy(self) -> bool:
        try:
            http_get(f"http://{self.host}:{self.port}/health", timeout=5)
            return True
        except (OSError, HTTPException):
            return False

    def cmd_status(self) -> None:
        pids, ui = HOST.port_pids(self.port), self.ui_pids()
        if ui:
            log(f"Managed by the local-ai terminal UI (pid {' '.join(map(str, ui))}); engine on port {self.port + 1}")
        if shutil.which("tmux"):
            log(f"tmux session '{self.session}': {'running' if self._tmux('has-session') else 'not running'}")
        if not pids:
            log(f"Nothing listening on port {self.port}")
            return
        log(f"Listening on {self.host}:{self.port} (pid {' '.join(map(str, pids))})")
        for line in read("ps", "-o", "pid,etime,rss,cmd", "-p", ",".join(map(str, pids))).splitlines():
            print(f"  {line}"[:160])
        if self.healthy():
            log("Health: ok")
        else:
            warn("health check failed (still loading?)")

    # --------------------------------------------------------- the program --
    def _log_cmd(self, source: str) -> list[str]:
        """The command that passes its input on and also writes it to the engine log (enginelog.py)."""
        return [sys.executable, "-m", "localai_cli.enginelog", "tee", str(self.log_dir / enginelog.NAME), source]

    def _recorded(self, action: str, what: str, call) -> None:
        """Run by hand, a command that changes something writes its result to the activity log and its output to the
        engine log. When the CLI runs the helper, it does both itself."""
        if os.environ.get("IK_ACTIVITY_BY_CLI"):
            return call()
        tee = None
        if not os.environ.get("IK_ENGINE_LOGGED"):
            self.log_dir.mkdir(parents=True, exist_ok=True)
            os.environ["IK_ENGINE_LOGGED"] = "1"
            tee = subprocess.Popen(self._log_cmd(action), stdin=subprocess.PIPE, env={**os.environ, "PYTHONPATH": str(CLI_DIR)})
            for fd in (1, 2):
                os.dup2(tee.stdin.fileno(), fd)
            tee.stdin.close()
        rc = 1
        try:
            rc = self._exit_code(call)
        finally:
            print(f"=== {action} exited with code {rc}", flush=True)
            activity.record(action, what, engine=self.id, result="ok" if rc == 0 else f"failed({rc})", source="helper")
            if tee:
                null = os.open(os.devnull, os.O_WRONLY)
                for fd in (1, 2):
                    os.dup2(null, fd)                        # the pipe ends here, and the log writer with it
                tee.wait()
        raise SystemExit(rc)

    @staticmethod
    def _exit_code(call) -> int:
        try:
            call()
            return 0
        except Fail as exc:
            print(f"\033[1;31mERROR:\033[0m {exc}", file=sys.stderr, flush=True)
            return 1
        except SystemExit as exc:
            return exc.code if isinstance(exc.code, int) else 0 if exc.code is None else 1

    def _dispatch(self, args: list[str]) -> None:
        name, rest = args[0], args[1:]
        call = lambda: getattr(self, f"cmd_{name}")(*rest)
        what = {"install": rest[0] if rest else "latest", "uninstall": str(self.info()["ENGINE_DIR"]), "download": self.model_name()}.get(name)
        return call() if what is None else self._recorded(name, what, call)

    def model_name(self) -> str:
        return str(self.info()["MODEL"])

    @classmethod
    def main(cls) -> None:
        """`<command> [arguments]`. -y / --yes anywhere answers every question. Without a known command: the help."""
        HOST.prepare()
        sys.stdout.reconfigure(line_buffering=True)
        args = [a for a in sys.argv[1:] if a not in ("-y", "--yes")]
        if len(args) < len(sys.argv) - 1:
            os.environ["YES"] = "1"
        if not args or args[0] not in cls.commands:
            print(inspect.getmodule(cls).__doc__.strip())
            raise SystemExit(1)
        try:
            raise SystemExit(cls._exit_code(lambda: cls()._dispatch(args)))
        except KeyboardInterrupt:
            raise SystemExit(130) from None

