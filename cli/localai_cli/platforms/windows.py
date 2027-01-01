"""Windows itself, without WSL2. Experimental.

Windows has no fork, no exec and no signals between processes. What replaces them here:

    a tied child     a job object that ends with this process ends everything in it
    end_group        Ctrl+Break to the child's console group; by force, the whole process tree
    become           the command runs as a child, and this process waits and passes its exit code on
"""
from __future__ import annotations

import ctypes as C
import msvcrt
import os
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import time
import winreg
from ctypes import wintypes as W
from pathlib import Path

import _winapi

from .base import WindowsDriver, output

_k32 = C.WinDLL("kernel32", use_last_error=True)
_nt = C.WinDLL("ntdll")
_shell = C.WinDLL("shell32", use_last_error=True)
_ip = C.WinDLL("iphlpapi")

QUERY, TERMINATE = 0x1000, 0x0001                    # process access: limited information, terminate
STILL_ACTIVE = 259
LOCK_AT = 0x7FFFFFFF                                 # high half of the locked byte's position: past any data, which stays readable


class _Overlapped(C.Structure):
    _fields_ = [("Internal", C.c_size_t), ("InternalHigh", C.c_size_t), ("Offset", W.DWORD), ("OffsetHigh", W.DWORD), ("hEvent", W.HANDLE)]


class _BasicLimits(C.Structure):
    _fields_ = [("PerProcessUserTimeLimit", C.c_int64), ("PerJobUserTimeLimit", C.c_int64), ("LimitFlags", W.DWORD),
                ("MinimumWorkingSetSize", C.c_size_t), ("MaximumWorkingSetSize", C.c_size_t), ("ActiveProcessLimit", W.DWORD),
                ("Affinity", C.c_size_t), ("PriorityClass", W.DWORD), ("SchedulingClass", W.DWORD)]


class _ExtendedLimits(C.Structure):
    _fields_ = [("Basic", _BasicLimits), ("IoInfo", C.c_uint64 * 6), ("ProcessMemoryLimit", C.c_size_t), ("JobMemoryLimit", C.c_size_t),
                ("PeakProcessMemoryUsed", C.c_size_t), ("PeakJobMemoryUsed", C.c_size_t)]


class _MemoryStatus(C.Structure):
    _fields_ = [("dwLength", W.DWORD), ("dwMemoryLoad", W.DWORD), ("ullTotalPhys", C.c_uint64), ("ullAvailPhys", C.c_uint64),
                ("rest", C.c_uint64 * 5)]


class _ProcessEntry(C.Structure):
    _fields_ = [("dwSize", W.DWORD), ("cntUsage", W.DWORD), ("pid", W.DWORD), ("heap", C.c_size_t), ("module", W.DWORD),
                ("threads", W.DWORD), ("parent", W.DWORD), ("priority", W.LONG), ("flags", W.DWORD), ("exe", W.WCHAR * 260)]


class _MemoryCounters(C.Structure):
    _fields_ = [("cb", W.DWORD), ("PageFaultCount", W.DWORD), ("PeakWorkingSetSize", C.c_size_t), ("WorkingSetSize", C.c_size_t),
                ("rest", C.c_size_t * 6)]


class _UnicodeString(C.Structure):
    _fields_ = [("Length", W.USHORT), ("MaximumLength", W.USHORT), ("Buffer", C.c_void_p)]


for _name, _args, _res in (
        ("OpenProcess", [W.DWORD, W.BOOL, W.DWORD], W.HANDLE), ("CloseHandle", [W.HANDLE], W.BOOL),
        ("TerminateProcess", [W.HANDLE, W.UINT], W.BOOL), ("GetCurrentProcess", [], W.HANDLE),
        ("GetExitCodeProcess", [W.HANDLE, C.POINTER(W.DWORD)], W.BOOL),
        ("GetProcessTimes", [W.HANDLE] + [C.POINTER(C.c_uint64)] * 4, W.BOOL),
        ("QueryFullProcessImageNameW", [W.HANDLE, W.DWORD, W.LPWSTR, C.POINTER(W.DWORD)], W.BOOL),
        ("K32GetProcessMemoryInfo", [W.HANDLE, C.POINTER(_MemoryCounters), W.DWORD], W.BOOL),
        ("CreateToolhelp32Snapshot", [W.DWORD, W.DWORD], W.HANDLE),
        ("Process32FirstW", [W.HANDLE, C.POINTER(_ProcessEntry)], W.BOOL), ("Process32NextW", [W.HANDLE, C.POINTER(_ProcessEntry)], W.BOOL),
        ("CreateJobObjectW", [C.c_void_p, W.LPCWSTR], W.HANDLE), ("AssignProcessToJobObject", [W.HANDLE, W.HANDLE], W.BOOL),
        ("SetInformationJobObject", [W.HANDLE, C.c_int, C.c_void_p, W.DWORD], W.BOOL),
        ("GenerateConsoleCtrlEvent", [W.DWORD, W.DWORD], W.BOOL),
        ("LockFileEx", [W.HANDLE, W.DWORD, W.DWORD, W.DWORD, W.DWORD, C.POINTER(_Overlapped)], W.BOOL),
        ("UnlockFileEx", [W.HANDLE, W.DWORD, W.DWORD, W.DWORD, C.POINTER(_Overlapped)], W.BOOL),
        ("CreateFileW", [W.LPCWSTR, W.DWORD, W.DWORD, C.c_void_p, W.DWORD, W.DWORD, W.HANDLE], W.HANDLE),
        ("ReadFile", [W.HANDLE, C.c_void_p, W.DWORD, C.POINTER(W.DWORD), C.POINTER(_Overlapped)], W.BOOL),
        ("GlobalMemoryStatusEx", [C.POINTER(_MemoryStatus)], W.BOOL), ("IsProcessorFeaturePresent", [W.DWORD], W.BOOL),
        ("LocalFree", [C.c_void_p], C.c_void_p)):
    getattr(_k32, _name).argtypes, getattr(_k32, _name).restype = _args, _res
_nt.NtQueryInformationProcess.argtypes = [W.HANDLE, C.c_int, C.c_void_p, W.ULONG, C.POINTER(W.ULONG)]
_shell.CommandLineToArgvW.argtypes, _shell.CommandLineToArgvW.restype = [W.LPCWSTR, C.POINTER(C.c_int)], C.POINTER(W.LPWSTR)
_ip.GetExtendedTcpTable.argtypes = [C.c_void_p, C.POINTER(W.DWORD), W.BOOL, W.ULONG, C.c_int, W.ULONG]
INVALID = W.HANDLE(-1).value

_job = None


def _end_children_with_me() -> None:
    """Put this process in a job object that ends all its processes when its last handle closes, which is when this process
    ends in any way. Children start in it by themselves."""
    global _job
    if _job:
        return
    job = _k32.CreateJobObjectW(None, None)
    limits = _ExtendedLimits()
    limits.Basic.LimitFlags = 0x2000                 # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if job and _k32.SetInformationJobObject(job, 9, C.byref(limits), C.sizeof(limits)) \
            and _k32.AssignProcessToJobObject(job, _k32.GetCurrentProcess()):
        _job = job                                   # never closed by us


class _Process:
    """A handle to a process; false when there is none (any more)."""

    def __init__(self, pid: int, access: int = QUERY) -> None:
        self.h = _k32.OpenProcess(access, False, pid) if pid > 0 else None

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        if self.h:
            _k32.CloseHandle(self.h)

    def __bool__(self) -> bool:
        code = W.DWORD()                             # a handle someone holds keeps an ended process findable
        return bool(self.h) and bool(_k32.GetExitCodeProcess(self.h, C.byref(code))) and code.value == STILL_ACTIVE

    def times(self) -> tuple[float, float]:
        """(when it started, seconds of processor time)"""
        t = [C.c_uint64() for _ in range(4)]
        if not _k32.GetProcessTimes(self.h, *map(C.byref, t)):
            return 0.0, 0.0
        return t[0].value / 1e7 - 11644473600, (t[2].value + t[3].value) / 1e7


def _family(pid: int) -> list[int]:
    """The process and everything it started, itself first."""
    snap, parents = _k32.CreateToolhelp32Snapshot(2, 0), {}
    if snap == INVALID:
        return [pid]
    try:
        e = _ProcessEntry(dwSize=C.sizeof(_ProcessEntry))
        more = _k32.Process32FirstW(snap, C.byref(e))
        while more:
            parents.setdefault(e.parent, []).append(e.pid)
            more = _k32.Process32NextW(snap, C.byref(e))
    finally:
        _k32.CloseHandle(snap)

    def born(p: int) -> float:
        with _Process(p) as h:
            return h.times()[0] if h.h else 0.0
    out = [pid]
    for p in out:                                    # grows while it runs
        # Windows gives numbers of ended processes to new ones: a child is never older than its parent
        out += [c for c in parents.get(p, []) if c not in out and born(c) >= born(p) > 0]
    return out


class Windows(WindowsDriver):
    id = "windows"
    label = "Windows"
    windows_tools = True
    installer = ".\\install.ps1"
    exe = ".exe"
    venv_bin = "Scripts"
    opencl = "OpenCL.dll"
    reuse_address = False            # here it would let two programs listen on the same port
    service = ".\\install.ps1 service {}"
    port_users = ("another ik-local-ai-cli, e.g. the background service (.\\install.ps1 service stop), or one in WSL: "
                  "its ports show up here too")
    editor_waits = False             # Notepad's can end at once when a window is open already
    exit_signals = (signal.SIGBREAK, signal.SIGTERM)         # SIGBREAK: Ctrl+Break, or the console window is closed

    def prepare(self) -> None:
        """Text files are UTF-8 here too. Python before 3.15 has to start in that mode, and what we start inherits it.
        And nothing we start outlives us: a program that is only just starting misses Ctrl+Break (end_group)."""
        os.environ["PYTHONUTF8"] = "1"
        _end_children_with_me()
        if not sys.flags.utf8_mode and sys.version_info < (3, 15):
            self.become([sys.executable, *sys.orig_argv[1:]])

    def graphics_cards(self) -> list[tuple[str, str, int]]:
        """(vendor:device, name, bytes of its own memory) of every display adapter."""
        rows = output(*self.powershell(
            "[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding $false; "
            "Get-ItemProperty 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}\\0*' -ErrorAction SilentlyContinue | "
            "ForEach-Object { 'M|' + $_.MatchingDeviceId + '|' + $_.'HardwareInformation.qwMemorySize' }; "
            "Get-CimInstance Win32_VideoController | ForEach-Object { 'C|' + $_.PNPDeviceID + '|' + $_.Name }")).splitlines()
        found = [(kind, f"{m[1]}:{m[2]}".lower(), rest) for r in rows for kind, dev, rest in [(r.split("|", 2) + ["", ""])[:3]]
                 if (m := re.search(r"VEN_([0-9A-F]{4})&DEV_([0-9A-F]{4})", dev, re.I))]
        memory = {pci: int(rest) for kind, pci, rest in found if kind == "M" and rest.isdigit()}
        return [(pci, rest, memory.get(pci, 0)) for kind, pci, rest in found if kind == "C"]

    def install_cmd(self, repo: Path, *args: str) -> list[str]:
        return ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(repo / "install.ps1"), *args]

    # ------------------------------------------------------------ processes --
    def spawn(self, group: bool = False, tied: bool = False) -> dict:
        if tied:
            _end_children_with_me()
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP if group else 0}

    def end_group(self, pid: int, kill: bool = False) -> None:
        with _Process(pid) as p:
            if not p:
                raise ProcessLookupError(f"no process {pid}")
        # without a common console there is no polite way
        if kill or not _k32.GenerateConsoleCtrlEvent(signal.CTRL_BREAK_EVENT, pid):
            for one in _family(pid):
                self.end(one, kill=True)

    def end(self, pid: int, kill: bool = False) -> None:
        with _Process(pid, TERMINATE) as p:
            if p.h:
                _k32.TerminateProcess(p.h, 1)

    def become(self, argv: list[str]) -> None:
        sys.stdout.flush()
        sys.stderr.flush()
        _end_children_with_me()
        for sig in (signal.SIGINT, signal.SIGBREAK):         # they reach the command too, which decides
            signal.signal(sig, lambda *_: None)
        rc = subprocess.Popen(argv).wait()
        raise SystemExit(rc - 2**32 if rc >= 2**31 else rc)

    def port_pids(self, port: int) -> list[int]:
        found: list[int] = []
        for family, row, at, owner in ((2, 24, 8, 20), (23, 56, 20, 52)):        # IPv4, IPv6: size of a row, where port and pid are
            size = W.DWORD(0)
            buf = None
            for _ in range(5):                       # it can grow between the two calls
                rc = _ip.GetExtendedTcpTable(buf, C.byref(size), False, family, 3, 0)        # 3: listeners with their process
                if rc != 122:                        # ERROR_INSUFFICIENT_BUFFER
                    break
                buf = C.create_string_buffer(size.value)
            if rc or buf is None:
                continue
            for i in range(int.from_bytes(buf.raw[:4], "little")):
                r = buf.raw[4 + i * row:4 + (i + 1) * row]
                if int.from_bytes(r[at:at + 2], "big") == port:
                    found.append(int.from_bytes(r[owner:owner + 4], "little"))
        return list(dict.fromkeys(found))

    def port_pid(self, port: int) -> int | None:
        return next(iter(self.port_pids(port)), None)

    def command(self, pid: int) -> list[str]:
        with _Process(pid) as p:
            if not p:
                return []
            exe, n = C.create_unicode_buffer(32768), W.DWORD(32768)
            path = exe.value if _k32.QueryFullProcessImageNameW(p.h, 0, exe, C.byref(n)) else ""
            size = W.ULONG()
            _nt.NtQueryInformationProcess(p.h, 60, None, 0, C.byref(size))       # 60: the command line, a UNICODE_STRING and its text
            buf = C.create_string_buffer(size.value or 1)
            args: list[str] = []
            if size.value and _nt.NtQueryInformationProcess(p.h, 60, buf, size, C.byref(size)) == 0:
                s = _UnicodeString.from_buffer(buf)
                line, count = C.wstring_at(s.Buffer, s.Length // 2) if s.Length else "", C.c_int()
                if line and (argv := _shell.CommandLineToArgvW(line, C.byref(count))):
                    args = [argv[i] for i in range(count.value)]
                    _k32.LocalFree(argv)
            return [*args, path]

    def started_at(self, pid: int) -> float:
        with _Process(pid) as p:
            return p.times()[0] if p else 0.0

    def usage(self, pid: int) -> tuple[float, float] | None:
        """With everything the process started: an engine runs as a child of its helper here (see become)."""
        ram = seconds = 0.0
        found = False
        for one in _family(pid):
            with _Process(one) as p:
                if not p:
                    continue
                found, m = True, _MemoryCounters(cb=C.sizeof(_MemoryCounters))
                if _k32.K32GetProcessMemoryInfo(p.h, C.byref(m), m.cb):
                    ram += m.WorkingSetSize / 2**30
                seconds += p.times()[1]
        return (ram, seconds) if found else None

    # ---------------------------------------------------------------- files --
    def folders(self) -> tuple[Path, Path, Path]:
        home = Path.home()
        local = Path(os.environ.get("LOCALAPPDATA") or home / "AppData/Local")
        return Path(os.environ.get("APPDATA") or home / "AppData/Roaming"), local, local

    def lock(self, fh, shared: bool = False, wait: bool = False) -> None:
        where = _Overlapped(OffsetHigh=LOCK_AT)
        flags = (0 if shared else 2) | (0 if wait else 1)
        if not _k32.LockFileEx(msvcrt.get_osfhandle(fh.fileno()), flags, 0, 1, 0, C.byref(where)):
            if C.get_last_error() in (33, 997):      # ERROR_LOCK_VIOLATION, ERROR_IO_PENDING
                raise BlockingIOError("another process has the lock")
            raise C.WinError(C.get_last_error())

    def unlock(self, fh) -> None:
        where = _Overlapped(OffsetHigh=LOCK_AT)
        _k32.UnlockFileEx(msvcrt.get_osfhandle(fh.fileno()), 0, 1, 0, C.byref(where))

    def replace(self, new: Path, old: Path) -> None:
        """Windows refuses while another program reads the old file, or a virus scanner the new one: try again for a moment."""
        end = time.time() + 5
        while True:
            try:
                return os.replace(new, old)
            except PermissionError:
                if time.time() > end:
                    raise
                time.sleep(0.02)

    def read_text(self, path: Path) -> str:
        """A file that others replace meanwhile: for a moment Windows then says "permission denied". Taken for a missing file,
        that would mean default settings or no API keys."""
        end = time.time() + 2
        while True:
            try:
                return path.read_text()
            except PermissionError:
                if time.time() > end:
                    raise
                time.sleep(0.005)

    def is_link(self, path: Path) -> bool:
        """Symbolic links and junctions, which Python doesn't count as links."""
        try:
            return os.lstat(path).st_reparse_tag in (stat.IO_REPARSE_TAG_SYMLINK, stat.IO_REPARSE_TAG_MOUNT_POINT)
        except OSError:
            return False

    def remove(self, path: Path) -> None:
        """As on Linux: also files marked read-only."""
        def again(call, name, _) -> None:
            os.chmod(name, stat.S_IWRITE)
            call(name)
        if path.is_dir() and not self.is_link(path):
            shutil.rmtree(path, **{"onexc" if sys.version_info >= (3, 12) else "onerror": again})
        else:
            try:
                path.unlink()
            except PermissionError:
                again(os.unlink, path, None)

    def append_to(self, path: Path):
        """Opened so that others can rename the file meanwhile, which a log that starts over needs."""
        h = _k32.CreateFileW(str(path), 0x80000000 | 0x0004, 7, None, 4, 0x80, None)      # read, append; share all; make it if needed
        if h == INVALID:
            raise C.WinError(C.get_last_error())
        return os.fdopen(msvcrt.open_osfhandle(h, os.O_APPEND), "a", encoding="utf-8", errors="replace")

    def point(self, link: Path, target: Path) -> None:
        """A junction: unlike a symbolic link, it needs no special rights. It is missing for a moment while it changes."""
        tmp = link.with_name(f".{link.name}.new")
        if os.path.lexists(tmp):
            tmp.unlink()
        _winapi.CreateJunction(str(Path(target).resolve()), str(tmp))
        if os.path.lexists(link):
            link.unlink()
        tmp.rename(link)

    def dir_size(self, path: Path) -> int:
        """Bytes in a folder or a file."""
        if path.is_file():
            return path.stat().st_size
        total = 0
        for d, _, files in os.walk(path):
            for f in files:
                try:
                    total += os.stat(os.path.join(d, f)).st_size
                except OSError:
                    continue
        return total

    def open_direct(self, path: Path) -> tuple[int, bool]:
        """(file, whether it is read without the system's cache)"""
        for flags in (0x20000000, 0x10000000):       # FILE_FLAG_NO_BUFFERING, FILE_FLAG_RANDOM_ACCESS
            h = _k32.CreateFileW(str(path), 0x80000000, 7, None, 3, flags, None)
            if h != INVALID:
                return msvcrt.open_osfhandle(h, os.O_RDONLY | os.O_BINARY), flags == 0x20000000
        raise C.WinError(C.get_last_error())

    def read_at(self, fd: int, buf, offset: int) -> int:
        got, where = W.DWORD(), _Overlapped(Offset=offset & 0xFFFFFFFF, OffsetHigh=offset >> 32)
        view = C.c_char.from_buffer(buf)
        try:
            if not _k32.ReadFile(msvcrt.get_osfhandle(fd), C.addressof(view), len(buf), C.byref(got), C.byref(where)):
                if C.get_last_error() != 38:         # ERROR_HANDLE_EOF
                    raise C.WinError(C.get_last_error())
        finally:
            del view
        return got.value

    # -------------------------------------------------------------- machine --
    def libc(self):
        return C.CDLL("ucrtbase")

    def mem_gib(self) -> tuple[float, float]:
        m = _MemoryStatus(dwLength=C.sizeof(_MemoryStatus))
        _k32.GlobalMemoryStatusEx(C.byref(m))
        return m.ullAvailPhys / 2**30, m.ullTotalPhys / 2**30

    def cpu(self) -> tuple[str, list[str]]:
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                name = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except OSError:
            name = ""
        return name, [flag for n, flag in ((39, "avx"), (40, "avx2"), (41, "avx512f")) if _k32.IsProcessorFeaturePresent(n)]

    def cores(self) -> int:
        return os.cpu_count() or 1

    # -------------------------------------------------------------- desktop --
    def editor(self) -> list[str]:
        own = os.environ.get("VISUAL") or os.environ.get("EDITOR") or "notepad.exe"
        return [own] if os.path.isfile(own) else [w.strip('"') for w in shlex.split(own, posix=False)]

    def desktop_path(self, path: str) -> str:
        return path

    def open(self, target: str) -> bool:
        """Through the Explorer that is running already: a browser started by us would end with us."""
        try:
            subprocess.Popen(["explorer.exe", target], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
        except OSError:
            return False

    def copy(self, text: str) -> bool:
        try:
            subprocess.run(["clip.exe"], input=text.encode("utf-16-le"), timeout=5, check=True)
            return True
        except (OSError, subprocess.SubprocessError):
            return False
