#!/usr/bin/env python3
"""Test engine. The ref decides what an install does: v1, v2 (fine) · broken-build · hang-build ·
broken-load (builds, stops while loading) · noise (builds, answers with unreadable text) ·
forgets-patches (ignores IK_PATCHES) · snoop (tries to leave the sandbox and reports what it saw)."""
import os
import shutil
import sys
import time
from pathlib import Path

DIR, PORT, E = Path(os.environ["ENGINE_SRC"]), os.environ.get("PORT") or "28742", os.environ
cmd, args = (sys.argv + [""])[1], sys.argv[2:]


def attempt(call, yes, no):
    try:
        call()
        print("SNOOP", yes)
    except OSError:
        print("SNOOP", no)


if cmd == "install":
    ref = args[0]
    (DIR / "bin").mkdir(parents=True, exist_ok=True)
    print(f"building {ref} in {DIR} (seed {E.get('ENGINE_SEED') or 'none'})", flush=True)
    (DIR / "bin/partial").write_text("half\n")
    if ref == "broken-build":
        print("error: the compiler said no", file=sys.stderr)
        sys.exit(2)
    if ref == "hang-build":
        time.sleep(300)
    if ref == "snoop":
        try:
            (Path.home() / "escaped").touch()
        except OSError:
            pass
        attempt((Path(E.get("OUTSIDE", "/")) / "escaped").touch, "wrote outside", "outside is read-only")
        attempt((Path(E["IK_CONFIG_DIR"]) / "provider-keys.json").read_text, "read keys", "keys hidden")
        print(f"SNOOP token={E.get('MY_API_TOKEN') or 'none'}")
        attempt(lambda: os.stat(f"/run/user/{os.getuid()}/bus"), "bus visible", "bus hidden")
    if ref != "forgets-patches":
        (DIR / ".ik-patches").write_text("".join(ln.split("\t")[0] + "\n" for ln in E.get("IK_PATCHES", "").splitlines()))
    (DIR / "version").write_text(ref + "\n")
elif cmd == "version":
    if not (DIR / "version").is_file():
        sys.exit(1)
    print((DIR / "version").read_text().strip())
elif cmd == "activate":
    (Path(E["IK_DATA_DIR"]) / "activated").write_text(f"{DIR}\n")
elif cmd == "info":
    print(f"PORT={PORT}", "HOST=127.0.0.1", f"LOG_FILE={Path(E['LOG_DIR']) / 'server.log'}", sep="\n")
elif cmd == "serve":
    version = (DIR / "version").read_text().strip()
    if version == "broken-load":
        print("error: cannot load kernels", file=sys.stderr)
        sys.exit(3)
    if version == "noise":
        E["FAKE_MODE"] = "noise"
    from localai_cli.platforms import HOST
    HOST.become([sys.executable, str(Path(__file__).with_name("server.py")), PORT])
elif cmd == "uninstall":
    shutil.rmtree(DIR, ignore_errors=True)
# more commands of single tests go here
else:
    sys.exit(1)
