"""The shipped engines, presets and helpers are consistent (no GPU and no installed engine needed)."""
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib

import pytest
from conftest import BASE, REPO, linux_only

from localai_cli.platforms import HOST

HELPERS = {p.parent.parent.name: p for p in sorted(REPO.glob("engines/*/helpers/engine.py"))}


def test_modules_load_without_warnings():
    env = {**os.environ, "PYTHONPATH": str(REPO / "cli"), "IK_ENGINES_DIR": ""}
    code = ("import json; from localai_cli.config import Context; c = Context(); "
            "print(json.dumps([c.warnings, {e.id: [e.isolated, [p.model for r in e.profiles for p in r.presets if p.model not in e.models]]"
            " for e in c.engines.values()}]))")
    warnings, engines = json.loads(subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout)
    assert warnings == [] and set(HELPERS) <= set(engines)
    assert all(not missing for _, missing in engines.values()), engines


@pytest.mark.parametrize("eid", HELPERS)
def test_helper_answers_without_an_install(eid):
    h = HELPERS[eid]
    assert os.access(h, os.X_OK)
    env = {**os.environ, "ENGINE_SRC": str(BASE / "nothing"), "LOG_DIR": str(BASE / "logs"), "GPU_VENDOR": "intel",
           "GPU_ARCH": "bmg-g21", "IK_ACTIVITY_BY_CLI": "1"}
    info = subprocess.run([sys.executable, h, "info"], env=env, capture_output=True, text=True, timeout=30)
    assert info.returncode == 0 and "PORT=" in info.stdout and "HOST=127.0.0.1" in info.stdout, info.stderr
    assert subprocess.run([sys.executable, h, "version"], env=env, capture_output=True, timeout=30).returncode != 0


def test_vllm_leaves_the_reserved_memory_free():
    def share(**kw):
        env = {**os.environ, "ENGINE_SRC": str(BASE / "nothing"), "GPU_VENDOR": "nvidia", "GPU_VRAM_GIB": "24", "MODEL_DIR": "/m/x", **kw}
        r = subprocess.run([sys.executable, HELPERS["vllm"], "args"], env=env, capture_output=True, text=True, timeout=30, check=True)
        return float(re.search(r"--gpu-memory-utilization (\S+)", r.stdout)[1])
    assert share() == 0.9 and share(IK_VRAM_RESERVE_MB="1024") == 0.9             # already leaves 2.4 GiB
    assert share(IK_VRAM_RESERVE_MB="6144") == 0.75 and share(GPU_UTIL="0.5", IK_VRAM_RESERVE_MB="6144") == 0.5


@pytest.mark.skipif(HOST.id != "wsl" or not shutil.which("bwrap"), reason="WSL with bubblewrap")
def test_strata_sees_the_intel_card_in_wsl(tmp_path):
    exe = tmp_path / "terminal/current/bin/strata"
    exe.parent.mkdir(parents=True)
    exe.write_text("#!/bin/sh\ncat /sys/class/drm/card0/device/vendor /sys/class/drm/card0/device/device\necho $ZE_ENABLE_ALT_DRIVERS $NEOReadDebugKeys $RebuildPrecompiledKernels\n")
    exe.chmod(0o755)
    env = {**os.environ, "STRATA_HOME": str(tmp_path), "LOG_DIR": str(tmp_path / "logs"), "GPU_VENDOR": "intel", "GPU_ARCH": "bmg-g21",
           "GPU_PCI": "8086:e211", "IK_ACTIVITY_BY_CLI": "1"}
    r = subprocess.run([sys.executable, HELPERS["strata"], "plan"], env=env, capture_output=True, text=True, timeout=30)
    # the last two: without them Strata loses the card after a few prompts [ref: m-strata-b60-crash]
    assert r.stdout.split()[-5:] == ["0x8086", "0xe211", "libze_intel_gpu.so.1", "1", "1"], r.stdout + r.stderr


def test_ram_limit_reaches_llama_cpp():
    h = HELPERS["llama-cpp"]

    def args(**kw):
        return subprocess.run([sys.executable, h, "args"], env={**os.environ, "ENGINE_SRC": "/x", "MODEL_FILE": "/m.gguf", **kw},
                              capture_output=True, text=True, check=True).stdout
    assert "--cache-ram" not in args() + args(IK_RAM_LIMIT_MB="43000")
    assert "--cache-ram 2048" in args(IK_RAM_LIMIT_MB="8192")


@linux_only
def test_first_checkout_and_seeded_checkout(tmp_path):
    """The folder may already hold a build folder, and a new version starts from the old one's history."""
    up, sh = tmp_path / "up", ["bash", "-ec"]
    env = {**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_ALLOW_PROTOCOL": "file"}
    subprocess.run([*sh, f"""git init -q -b main {up}; cd {up}; git config uploadpack.allowFilter true
      c() {{ git -c user.name=t -c user.email=t@example.invalid commit -qm x --allow-empty; }}
      echo 1 > f; git add f; c; git tag v1; echo 2 > f; git add f; c; git tag v2"""], env=env, check=True)
    def checkout(d, ref, **more):
        (d / "build").mkdir(parents=True, exist_ok=True)
        code = "import sys; from pathlib import Path; from localai_cli.helper import git_checkout as g; g(sys.argv[1], Path(sys.argv[2]), sys.argv[3])"
        subprocess.run([sys.executable, "-c", code, f"file://{up}", d, ref], cwd=REPO / "cli", env={**env, **more}, check=True)
        return (d / "f").read_text()
    a, b = tmp_path / "a", tmp_path / "b"
    assert [checkout(a, ref) for ref in ("v1", "v2", "v1")] == ["1\n", "2\n", "1\n"]
    assert [checkout(b, ref, ENGINE_SEED=str(a)) for ref in ("v1", "main")] == ["1\n", "2\n"] and (a / "f").read_text() == "1\n"


def test_xe_serve_keeps_the_larger_vram_reserve(tmp_path):
    """A preset's VRAM_RESERVE_MB is a minimum; Headroom can only raise it."""
    b = tmp_path / "xe-serve"
    b.write_text("#!/bin/sh\n")
    b.chmod(0o755)
    for preset, headroom, want in (("2560", "1024", "2560"), ("2560", "4096", "4096"), ("2560", "", "2560"), ("", "1024", "1024"), ("", "", None)):
        env = {**os.environ, "XS_BIN": str(b), "MODEL_DIR": str(tmp_path), "VRAM_RESERVE_MB": preset, "IK_VRAM_RESERVE_MB": headroom}
        out = subprocess.run([sys.executable, HELPERS["xe-serve"], "args"], env=env, capture_output=True, text=True).stdout.split()
        assert (out[out.index("--vram-reserve-mb") + 1] if "--vram-reserve-mb" in out else None) == want


def test_no_user_paths_in_the_repo():
    out = subprocess.run(["git", "-C", REPO, "grep", "-nIE", r"/home/[a-z]+/|C:\\Users\\[a-z]", "--", ".", ":!tests"],
                         capture_output=True, text=True).stdout
    bad = [x for x in out.splitlines() if not any(ok in x for ok in ("/home/you/", "/home/user/", "/home/me/"))]
    assert not bad, "\n".join(bad)


def test_python_files_parse():
    for f in subprocess.run(["git", "-C", REPO, "ls-files", "*.py"], capture_output=True, text=True).stdout.split():
        ast.parse((REPO / f).read_text(), f)


def test_workflow_commands_are_valid_yaml():
    """An unquoted one-line value can't contain ': ' or ' #': GitHub then rejects the whole workflow."""
    import re
    for f in sorted((REPO / ".github/workflows").glob("*.yml")):
        for n, line in enumerate(f.read_text().splitlines(), 1):
            m = re.match(r"\s*(?:- )?(?:run|name|if): (?![|>\"'])(.*)", line)
            assert not m or not re.search(r": | #|:$", m[1]), f"{f.name}:{n}: quote it or use a block (run: |)"


@linux_only
@pytest.mark.parametrize("engine,name", [("llama-cpp", "EXTRA_ARGS"), ("xe-serve", "EXTRA_ARGS"), ("strata", "STRATA_ARGS"), ("vllm", "EXTRA_ARGS")])
def test_start_hands_settings_over_unchanged(tmp_path, engine, name):
    """`start` puts the settings into a shell command for tmux: spaces and quotes must survive."""
    value = """--temp 0.5 --name "it's" $HOME"""
    (tmp_path / "tmux").write_text('#!/bin/sh\n[ "$1" = new-session ] || exit 1\nfor a; do :; done\nprintf %s "$a" > "$OUT"\n')
    (tmp_path / "tmux").chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "OUT": str(tmp_path / "cmd"), "PORT": "28749", "LOG_DIR": str(tmp_path / "logs"),
           "IK_CONFIG_DIR": str(tmp_path), "IK_DATA_DIR": str(tmp_path), "IK_ENGINE_LOGGED": "1", name: value}
    r = subprocess.run([sys.executable, HELPERS[engine], "start"], env=env, capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stdout + r.stderr
    exports = (tmp_path / "cmd").read_text().split(" IK_ENGINE_LOGGED=1 ")[0]
    out = subprocess.run(["bash", "-c", f'unset {name}; {exports} printf %s "${name}"'], capture_output=True, text=True, check=True).stdout
    assert out == value


@pytest.mark.parametrize("engine", HELPERS)
def test_engine_helpers_print_their_help(engine):
    r = subprocess.run([sys.executable, HELPERS[engine], "nonsense"], capture_output=True, text=True, timeout=30)
    assert r.returncode == 1 and "Usage:" in r.stdout and "uninstall" in r.stdout and "set -euo" not in r.stdout
    deps = REPO / f"engines/{engine}/deps.toml"
    main = (REPO / f"engines/{engine}/helpers/deps.sh").read_text() + (REPO / "lib/deps.sh").read_text()
    for d in tomllib.loads(deps.read_text())["dep"]:
        for action in ("check", "install", "remove"):
            assert re.search(rf"(?m)^dep_{d['id'].replace('-', '_')}_{action}\(\)", main), f"{engine}: {d['id']} {action}"


def test_pull_requests_name_card_and_driver():
    import importlib.util
    spec = importlib.util.spec_from_file_location("check_pr", REPO / "tools/check_pr.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    template = (REPO / ".github/PULL_REQUEST_TEMPLATE.md").read_text()
    both = ["Graphics card", "Driver version"]
    assert m.missing("") == m.missing(template) == m.missing("Fixes a typo") == both

    def fill(card, driver):
        return template.replace("card:**", f"card:** {card}").replace("version:**", f"version:** {driver}")
    assert m.missing(fill("Intel Arc Pro B60 24 GB", "32.0.101.8976")) == []
    assert m.missing(fill("Radeon VII", "kernel 6.17").replace("\n", "\r\n")) == []   # GitHub sends CRLF
    assert m.missing(fill("Arc Pro B60", "latest")) == ["Driver version"]
    assert m.missing(fill("n/a", "32.0.101.8976")) == ["Graphics card"]
    assert m.missing(fill("<!-- card -->", "<!-- 1.2 -->")) == both


def test_issue_forms_require_card_and_driver():
    forms = [f for f in (REPO / ".github/ISSUE_TEMPLATE").glob("*.yml") if f.name != "config.yml"]
    assert forms and "blank_issues_enabled: false" in (REPO / ".github/ISSUE_TEMPLATE/config.yml").read_text()
    for f in forms:
        for field in ("card", "driver"):
            block = re.search(rf"(?ms)^    id: {field}\n(.*?)(?=^  - type:|\Z)", f.read_text())
            assert block and "required: true" in block[1], f"{f.name}: {field}"


def test_no_engine_setting_is_skipped_for_its_type():
    """fill() leaves out fields whose type it doesn't know."""
    import tomllib
    from dataclasses import fields

    from localai_cli.config import _AS, Engine
    types = {f.name: f.type for f in fields(Engine)}
    for f in sorted((REPO / "engines").glob("*/engine.toml")):
        data = tomllib.loads(f.read_text())
        for table in ("engine", "source", "provider", "fit", "build"):
            unread = [k for k in data.get(table, {}) if types.get(k, "str") not in (*_AS, "Path")]       # paths: load_engines() sets them
            assert not unread, f"{f.parent.name} [{table}]: {unread}"
