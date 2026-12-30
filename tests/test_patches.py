"""Build patches: picked by platform and GPU, applied or the build fails, recorded per build."""
import asyncio
import json
import os
import subprocess
import sys
import time

import pytest
from conftest import REPO

from localai_cli import builds, patches, updates
from localai_cli.config import PatchSpec


@pytest.fixture
def wsl(eng, on):
    """The fake engine with one WSL patch and one for native Linux, on WSL."""
    (eng.dir / "patches").mkdir()
    for n in ("big", "native"):
        (eng.dir / f"patches/{n}.patch").write_text("x")
    eng.patches = [PatchSpec("big", "Big blocks", files=["patches/big.patch"], platforms=["wsl"], notes="why"),
                   PatchSpec("native", "Native only", files=["patches/native.patch"], platforms=["linux"])]
    on("wsl")
    return on


def ids(ps):
    return [p.id for p in ps]


def test_platform_and_choice_decide(ctx, eng, install, wsl):
    assert ids(patches.wanted(ctx, eng)) == ["big"]
    assert install("v1").status == "ok"
    assert patches.applied(builds.current(eng)) == {"big"} and patches.missing(ctx, eng) == []
    wsl("linux")
    assert ids(patches.wanted(ctx, eng)) == ["native"] == ids(patches.missing(ctx, eng))
    wsl("wsl")
    patches.set_off(eng, {"big"})
    assert install("v2").status == "ok"
    assert patches.applied(builds.current(eng)) == set() and patches.missing(ctx, eng) == []
    patches.set_off(eng, set())
    assert ids(patches.missing(ctx, eng)) == ["big"]              # on again: the active build lacks it
    assert builds.rollback(ctx, eng) is None and patches.missing(ctx, eng) == []       # each build has its own record


def test_a_skipped_patch_fails_the_build(ctx, eng, install, wsl):
    install("v1")
    job = install("forgets-patches")
    assert job.status == "failed" and "Big blocks" in job.message and "v1 is still installed" in job.message, job.message
    assert updates.installed_version(ctx, eng) == "v1"


def test_a_model_that_needs_a_patch(ctx, eng, install, wsl):
    from localai_cli.server import ServerManager
    m = eng.models["fake-model"]
    m.needs_patches = ["big"]
    patches.set_off(eng, {"big"})
    install("v1", test=False)
    err = ServerManager(ctx).start(ctx.find_preset("fake-small")[2])
    assert "Big blocks" in err and "--with big" in err
    wsl("linux")
    assert patches.blocker(ctx, eng, m.id) is None                 # native Linux doesn't need it


def test_choose_in_the_install_dialog(ctx, install, wsl):
    from localai_cli.app import LocalAIApp, MainScreen
    from localai_cli.screens import ConfirmScreen
    install("v1", test=False)
    spec = ctx.engines["fake"].patches

    async def go():
        app = LocalAIApp()
        app.ctx.engines["fake"].patches = spec
        async with app.run_test(size=(160, 46)) as pilot:
            async def until(cond):
                t0 = time.time()
                while not cond():
                    assert time.time() - t0 < 20, type(app.screen).__name__
                    await pilot.pause(0.05)
            await until(lambda: isinstance(app.screen, MainScreen) and app.engine_info.get("fake"))
            e = app.ctx.engines["fake"]
            app.confirm_install(e, updates.Release("v2", "v2", "2026-01-01", False, "notes", ""))

            async def options():
                await until(lambda: isinstance(app.screen, ConfirmScreen) and app.screen.query("#modal-choices"))
                await pilot.pause(0.1)
                return app.screen.query_one("#modal-choices")
            lst = await options()
            assert [o.id for o in lst.options] == ["cancel", "accept", "patch:big"] and lst.highlighted == 0
            assert "☑" in str(lst.options[2].prompt)
            lst.highlighted = 2
            await pilot.press("enter")
            await until(lambda: "☐" in str(app.screen.query_one("#modal-choices").options[2].prompt))
            assert patches.turned_off(e) == set()                  # nothing is saved before Accept
            (await options()).highlighted = 1
            await pilot.press("enter")
            await until(lambda: updates.installed_version(app.ctx, e) == "v2")
            assert patches.turned_off(e) == {"big"} and patches.applied(builds.current(e)) == set()
            app.exit()
    asyncio.run(go())


def test_storage_view(ctx, install):
    """The scan and the screen, with a model, an engine and a file nobody claims."""
    from localai_cli import storage
    from localai_cli.app import LocalAIApp
    install("v1", test=False)
    (ctx.cfg.models_dir / "stray.bin").write_bytes(b"x" * (1 << 20))
    rep = storage.collect(ctx)
    assert {i.kind for i in rep.items} == {"model", "engine", "other"}
    assert rep.disks and all(0 < free <= total for total, _, free in rep.disks.values())

    async def go():
        app = LocalAIApp()
        async with app.run_test(size=(160, 46)) as pilot:
            await pilot.pause(0.3)
            app.refresh_storage(force=True)
            t0 = time.time()
            while app.storage is None:
                assert time.time() - t0 < 20
                await pilot.pause(0.05)
            assert len(app.storage_rows) >= 3
            app.exit()
    asyncio.run(go())


@pytest.mark.parametrize("way", ["shell", "python"])
def test_apply_exact_moved_and_conflicting(tmp_path, way):
    """lib/common.sh and helper.py: a patch still applies when lines around it changed; one that conflicts is an error."""
    src, sh = tmp_path / "src", ["bash", "-ec"]
    env = {**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null"}
    subprocess.run([*sh, f"""git init -q -b main {src}; cd {src}
      c() {{ git add f; git -c user.name=t -c user.email=t@example.invalid commit -qm x; }}
      printf '%s\\n' 1 2 3 4 5 6 7 8 > f; c; git tag v1
      sed -i s/5/PATCHED/ f; git diff > {tmp_path}/p.patch; git checkout -q f
      sed -i 's/^2$/2\\nnew/' f; c; git tag v2
      sed -i 's/^5$/other/' f; c; git tag v3"""], env=env, check=True)

    def apply(tag):
        cmd = f"source {REPO}/lib/common.sh; ik_apply_patches {src} fake" if way == "shell" else (
            f"cd {REPO}/cli; {sys.executable} -c 'from pathlib import Path; from localai_cli.helper import apply_patches as a; a(Path(\"{src}\"), \"fake\")'")
        cmd = f"git -C {src} checkout -q --force {tag}; {cmd}"
        r = subprocess.run([*sh, cmd], env={**env, "IK_PATCHES": f"p\t{tmp_path}/p.patch"}, capture_output=True, text=True)
        return r, (src / "f").read_text(), (src / ".ik-patches").read_text()
    for tag in ("v1", "v2", "v1"):
        r, text, rec = apply(tag)
        assert r.returncode == 0 and "PATCHED" in text and rec == "p\n", (tag, r.stderr)
    r, text, rec = apply("v3")
    assert r.returncode != 0 and "--without p" in r.stderr and rec == "" and "<<<<" not in text


def test_shipped_patches_are_consistent():
    """Files exist and only touch sources; models name patches their engine has."""
    code = ("import json; from localai_cli.config import Context; c = Context(); print(json.dumps({e.id: "
            "[str(e.dir), {p.id: p.files for p in e.patches}, [x for m in e.models.values() for x in m.needs_patches]]"
            " for e in c.engines.values()}))")
    env = {**os.environ, "PYTHONPATH": str(REPO / "cli"), "IK_ENGINES_DIR": ""}
    out = json.loads(subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout)
    assert out["xe-serve"][1]
    for d, specs, needs in out.values():
        assert set(needs) <= set(specs)
        for f in [f for fs in specs.values() for f in fs]:
            paths = [x[6:] for x in open(os.path.join(d, f)) if x.startswith("+++ b/")]
            assert paths and all(p.startswith(("src/", "vllm/")) for p in paths), f
