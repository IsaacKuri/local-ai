"""The real UI on the fake engine: start, chat, headroom question, settings, switching builds, stop."""
import asyncio
import time

from conftest import call


def test_ui(ctx, install):
    install("v1", test=False), install("v2", test=False)
    from localai_cli import builds, updates
    from localai_cli.app import LocalAIApp, MainScreen
    from localai_cli.idle import Settings
    from localai_cli.screens import ConfirmScreen, CycleScreen, PickScreen

    async def go():
        app = LocalAIApp()
        async with app.run_test(size=(160, 46)) as pilot:
            async def until(cond, s=20):
                t0 = time.time()
                while not cond():
                    assert time.time() - t0 < s, (type(app.screen).__name__, app.manager.state.phase)
                    await pilot.pause(0.1)

            async def pick(oid):
                sel = "#pick-list" if isinstance(app.screen, PickScreen) else "#modal-choices"
                await until(lambda: app.screen.is_running and app.screen.query(sel) and app.screen.query_one(sel).options)
                lst = app.screen.query_one(sel)
                ids = [o.id for o in lst.options]
                assert oid in ids, (oid, ids)
                lst.focus()
                lst.highlighted = ids.index(oid)
                await pilot.pause(0.1)
                await pilot.press("enter")
                await pilot.pause(0.2)
            await until(lambda: isinstance(app.screen, MainScreen) and app.engine_info.get("fake"))
            assert app.engine_info["fake"].version == "v2"
            # a preset with too little headroom asks first and can run with a smaller context
            app.selected = ctx.find_preset("fake-big")[2]
            app.start_selected()
            await until(lambda: isinstance(app.screen, ConfirmScreen))
            await pick("ctx")
            await until(lambda: app.manager.state.phase == "ready")
            assert app.manager.state.preset.env["CTX"] == "122880"
            code, text = await asyncio.to_thread(call, "/v1/chat/completions", {
                "model": "fake-big", "messages": [{"role": "user", "content": "hello"}]})
            assert code == 200 and "three" in text
            # settings
            app.choose_server_settings()
            await until(lambda: isinstance(app.screen, PickScreen))
            await pick("hr")
            await until(lambda: isinstance(app.screen, CycleScreen))
            await pick("fake:vram")                         # automatic -> off
            await pick("done")
            assert Settings.load().headroom == {"engines": {"fake": {"vram_gib": 0.0}}}
            app.choose_reply_checks()
            await until(lambda: isinstance(app.screen, CycleScreen))
            await pick("stall_min")                         # 10 -> 20
            await pick("done")
            assert Settings.load().reply_checks["stall_min"] == 20
            # one model's own safeguards
            app.choose_model()
            await until(lambda: isinstance(app.screen, PickScreen))
            await pick("fake/fake-model")
            await until(lambda: isinstance(app.screen, CycleScreen))
            await pick("vram_max_pct")                      # global -> 80 %
            await pick("done")
            assert Settings.load().model_safeguards == {"fake/fake-model": {"vram_max_pct": 80}}
            assert app._limits(app.selected).vram_max_pct == 80 and app.sg.vram_max_pct == 95
            # live output shows the reply, and reloads the model
            nav = app.screen.query_one("#nav")
            nav.index = [c.id for c in nav.children].index("nav-output")
            await pilot.pause(0.6)
            shown = lambda: str(app.screen.query_one("#out-text").render())
            assert "one two three" in shown() and "hello" in shown()
            pid = app.manager.state.pid
            app._output_action("out:restart")
            await until(lambda: app.manager.state.phase == "ready" and app.manager.state.pid != pid or isinstance(app.screen, ConfirmScreen))
            if isinstance(app.screen, ConfirmScreen):
                await pick("ctx")
                await until(lambda: app.manager.state.phase == "ready")
            # switching to the kept build stops the server first
            app._switch_back(app.ctx.engines["fake"])
            await until(lambda: updates.installed_version(app.ctx, app.ctx.engines["fake"]) == "v1")
            assert app.manager.state.phase == "stopped" and builds.previous(app.ctx.engines["fake"])
            app.exit()
    asyncio.run(go())


def test_headless_refuses_with_safeguards_on(ctx, install, home):
    import os
    import subprocess
    import sys
    from conftest import REPO
    install("v1", test=False)
    s = [sys.executable, "-m", "localai_cli"]
    env = {**os.environ, "PYTHONPATH": str(REPO / "cli")}
    subprocess.run([*s, "settings", "safeguards", "--on", "--vram-max", "100"], env=env, check=True, capture_output=True)
    r = subprocess.run([*s, "--headless", "--preset", "fake-big"], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and "safeguard" in r.stdout, r.stdout
