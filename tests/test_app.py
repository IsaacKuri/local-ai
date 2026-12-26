"""The real UI on the fake engine: start, chat, headroom question, settings, switching builds, stop."""
import asyncio
import time
from pathlib import Path

from conftest import call


def test_ui(ctx, install):
    install("v1", test=False), install("v2", test=False)
    from localai_cli import builds, updates
    from localai_cli.app import LocalAIApp, MainScreen
    from localai_cli.idle import Settings
    from localai_cli import profiles
    from localai_cli.screens import ConfirmScreen, CycleScreen, InputScreen, ParamScreen, PickScreen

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
            guards = lambda: Settings.load().guards
            view = lambda key: app.screen.show_view(key)

            async def choose(menu, oid):                    # an entry of a view's own menu
                await until(lambda: isinstance(app.screen, MainScreen) and oid in [o.id for o in app.screen.query_one(menu).options])
                lst = app.screen.query_one(menu)
                lst.focus()
                lst.highlighted = [o.id for o in lst.options].index(oid)
                await pilot.pause(0.1)
                await pilot.press("enter")
                await pilot.pause(0.2)

            # safeguards: each limit on its own, saved at once
            view("safeguards")
            await choose("#sg-menu", "sg:ram_free_gib")
            await pick("1")                                 # off
            assert guards()["all"] == {"ram_free_gib": 0}
            await choose("#sg-menu", "sg:enforce")
            await choose("#sg-menu", "sg:vram_free_gib")
            await pick("other")
            await until(lambda: isinstance(app.screen, InputScreen) and app.screen.query("#input-line"))
            app.screen.query_one("#input-line").value = "99"
            await pilot.press("enter")
            assert isinstance(app.screen, InputScreen)      # out of range: asked again
            app.screen.query_one("#input-line").value = "1.2"
            await pilot.press("enter")
            await until(lambda: isinstance(app.screen, MainScreen))
            assert guards()["all"] == {"ram_free_gib": 0, "enforce": True, "vram_free_gib": 1.2}
            assert "should stay free" in app.manager.refusal(ctx.find_preset("fake-big")[2])
            text = str(app.safeguards_detail("sg:sustain_s"))
            assert "VRAM  less than 0.6 GiB free" in text and "Keep RAM free is off" in text and "not used" not in text
            await choose("#sg-menu", "sg:enforce")
            # an exception for a model, and one for an engine from its own menu
            await choose("#sg-menu", "sg:add")
            await pick("fake/fake-model")
            await until(lambda: isinstance(app.screen, CycleScreen))
            await pick("stall_min")                         # as for all -> off
            await pick("done")
            assert guards()["models"] == {"fake/fake-model": {"stall_min": 0}}
            view("engines")
            await choose("#engines-menu", "eng:fake:menu")
            await pick("limits")
            await until(lambda: isinstance(app.screen, CycleScreen))
            await pick("vram_free_gib")                     # as for all -> automatic
            await pick("done")
            assert guards()["engines"] == {"fake": {"vram_free_gib": "auto"}}
            assert app.manager.limits(app.selected).room.vram == 1 and app.manager.limits(None).room.vram == 1.2
            await choose("#engines-menu", "eng:fake:menu")
            await pick("models")
            await until(lambda: isinstance(app.screen, MainScreen) and app.screen.query_one("#content").current == "storage")
            # a profile: customized in the list of settings, then as text, then back
            view("server")
            row = lambda pid: next(str(o.prompt) for o in app.screen.query_one("#server-menu").options if o.id == f"preset:{pid}")
            await until(lambda: any(o.id == "preset:fake-small" for o in app.screen.query_one("#server-menu").options))
            assert "customized" not in row("fake-small")
            await choose("#server-menu", "preset:fake-small")
            await until(lambda: isinstance(app.screen, PickScreen) and app.screen.query_one("#pick-list").highlighted == 0)
            assert "quit" in str(app.screen.query_one("#pick-detail").render())       # opens on Start, with its text
            await pick("fields")
            await until(lambda: isinstance(app.screen, ParamScreen) and app.screen.query_one("#modal-choices").options)
            await pick("p:SLOTS")
            app.screen.query_one("#param-input").value = "3"
            await pilot.press("enter")
            await pick("act:save")
            await until(lambda: isinstance(app.screen, MainScreen) and "customized" in row("fake-small"))
            assert "3 slots" in row("fake-small") and "customized" not in row("fake-big")
            seen = []

            def editor(title, cmds, after=None, pause=True, quiet=False):       # stands in for nano
                f = Path(cmds[0][-1])
                seen.append(f.read_text())
                f.write_text(f.read_text().replace(*edits.pop(0)))
                after()
            app.run_in_terminal = editor
            edits = [('"32768"', '"65536'), ('"65536', '"65536"')]              # a typo first, then fixed
            await choose("#server-menu", "preset:fake-small")
            await pick("text")
            await until(lambda: isinstance(app.screen, ConfirmScreen))
            await pick("again")
            await until(lambda: isinstance(app.screen, MainScreen) and " 64K" in row("fake-small"))
            assert 'SLOTS = "3"' in seen[0] and '"65536' in seen[1] and app.ctx.find_preset("fake-small")[2].context == 65536
            await choose("#server-menu", "preset:fake-small")
            await pick("reset")
            await pick("go")
            await until(lambda: isinstance(app.screen, MainScreen) and "customized" not in row("fake-small"))
            # changing the profile that runs: an automatic reload takes the new settings
            app.settings.guards = {}
            app._save_setting("")
            app._profile_try(lambda: profiles.save_fields(app.ctx, "fake-big", {"CTX": "65536", "SLOTS": "1"}))
            await pick("later")
            assert app.manager.state.preset.env["CTX"] == "122880"
            app.unload_model("test")
            await until(lambda: app.manager.state.phase == "unloaded")
            app.load_now()
            assert app.manager.state.preset.env["CTX"] == "65536"
            await until(lambda: app.manager.state.phase == "ready")
            # live output shows the reply, and reloads the model
            nav = app.screen.query_one("#nav")
            nav.index = [c.id for c in nav.children].index("nav-output")
            await pilot.pause(0.6)
            shown = lambda: str(app.screen.query_one("#out-text").render())
            assert "one two three" in shown() and "hello" in shown()
            pid = app.manager.state.pid
            app.main_screen.query_one("#output").act("out:restart")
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
    subprocess.run([*s, "settings", "safeguards", "--enforce", "on"], env=env, check=True, capture_output=True)
    r = subprocess.run([*s, "--headless", "--preset", "fake-big"], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and "safeguard" in r.stdout, r.stdout


def test_every_view_fits_a_small_terminal(ctx, install):
    """120 x 30: every view opens, no menu row wraps, and the menu keeps clear of the headings."""
    install("v1", test=False)
    from localai_cli.app import LocalAIApp, MainScreen

    async def go():
        app = LocalAIApp()
        async with app.run_test(size=(120, 30)) as pilot:
            t0 = time.time()
            while not (isinstance(app.screen, MainScreen) and app.engine_info.get("fake")):
                assert time.time() - t0 < 20
                await pilot.pause(0.1)
            scr = app.screen
            nav = scr.query_one("#nav")
            assert nav.index == 1 and nav.size.height < 24
            for key in scr.VIEWS:
                scr.show_view(key)
                await pilot.pause(0.3)
                assert scr.query_one("#content").current == key and scr.query(f"#{key}").first().display
            for menu in ("#server-menu", "#sg-menu", "#engines-menu"):
                lst = scr.query_one(menu)
                assert lst.options and all(o.prompt.cell_len <= lst.styles.width.value - 4 for o in lst.options), menu   # padding, scrollbar
            nav.focus()
            nav.index = 1
            for _ in range(11):
                await pilot.press("down")
                assert not nav.highlighted_child.disabled
            app.exit()
    asyncio.run(go())


def test_memory_map_screen(ctx, install):
    """Opens from a profile at its own context; the text follows the context that is picked."""
    install("v1", test=False)
    from localai_cli.app import LocalAIApp, MainScreen
    from localai_cli.screens import SideScreen

    async def go():
        app = LocalAIApp()
        async with app.run_test(size=(120, 30)) as pilot:
            async def until(cond):
                t0 = time.time()
                while not cond():
                    assert time.time() - t0 < 20
                    await pilot.pause(0.1)
            await until(lambda: isinstance(app.screen, MainScreen) and app.engine_info.get("fake"))
            eng, _, p = app.ctx.find_preset("fake-small")
            app.memory_map(eng, p)
            await until(lambda: isinstance(app.screen, SideScreen) and app.screen.query("#pick-detail"))
            await pilot.pause(0.2)
            lst, text = app.screen.query_one("#pick-list"), lambda: str(app.screen.query_one("#pick-detail").render())
            assert lst.options[lst.highlighted].id == "32768" and "Context" in text()
            before = text()
            await pilot.press("down")
            await pilot.pause(0.2)
            assert text() != before
            assert app.screen.query_one("#pick-detail-wrap").size.width > 60
            await pilot.press("escape")
            await until(lambda: isinstance(app.screen, MainScreen))
            app.exit()
    asyncio.run(go())


def test_memory_map_view(ctx, install):
    """In the menu: the map of the highlighted profile, narrow enough for 120 columns; Enter opens the other lengths."""
    install("v1", test=False)
    from localai_cli.app import LocalAIApp, MainScreen
    from localai_cli.screens import SideScreen

    async def go():
        app = LocalAIApp()
        async with app.run_test(size=(120, 40)) as pilot:
            async def until(cond):
                t0 = time.time()
                while not cond():
                    assert time.time() - t0 < 20
                    await pilot.pause(0.1)
            await until(lambda: isinstance(app.screen, MainScreen) and app.engine_info.get("fake"))
            app.screen.show_view("memory")
            pane = app.screen.query_one("#memory-detail")
            await until(lambda: "VRAM in total" in str(pane.render()))
            before = str(pane.render())
            table = before[before.index("VRAM in total"):].split("\n\n")[0]
            assert max(len(x) for x in table.splitlines()) <= pane.size.width
            await pilot.press("down")
            await until(lambda: "VRAM in total" in str(pane.render()) and str(pane.render()) != before)
            await pilot.press("enter")
            await until(lambda: isinstance(app.screen, SideScreen))
            app.exit()
    asyncio.run(go())


def test_colours_are_readable(ctx):
    """Named colours on the highlighted row of a list, focused or not: contrast of at least 4.5 (WCAG AA)."""
    from rich.text import Text
    from textual.color import Color
    from localai_cli.app import LocalAIApp, MainScreen
    from localai_cli.screens import PickScreen
    names = ("green", "red", "yellow", "cyan", "magenta")

    def contrast(*colours):
        light = [sum(w * (v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4) for w, v in zip((0.2126, 0.7152, 0.0722), c.normalized))
                 for c in colours]
        return (max(light) + 0.05) / (min(light) + 0.05)

    async def go():
        app = LocalAIApp()
        async with app.run_test(size=(120, 40)) as pilot:
            while not isinstance(app.screen, MainScreen):
                await pilot.pause(0.1)
            app.push_screen(PickScreen("t", [(n, Text(f"text-{n}", style=f"bold {n}"), False) for n in names]))
            while not app.screen.query("#pick-list"):
                await pilot.pause(0.1)
            lst = app.screen.query_one("#pick-list")
            for focus in (True, False):
                lst.focus() if focus else app.screen.set_focus(None)
                for i, n in enumerate(names):
                    lst.highlighted = i
                    await pilot.pause(0.1)
                    seg = next(s for y in range(lst.size.height) for s in lst.render_lines(lst.size.region)[y] if s.text.strip() == f"text-{n}")
                    fg, bg = (Color(*c.get_truecolor()) for c in (seg.style.color, seg.style.bgcolor))
                    assert contrast(fg, bg) >= 4.5, (n, focus, fg, bg)
            app.exit()
    asyncio.run(go())
