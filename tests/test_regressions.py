"""Regressions found while consolidating: each of these failed before its fix."""
import asyncio
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "engines/xe-serve/helpers"))
import lora  # noqa: E402


def test_peft_lora_names():
    """Two tables shared one name, so every LoRA in PEFT format ended in an AttributeError."""
    name = "base_model.model.model.layers.7.self_attn.q_proj.lora_A.weight"
    assert lora.peft_name(name) == (7, "self_attn.q_proj", "a")
    with pytest.raises(lora.Unsupported):
        lora.peft_name("base_model.model.model.layers.7.self_attn.rotary.lora_A.weight")


def test_sampling_options():
    from localai_cli.api_common import sampling
    e = SimpleNamespace(has=lambda f: f == "min_p")
    body = {}
    sampling(body, {"temperature": 0, "top_p": None, "min_p": 0.1, "repeat_penalty": 1.1, "n": 5, "other": 1}, e, ("temperature", "top_p"), "n")
    assert body == {"temperature": 0, "min_p": 0.1, "max_tokens": 5}       # what the engine lacks is left out
    sampling(body := {}, {"n": -1}, e, (), "n")                            # Ollama's "no limit"
    assert body == {}


def test_dialogs(ctx, install):
    install("v1", test=False)
    from localai_cli.app import LocalAIApp, MainScreen
    from localai_cli.screens import ConfirmScreen, InputScreen, PickScreen

    async def go():
        app = LocalAIApp()
        async with app.run_test(size=(120, 40)) as pilot:
            async def until(cond):
                t0 = time.time()
                while not cond():
                    assert time.time() - t0 < 20, type(app.screen).__name__
                    await pilot.pause(0.05)
            await until(lambda: isinstance(app.screen, MainScreen) and app.engine_info.get("fake"))

            # PgDn scrolls the text and leaves the choice alone: it used to move Cancel to the action
            app.push_screen(ConfirmScreen("t", "line\n" * 200, [("cancel", "Cancel", ""), ("go", "Go", "")]))
            await until(lambda: isinstance(app.screen, ConfirmScreen) and app.screen.query("#modal-choices"))
            await pilot.pause(0.2)
            await pilot.press("pagedown")
            await pilot.pause(0.2)
            assert app.screen.query_one("#modal-body").scroll_offset.y > 0
            assert app.screen.query_one("#modal-choices").highlighted == 0
            await pilot.press("escape")
            await until(lambda: isinstance(app.screen, MainScreen))

            # the idle timeout: a usual value, then a typed one, with nonsense refused
            app.choose_idle()
            await until(lambda: isinstance(app.screen, PickScreen) and app.screen.query("#pick-list"))
            await pilot.pause(0.2)
            await pilot.press("down", "enter")
            await until(lambda: app.settings.idle_unload_minutes == 60)
            app.choose_idle()
            await until(lambda: isinstance(app.screen, PickScreen) and app.screen.query("#pick-list"))
            await pilot.pause(0.2)
            await pilot.press("end", "enter")
            await until(lambda: isinstance(app.screen, InputScreen) and app.screen.query("#input-line"))
            app.screen.query_one("#input-line").value = "soon"
            await pilot.press("enter")
            assert isinstance(app.screen, InputScreen)
            app.screen.query_one("#input-line").value = "1h30m"
            await pilot.press("enter")
            await until(lambda: app.settings.idle_unload_minutes == 90)

            # a server that can't be stopped: say so once, don't try for ever
            tried = []
            app.manager.stop = lambda *a: tried.append(1) or "Not stopped"
            app.manager.scan_external = lambda: None       # it would find no such server and call it stopped
            snap = app.stats.snap
            await until(lambda: app.stats.snap is not snap)  # a scan that was already running would do the same
            app.manager.state.phase = "external"
            app._serving = lambda eng: True
            app._start_install(app.ctx.engines["fake"], "v2")
            await pilot.pause(1)
            assert tried == [1]
            app.manager.state.phase = "stopped"
            app.exit()
    asyncio.run(go())


def test_added_models_are_in_storage(ctx, install):
    """Listed before anything is downloaded, with the actions Model setup used to have."""
    install("v1", test=False)
    from localai_cli import config
    from localai_cli.app import LocalAIApp, MainScreen
    from localai_cli.screens import ConfirmScreen
    shipped = ctx.engines["fake"].models["fake-model"]
    mine = config.USER_MODELS_DIR / "fake" / "mine.toml"
    mine.parent.mkdir(parents=True, exist_ok=True)
    mine.write_text(shipped.file.read_text().replace("fake-model", "mine"))

    async def go():
        app = LocalAIApp()
        async with app.run_test(size=(160, 46)) as pilot:
            async def until(cond):
                t0 = time.time()
                while not cond():
                    assert time.time() - t0 < 20, type(app.screen).__name__
                    await pilot.pause(0.05)

            async def choose(oid):
                await until(lambda: isinstance(app.screen, ConfirmScreen) and app.screen.query("#modal-choices"))
                await pilot.pause(0.2)
                menu = app.screen.query_one("#modal-choices")
                ids = [o.id for o in menu.options]
                assert oid in ids, ids
                menu.highlighted = ids.index(oid)
                await pilot.press("enter")
            await until(lambda: isinstance(app.screen, MainScreen) and app.engine_info.get("fake"))
            app.screen.show_view("storage")
            await until(lambda: "model:fake:mine" in [i.key for i in app.storage_rows])
            table = app.screen.query_one("#storage-table")
            table.focus()
            table.move_cursor(row=[i.key for i in app.storage_rows].index("model:fake:mine"))
            await pilot.pause(0.2)
            await pilot.press("enter")
            await until(lambda: isinstance(app.screen, ConfirmScreen))
            await until(lambda: app.screen.query("#modal-choices"))
            assert {"params", "download"} <= {o.id for o in app.screen.query_one("#modal-choices").options}
            first = app.screen
            await choose("remove")
            await until(lambda: app.screen is not first)
            await choose("go")
            await until(lambda: not mine.exists())
            await until(lambda: app.storage and "model:fake:mine" not in [i.key for i in app.storage_rows])
            app.exit()
    asyncio.run(go())
