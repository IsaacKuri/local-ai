"""Model setup wizard driven through the real UI (Textual pilot), sandbox config/data dirs."""
import asyncio
import os
import sys
import zipfile
from pathlib import Path

from localai_cli.app import LocalAIApp, MainScreen
from localai_cli.screens import PickScreen, ConfirmScreen, InputScreen, ParamScreen

S = Path(os.environ["IK_CONFIG_DIR"])
D = Path(os.environ["IK_DATA_DIR"])
results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}"[:240], flush=True)


async def main():
    app = LocalAIApp()
    async with app.run_test(size=(170, 46)) as pilot:
        await pilot.pause(3)
        scr = app.screen

        async def wait_for(cls, secs=60, title=None):
            for _ in range(secs * 4):
                await pilot.pause(0.25)
                if isinstance(app.screen, cls) and (title is None or title in getattr(app.screen, "title_text", "")):
                    return True
            return False

        async def pick(oid):
            lst = app.screen.query_one("#pick-list") if isinstance(app.screen, PickScreen) else app.screen.query_one("#modal-choices")
            ids = [o.id for o in lst.options]
            assert oid in ids, (oid, ids)
            lst.focus()
            lst.highlighted = ids.index(oid)
            await pilot.pause(0.2)
            await pilot.press("enter")
            await pilot.pause(0.5)

        async def type_(text):
            inp = app.screen.query_one("#input-line")
            inp.value = text
            inp.focus()
            await pilot.press("enter")
            await pilot.pause(0.5)

        nav = scr.query_one("#nav")
        nav.focus(); nav.index = [c.id for c in nav.children].index("nav-setup")
        await pilot.pause(0.5); await pilot.press("enter"); await pilot.pause(1)
        menu = scr.query_one("#setup-menu")
        ids = [menu.get_option_at_index(i).id for i in range(menu.option_count)]
        check("setup view menu", "setup:wizard" in ids and "setup:search:llama-cpp" in ids, ids)
        menu.highlighted = ids.index("setup:wizard"); await pilot.press("enter")
        check("1. engine picker", await wait_for(PickScreen, 5, "1. Engine"))
        await pick("llama-cpp")
        check("2. model list (llama.cpp)", await wait_for(PickScreen, 60, "2. Model"))
        items = [o.id for o in app.screen.query_one("#pick-list").options]
        check("model list has search + curated", "search" in items and "gpt-oss-20b-mxfp4" in items, items[:6])
        await pick("search")
        check("search input", await wait_for(InputScreen, 5))
        await type_("gemma-4-E4B")
        check("search results", await wait_for(PickScreen, 60, "Hugging Face: gemma-4-E4B"))
        await pick("unsloth/gemma-4-E4B-it-GGUF")
        check("3. quantizations with fit", await wait_for(PickScreen, 90, "3. Quantization"))
        lst = app.screen.query_one("#pick-list")
        q = [o.id for o in lst.options if o.id]
        check("Q4_K_M listed", "gemma-4-e4b-it-q4_k_m" in q, f"{len(q)} quants")
        lst.highlighted = [o.id for o in lst.options].index("gemma-4-e4b-it-q4_k_m"); await pilot.pause(0.3)
        det = str(app.screen.query_one("#pick-detail").render())
        check("detail shows fit", "Fits on GPU" in det, det.splitlines()[2][:100] if len(det.splitlines()) > 2 else det[:100])
        await pilot.press("enter"); await pilot.pause(0.5)
        check("option: vision", await wait_for(PickScreen, 5, "option: Vision"))
        await pick("v0")
        check("option: mtp", await wait_for(PickScreen, 5, "option: Multi-token"))
        await pick("m0")
        check("confirm screen", await wait_for(ConfirmScreen, 5))
        body = str(app.screen.query_one("#modal-body Static").render())
        check("confirm shows download + fit", "Download:" in body and "Fits on GPU" in body)
        await pick("params")
        check("params screen", await wait_for(ParamScreen, 10))
        ps = app.screen
        est = str(ps.query_one("#param-est").render())
        check("estimate shown", "GiB VRAM" in est, est.splitlines()[0])
        before = dict(ps.values)
        lst = ps.query_one("#modal-choices"); ids = [o.id for o in lst.options]
        lst.highlighted = ids.index("p:CTX"); lst.focus(); await pilot.pause(0.2)
        await pilot.press("left"); await pilot.pause(0.3)
        check("← halves the context", int(ps.values["CTX"]) == int(before["CTX"]) // 2, f"{before['CTX']} -> {ps.values['CTX']}")
        lst.highlighted = ids.index("p:KV_TYPE"); await pilot.press("enter"); await pilot.pause(0.3)
        check("Enter cycles a choice", ps.values["KV_TYPE"] != before["KV_TYPE"], ps.values["KV_TYPE"])
        lst.highlighted = ids.index("p:PARALLEL"); await pilot.press("enter"); await pilot.pause(0.3)
        inp = ps.query_one("#param-input"); inp.value = "2"; await pilot.press("enter"); await pilot.pause(0.3)
        check("typed value", ps.values["PARALLEL"] == "2")
        lst.highlighted = [o.id for o in lst.options].index("act:save"); lst.focus(); await pilot.press("enter")
        check("name input", await wait_for(InputScreen, 5))
        await type_("Chat")
        await pilot.pause(1)
        prof = S / "profiles" / "llama-cpp" / f"{app.ctx.gpu.profile}.toml"
        text = prof.read_text() if prof.exists() else ""
        check("preset written for the card", 'name        = "Chat"' in text and "PARALLEL = \"2\"" in text, prof)
        check("manifest written", (S / "models/llama-cpp/gemma-4-e4b-it-q4_k_m.toml").exists())
        sel = app.selected
        check("preset selected + titled", sel and sel.model == "gemma-4-e4b-it-q4_k_m", sel.name if sel else "")
        check("back on main", isinstance(app.screen, MainScreen))
        # catalog engine path
        async def storage_row(key):
            scr.show_view("storage")
            for _ in range(80):
                await pilot.pause(0.25)
                keys = [i.key for i in app.storage_rows]
                if app.storage and key in keys:
                    t = scr.query_one("#storage-table"); t.focus(); t.move_cursor(row=keys.index(key))
                    await pilot.pause(0.3)
                    return True
            return False
        check("added model listed in Models & storage", await storage_row("model:llama-cpp:gemma-4-e4b-it-q4_k_m"))
        scr.show_view("setup"); await pilot.pause(0.6)
        ids = [menu.get_option_at_index(i).id for i in range(menu.option_count)]
        menu.focus(); menu.highlighted = ids.index("setup:wizard"); await pilot.press("enter")
        await wait_for(PickScreen, 5, "1. Engine"); await pick("xe-serve")
        check("xe-serve catalog list", await wait_for(PickScreen, 90, "2. Model (xe-serve)"))
        items = [o.id for o in app.screen.query_one("#pick-list").options]
        check("catalog entries", "qwen4-35b-a3b-exl3-365" in items and "gemma4-12b-exl3" in items, [i for i in items if i][:8])
        await pick("qwen4-35b-a3b-exl3-365")
        check("table option", await wait_for(PickScreen, 5, "option: N-gram"))
        await pick("lm4")
        await wait_for(ConfirmScreen, 5)
        await pick("add")
        await pilot.pause(1)
        mf = S / "models/xe-serve/qwen4-35b-a3b-exl3-365.toml"
        check("catalog model added with lm4 table", mf.exists() and "ngram_lm4_row128.bin" in mf.read_text())
        # export through the menu
        async def app_action(oid):
            scr.show_view("engines"); await pilot.pause(0.6)
            em = scr.query_one("#engines-menu")
            em.focus(); em.highlighted = [o.id for o in em.options].index(oid); await pilot.press("enter")
        await app_action("setup:export")
        await wait_for(InputScreen, 5)
        await type_(str(D / "exp.zip"))
        for _ in range(20):
            await pilot.pause(0.5)
            if (D / "exp.zip").exists():
                break
        names = zipfile.ZipFile(D / "exp.zip").namelist() if (D / "exp.zip").exists() else []
        check("export zip", "config/models/llama-cpp/gemma-4-e4b-it-q4_k_m.toml" in names
              and f"config/profiles/llama-cpp/{app.ctx.gpu.profile}.toml" in names, f"{len(names)} files")
        # remove the xe model through the menu
        await storage_row("model:xe-serve:qwen4-35b-a3b-exl3-365"); await pilot.press("enter")
        await wait_for(ConfirmScreen, 5); await pick("remove")
        await wait_for(ConfirmScreen, 5); await pick("go"); await pilot.pause(1)
        check("removed from the list", not mf.exists())
        # import back
        await app_action("setup:import")
        await wait_for(InputScreen, 5); await type_(str(D / "exp.zip"))
        await wait_for(ConfirmScreen, 5); await pick("keep")
        for _ in range(20):
            await pilot.pause(0.5)
            if mf.exists():
                break
        check("import restores it", mf.exists() and any((D / "backups").glob("before-import-*.zip")))
        app.exit()
    print(f"\n{sum(results)}/{len(results)} passed")

asyncio.run(main())
sys.exit(not all(results))
