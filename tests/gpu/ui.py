"""Full UI walk-through on test ports with a copy of the real config (real engines and models,
nothing destructive). Loads one model at a time on the B60 and stops it."""
import asyncio
import json
import sys
import time
import urllib.request

from localai_cli.app import LocalAIApp, MainScreen

P = "http://127.0.0.1:28741"
results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok)))
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}"[:240], flush=True)


def http(path, body=None, timeout=300):
    req = urllib.request.Request(P + path, data=json.dumps(body).encode() if body else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


async def main():
    app = LocalAIApp()
    async with app.run_test(size=(170, 46)) as pilot:
        await pilot.pause(4)
        scr = app.screen
        check("main screen", isinstance(scr, MainScreen), app.title)
        check("GPU detected", app.ctx.gpu and "B60" in app.ctx.gpu.name, app.ctx.gpu.name if app.ctx.gpu else "-")
        check("provider up on 28741", http("/health") is not None)
        models = http("/v1/models")["data"]
        check("provider lists models", len(models) >= 5, f"{len(models)} models")

        async def go(view):
            nav = scr.query_one("#nav")
            nav.focus()
            idx = [c.id for c in nav.children].index(f"nav-{view}")
            nav.index = idx
            await pilot.pause(0.5)
            await pilot.press("enter")
            await pilot.pause(1)

        async def pick(menu_id, opt_id):
            m = scr.query_one(menu_id)
            m.focus()
            ids = [m.get_option_at_index(i).id for i in range(m.option_count)]
            m.highlighted = ids.index(opt_id)
            await pilot.press("enter")
            await pilot.pause(0.5)

        # ---------------------------------------------------------------- dashboard
        await go("dashboard")
        check("dashboard renders", scr.query_one("#content").current == "dashboard")

        # ---------------------------------------------------------- server & presets
        await go("server")
        sm = scr.query_one("#server-menu")
        ids = [sm.get_option_at_index(i).id for i in range(sm.option_count)]
        check("model profiles lists Start and the profiles",
              "act:start" in ids and any(i and i.startswith("preset:") for i in ids),
              f"{len(ids)} entries")
        await pick("#server-menu", "preset:xe-single")
        if any(o.id == "select" for o in app.screen.query_one("#pick-list").options):
            app.screen.query_one("#pick-list").highlighted = [o.id for o in app.screen.query_one("#pick-list").options].index("select")
            await pilot.press("enter")
        else:
            await pilot.press("escape")
        await pilot.pause(0.5)
        check("select preset xe-single", app.selected and app.selected.id == "xe-single", app.selected.name if app.selected else "")
        t0 = time.time()
        await pick("#server-menu", "act:start")
        for _ in range(240):
            await pilot.pause(1)
            if app.manager.state.phase in ("ready", "crashed"):
                break
        check("xe-single loads from the menu", app.manager.state.phase == "ready", f"{time.time() - t0:.0f}s")
        mid = next((m["id"] for m in models if m["id"].endswith("int8-1slot") and "128k" in m["id"]), None)
        r = await asyncio.to_thread(http, "/v1/chat/completions",
                                    {"model": mid, "messages": [{"role": "user", "content": "Write two sentences about GPUs."}],
                                     "max_tokens": 120, "reasoning_effort": "low"})
        check("chat through the provider", r["choices"][0]["message"].get("content"), r.get("usage"))
        await pilot.pause(4)
        snap = app.stats.snap
        check("dashboard stats update", snap.vram_used_gib is not None and (snap.total_requests if hasattr(snap, "total_requests") else 1),
              f"VRAM {snap.vram_used_gib} GiB via {snap.vram_source}")

        # switch to llama.cpp through the provider (unload, load the other engine)
        other = next((e for e in app.router.entries() if e.engine.id == "llama-cpp"), None)
        if other:
            t0 = time.time()
            r = await asyncio.to_thread(http, "/v1/chat/completions",
                                        {"model": other.id, "messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 60,
                                         "reasoning_effort": "low"}, 600)
            check("provider switches xe-serve -> llama.cpp", r["choices"][0]["finish_reason"] and
                  app.manager.state.preset and app.manager.state.preset.id == other.preset.id, f"{time.time() - t0:.0f}s {other.id}")
        else:
            print("SKIP  provider switches xe-serve -> llama.cpp: no llama.cpp model downloaded")
        await go("output")
        rows = [o.id for o in scr.query_one("#out-menu").options]
        kept = [f"out:{r.n}" for r in app.router.tape.list()]
        check("live output shows the replies", kept and set(kept) <= set(rows), f"{len(kept)} replies")
        # stop from the menu
        await go("server")
        sm = scr.query_one("#server-menu")
        ids = [sm.get_option_at_index(i).id for i in range(sm.option_count)]
        await pick("#server-menu", "act:stop")
        for _ in range(60):
            await pilot.pause(1)
            if app.manager.state.phase == "stopped":
                break
        check("stop from the menu", app.manager.state.phase == "stopped")

        # ----------------------------------------------------------------- engines
        await go("engines")
        em = scr.query_one("#engines-menu")
        eids = [em.get_option_at_index(i).id for i in range(em.option_count)]
        check("engine settings lists 3 engines", {f"eng:{e}:menu" for e in ("xe-serve", "llama-cpp", "strata")} <= set(eids), f"{len(eids)} entries")
        await pick("#engines-menu", "eng:llama-cpp:menu")
        check("an engine's actions open", len(app.screen_stack) == 3, type(app.screen).__name__)
        await pilot.press("escape"); await pilot.pause(0.5)

        # --------------------------------------------------------- models & storage
        await go("storage")
        for _ in range(30):
            await pilot.pause(1)
            if app.storage is not None:
                break
        check("storage scan", app.storage is not None and len(app.storage_rows) >= 6, f"{len(app.storage_rows)} rows")
        tbl = scr.query_one("#storage-table"); tbl.focus()
        await pilot.press("enter"); await pilot.pause(0.5)
        menu = [str(o.prompt) for o in app.screen.query_one("#modal-choices").options] if len(app.screen_stack) == 3 else []
        check("storage row menu", "Cancel" in menu and any(m.startswith("Mark") for m in menu), menu)
        await pilot.press("escape"); await pilot.pause(0.3)

        # ------------------------------------------------------------- recommended
        await go("recommend")
        for _ in range(30):
            await pilot.pause(1)
            if scr.query_one("#rec-menu").option_count > 3:
                break
        check("recommended list", scr.query_one("#rec-menu").option_count > 3, f"{scr.query_one('#rec-menu').option_count} entries")

        # -------------------------------------------------------------- benchmarks
        await go("bench")
        check("benchmarks menu", scr.query_one("#bench-menu").option_count >= 1)

        # -------------------------------------------------------------------- logs
        scr.query_one("#nav").focus()
        await pilot.press("l"); await pilot.pause(1)
        check("logs open full-screen", type(app.screen).__name__ == "LogScreen")
        await pilot.press("escape"); await pilot.pause(0.5)

        # ---------------------------------------------------------------- headless
        check("ui back on main", isinstance(app.screen, MainScreen))
        app.exit()
    fails = [n for n, ok in results if not ok]
    print(f"\n{len(results) - len(fails)}/{len(results)} passed" + (f"; FAILED: {fails}" if fails else ""))

asyncio.run(main())
sys.exit(not all(ok for _, ok in results))
