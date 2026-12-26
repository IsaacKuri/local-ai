"""Benchmark scores, the agentic tasks and the page's data."""
import json

import pytest
from localai_cli.bench import agentic, runner, scoring
from localai_cli.bench.server import BenchServer

TASKS = {t["id"]: t for t in agentic.load_tasks()}
ITEM = {"prompt": "p", "category": "math", "status": "done", "started": 1, "correct": True, "seconds": 60, "sig": "s"}
PROMPTS = {"p": {"category": "math", "sig": "s"}, "q": {"category": "time", "sig": "s"}, "t": {"category": "agent", "sig": "s"}}


def run_of(*items, started=1, options=None):
    return {"started": started, "options": options or {}, "items": [{"model": "m", **ITEM, **i} for i in items]}


def test_points():
    assert scoring.points(1, 0, "single") == 100
    assert scoring.points(1, 60, "single") == pytest.approx(85)
    assert scoring.points(1, 1e9, "single") == pytest.approx(70)
    assert scoring.points(0, 0, "single") == 0
    assert scoring.points(1, 1e9, "single") > scoring.points(0.5, 0, "single")      # being right comes first


def test_leaderboard():
    rows = scoring.leaderboard([run_of({}, {"prompt": "q", "correct": False}, {"prompt": "t", "correct": None, "quality": 0.5, "seconds": 120})], PROMPTS)
    assert rows[0]["single"]["score"] == pytest.approx(42.5) and rows[0]["single"]["done"] == rows[0]["single"]["total"] == 2
    assert rows[0]["agentic"]["score"] == pytest.approx(42.5) and rows[0]["agentic"]["accuracy"] == 0.5


def test_what_counts():
    # an older version of a prompt, one that is gone, one that never ran, and more than the last few results
    old = [run_of({"sig": "other"}), run_of({"prompt": "gone"}), run_of({"status": "error", "correct": None, "started": None})]
    assert scoring.leaderboard(old, PROMPTS) == []
    many = [run_of({"correct": n < scoring.REPEATS}) for n in range(6)]               # newest first
    assert scoring.leaderboard(many, PROMPTS)[0]["single"]["accuracy"] == 1
    # a reply that broke off is a wrong answer; other settings are a row of their own; an older id is the same model
    rows = scoring.leaderboard([run_of({"status": "error", "correct": None}), run_of({}, options={"reasoning": "low"})], PROMPTS)
    assert {r["settings"]: r["single"]["accuracy"] for r in rows} == {"": 0, "reasoning low": 1}
    assert len(scoring.leaderboard([run_of({}), run_of({"model": "old"})], PROMPTS, lambda m: {"old": "m"}.get(m, m))) == 1


def test_complete_results_lead():
    rows = scoring.leaderboard([run_of({"model": "easy", "seconds": 0}, {"model": "all"}, {"model": "all", "prompt": "q"})], PROMPTS)
    assert [r["model"] for r in rows] == ["all", "easy"]


def solve(world, task):
    for g in task["goal"]:
        if "action" in g:
            assert world.call(g["action"], json.dumps(g["args"])) == "ok"
        elif "file" in g:
            text = world.files[g["file"]]
            for a, b in (("8042", "8402"), ("totals.calc", "totals.order_total"), ("def calc(", "def order_total("),
                         ("import calc", "import order_total"), (" calc(", " order_total(")):
                text = text.replace(a, b)
            assert world.call("write_file", {"path": g["file"], "content": text}) == "ok"
    return " ".join(str(g["reply"]) for g in task["goal"] if "reply" in g)


@pytest.mark.parametrize("task", TASKS.values(), ids=TASKS)
def test_task_is_solvable(task):
    world = agentic.World(task)
    assert world.grade("")[0] < 1                                  # not done yet
    share, checks = world.grade(solve(world, task))
    assert share == 1, checks
    names = {t["function"]["name"] for t in world.tools()}
    assert {g["action"] for g in task["goal"] if "action" in g} <= names


def test_doing_more_than_asked_fails():
    world = agentic.World(TASKS["agent-refund"])
    solve(world, TASKS["agent-refund"])
    world.call("refund", {"order_id": "O-7001", "amount": 45})
    assert world.grade("")[0] == 0
    world = agentic.World(TASKS["agent-rename"])
    solve(world, TASKS["agent-rename"])
    world.call("write_file", {"path": "CHANGELOG.md", "content": ""})
    assert world.grade("")[0] == 0


def test_tools_answer_mistakes():
    world = agentic.World(TASKS["agent-restock"])
    for name, args in (("order_article", "{"), ("order_article", {"article": "A-02"}), ("nope", {}), ("find_records", {"table": "x"}),
                       ("find_records", {"table": "stock", "page": "x"}), ("read_file", {}), ("read_file", {"path": "x"}), ("read_file", "[]")):
        assert world.call(name, args if isinstance(args, str) else json.dumps(args)).startswith("error"), (name, args)
    assert not world.done
    page = json.loads(world.call("find_records", {"table": "stock", "page": 3}))
    assert page["pages"] == 3 and [r["article"] for r in page["records"]] == ["A-11", "A-12"]
    busy = agentic.World(TASKS["agent-invoice-total"])
    assert [busy.call("find_records", {"table": "rates"}).startswith("error") for _ in range(3)] == [True, True, False]


def test_attempt_loops_until_the_model_stops():
    task, asked = TASKS["agent-refund"], []

    def ask(body):
        asked.append(json.loads(json.dumps(body)))
        call = [{"id": "c1", "type": "function", "function": {"name": "refund", "arguments": '{"order_id": "O-7044", "amount": "47.6"}'}}]
        return {"content": "" if len(asked) == 1 else "done", "tool_calls": call if len(asked) == 1 else [], "seconds": 2,
                "usage": {"prompt_tokens": 10 * len(asked), "completion_tokens": 5}, "decode_tps": 4}
    did = agentic.attempt(task, {"model": "m"}, ask, lambda: 100)
    assert did["quality"] == 1 and did["error"] is None and asked[1]["messages"][-1] == {"role": "tool", "tool_call_id": "c1", "content": "ok"}
    total = runner.together(did["turns"])
    assert total["seconds"] == 4 and total["usage"] == {"prompt_tokens": 20, "completion_tokens": 10} and total["decode_tps"] == pytest.approx(4)

    def forever(body):
        return {"content": "", "seconds": 1, "tool_calls": [{"id": "x", "function": {"name": "list_files", "arguments": ""}}]}
    assert "still not done" in agentic.attempt(task, {}, forever, lambda: 100)["error"]


def test_page_data(tmp_path):
    import http.client
    b = BenchServer("http://127.0.0.1:1/v1", tmp_path, memory=lambda e, p, c: {"at": [e, p, c]} if p == "x" else None)
    b.runner.prompts = PROMPTS
    (tmp_path / "runs/r1.json").write_text(json.dumps({**run_of({}), "id": "r1", "state": "done", "models": ["m"]}))
    (tmp_path / "runs/broken.json").write_text("{")
    assert b.start(28745) is None

    def get(path):
        c = http.client.HTTPConnection("127.0.0.1", b.port, timeout=10)
        c.request("GET", path)
        r = c.getresponse()
        return r.status, r.read()
    try:
        for path in ("/", "/app.js", "/charts.js"):
            assert get(path)[0] == 200
        assert json.loads(get("/api/leaderboard")[1])["rows"][0]["single"]["score"] == pytest.approx(85)
        assert json.loads(get("/api/leaderboard?run=nope")[1])["rows"] == []
        assert [r["id"] for r in json.loads(get("/api/runs")[1])["runs"]] == ["r1"]
        assert json.loads(get("/api/memory?engine=e&preset=x&context=5")[1]) == {"at": ["e", "x", 5]}
        assert get("/api/memory?engine=e&preset=y")[0] == 404
    finally:
        b.stop()


def test_a_changed_profile_starts_over():
    """Per prompt: running only one suite again keeps the results of the other."""
    old = run_of({"setup": "a", "correct": False}, {"setup": "a", "prompt": "q"})
    rows = scoring.leaderboard([run_of({"setup": "b"}), old], PROMPTS)
    assert rows[0]["single"]["accuracy"] == 1 and rows[0]["single"]["done"] == 2
    assert scoring.signature({"prompt": "x", "max_tokens": 1}) == scoring.signature({"prompt": "x", "max_tokens": 2})
