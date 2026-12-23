"""The provider's API dialects: names, refusals before loading, and an engine that ends a reply early."""
import asyncio
import json
from types import SimpleNamespace

import pytest

from conftest import call
from localai_cli import httpio
from localai_cli.entries import normalize_effort, prepare_openai


def engine_reply(headers, body=b"", exc=None):
    async def go():
        r = asyncio.StreamReader()
        if body:
            r.feed_data(body)
        r.set_exception(exc) if exc else r.feed_eof()
        return await httpio.EngineResponse(200, headers, [], r, None).read()
    return asyncio.run(go())


def test_a_reply_the_engine_cut_off_is_an_error():
    assert engine_reply([("Content-Length", "3")], b"abc") == b"abc"
    assert engine_reply([], b"abc") == b"abc"
    for headers in ([("Content-Length", "10")], [("Transfer-Encoding", "chunked")]):
        with pytest.raises(asyncio.IncompleteReadError):
            engine_reply(headers, b"3\r\nabc\r\n")
    for headers in ([], [("Content-Length", "10")], [("Transfer-Encoding", "chunked")]):
        with pytest.raises(asyncio.IncompleteReadError):        # not a ConnectionError: that means the client left
            engine_reply(headers, exc=ConnectionResetError())


def test_effort_names():
    levels = ["none", "low", "high"]
    assert [normalize_effort(v, levels) for v in (None, True, "auto", False, "off", "low", "medium", "max")] == \
        [None, None, None, "none", "none", "low", "high", "high"]


@pytest.mark.parametrize("always,kw", [(False, {"enable_thinking": False}), (True, None)])
def test_messages_thinking_switch(always, kw):
    """A model that always thinks doesn't get a switch it can't take."""
    e = SimpleNamespace(preset=SimpleNamespace(id="p"), thinking_always=always)
    router = SimpleNamespace(served_name={"p": "engine-name"}, efforts=lambda e: [], thinking_default_off=lambda e: False,
                             reasoning_by_default=lambda e: False)
    d = prepare_openai(router, e, "/v1/messages", {"model": "x", "thinking": {"type": "disabled"}})
    assert d["model"] == "engine-name" and d.get("chat_template_kwargs") == kw


def test_every_dialect_answers(served):
    code, text = call("/v1/models")
    mid = json.loads(text)["data"][0]["id"]
    msg = [{"role": "user", "content": "hello"}]
    code, text = served.chat("hello", stream=False)
    want = json.loads(text)["choices"][0]["message"]["content"]
    assert code == 200 and want and json.loads(text)["model"] == "fake-small"
    assert json.loads(call(f"/v1/models/{mid}")[1])["id"] == mid and call("/v1/models/nope")[0] == 404
    code, text = call("/api/chat", {"model": mid, "messages": msg, "stream": False})
    assert code == 200 and json.loads(text)["message"]["content"] == want
    code, text = call("/api/chat", {"model": mid, "messages": msg})
    parts = [json.loads(x) for x in text.splitlines()]
    assert "".join(p["message"]["content"] for p in parts) == want and parts[-1]["done"]
    assert json.loads(call("/api/v0/models")[1])["data"][0]["id"]
    code, text = call("/api/v0/chat/completions", {"model": mid, "messages": msg, "stream": False})
    assert code == 200 and json.loads(text)["choices"][0]["message"]["content"] == want
    code, text = call("/api/v1/chat", {"model": mid, "input": "hello"})
    assert code == 200 and want in text
    code, text = call("/api/v1/chat", {"model": mid, "input": "hello", "stream": True})
    assert code == 200 and "event: " in text and "error" not in text


def test_refused_before_loading(served):
    m = {"model": "fake-small"}
    assert call("/api/generate", {**m, "prompt": "x", "raw": True})[0] == 400
    assert call("/api/generate", {**m, "prompt": "x", "suffix": "y"})[0] == 400
    assert call("/v1/completions", {**m, "prompt": "x"})[0] == 400
    assert call("/v1/embeddings", {**m, "input": "x"})[0] == 400
    assert call("/v1/chat/completions", {"model": "nope", "messages": []})[0] == 404
    assert call("/v1/responses/abc")[0] == 404 and call("/v1/nope")[0] == 404
    assert served.mgr.state.phase == "stopped"


def test_an_engine_that_dies_while_writing(served):
    """Its stream just ends. The client must hear that, and the next request, sent at once, loads the model again."""
    m = {"model": "fake-small"}
    code, text = served.chat("unframed")
    assert code == 200 and "three" in text and "error" not in text
    for path, how, body in (("/v1/chat/completions", "drop", {"stream": True}), ("/api/chat", "linger", {})):
        code, text = call(path, {**m, "messages": [{"role": "user", "content": how}], **body})
        assert code == 200 and "one" in text and "before the reply was complete" in text
        code, text = served.chat("hello")
        assert code == 200 and "three" in text
