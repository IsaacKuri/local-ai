"""What a stranger on the network, or a website open in a browser here, can do to the provider and engine ports."""
import json
import re
import socket
import time

import pytest

from localai_cli import httpio, lanwin, provider, security
from localai_cli.idle import Settings

LAN = 28749
BODY = json.dumps({"model": "fake-small", "messages": [{"role": "user", "content": "hello"}]}).encode()


def raw(port, data, wait=5):
    with socket.create_connection(("127.0.0.1", port), 5) as s:
        s.settimeout(wait)
        out = b""
        try:
            s.sendall(data)
            while b := s.recv(65536):
                out += b
        except (TimeoutError, ConnectionError):
            pass
        return out


def post(headers="", host="127.0.0.1", path="/v1/chat/completions", body=BODY):
    return f"POST {path} HTTP/1.1\r\nHost: {host}\r\n{headers}Content-Length: {len(body)}\r\n\r\n".encode() + body


def code(answer):
    return int(answer.split()[1]) if answer else 0


@pytest.fixture
def lan(served):
    security._store = None
    key = security.store().add("test")[1]
    assert served.router.open_lan(LAN) is None
    yield f"Authorization: Bearer {key}\r\n"
    security._store = None


def test_network_needs_a_key_before_the_body_is_read(served, lan):
    t0 = time.time()
    big = b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 10737418240\r\n\r\n"
    assert code(raw(LAN, big)) == 401 and time.time() - t0 < 4       # answered without waiting for the body
    assert code(raw(LAN, post())) == 401
    assert code(raw(LAN, post("Authorization: Bearer \xe9\r\n"))) == 401
    assert code(raw(LAN, post(lan))) == 200
    for path in ("/", "/status", "/v1/models", "/api/tags", "/metrics"):
        assert code(raw(LAN, f"GET {path} HTTP/1.1\r\nHost: x\r\n\r\n".encode())) == 401, path


def test_the_401_arrives_even_with_a_large_body(served, lan):
    assert code(raw(LAN, post(body=b"x" * (3 << 20)))) == 401


@pytest.mark.parametrize("head", ["Content-Length: 999999999999", "Transfer-Encoding: chunked\r\n\r\nFFFFFFFFFF"])
def test_body_limit(served, lan, head):
    assert code(raw(LAN, f"POST /v1/chat/completions HTTP/1.1\r\n{lan}{head}\r\n\r\n".encode())) == 413


def test_chunked_bodies_and_nonsense(served, lan):
    head = f"POST /v1/chat/completions HTTP/1.1\r\n{lan}Transfer-Encoding: chunked\r\n\r\n".encode()
    half = len(BODY) // 2
    chunks = b"".join(b"%x\r\n%s\r\n" % (len(c), c) for c in (BODY[:half], BODY[half:]))
    assert code(raw(LAN, head + chunks + b"0\r\n\r\n")) == 200
    assert code(raw(LAN, head + b"-5\r\n")) == 400
    assert code(raw(LAN, f"POST / HTTP/1.1\r\n{lan}Content-Length: -1\r\n\r\n".encode())) == 400
    assert code(raw(LAN, b"GET / HTTP/1.1\r\nX: " + b"a" * 200000 + b"\r\n\r\n")) == 431


def test_waiting_connections_are_limited(served, lan):
    socks = [socket.create_connection(("127.0.0.1", LAN)) for _ in range(provider.LAN_PENDING_MAX + 20)]
    time.sleep(0.5)
    assert served.router._lan_pending == provider.LAN_PENDING_MAX
    [s.close() for s in socks]
    time.sleep(0.5)
    assert served.router._lan_pending == 0 and code(raw(LAN, post(lan))) == 200


def test_malformed_json_is_answered(served, lan):
    deep = b'{"model":"fake-small","messages":' + b"[" * 100000 + b"]" * 100000 + b"}"
    mid = b'{"model":"fake-small","messages":' + b"[" * 3000 + b"]" * 3000 + b"}"
    for body in (deep, mid, b"[1]", b"{", b'{"model":"fake-small","messages":[],"stream_options":5,"tools":7,"response_format":[]}'):
        assert 200 <= code(raw(LAN, post(lan, body=body))) < 600, body[:60]
    assert code(raw(LAN, post(lan))) == 200


@pytest.mark.parametrize("path", ["/v1/responses/../../metrics", "/v1/responses/%2e%2e/metrics", "/v1/responses/a/../../../slots",
                                  "/v1/responses/x?a=/../metrics/.."])
def test_engine_endpoints_stay_hidden(served, lan, path):
    served.chat("hello")
    a = raw(LAN, f"GET {path} HTTP/1.1\r\nHost: x\r\n{lan}\r\n".encode())
    assert b"fake:running" not in a and (code(a) == 404 or "?" in path)


@pytest.mark.parametrize("port", [28741, 28742])
@pytest.mark.parametrize("headers,host,ok", [
    ("", "127.0.0.1:1", True), ("", "localhost", True), ("", "[::1]:1", True), ("", "192.168.1.5:18740", True),
    ("Origin: http://localhost:3000\r\n", "localhost", True),
    ("Origin: null\r\n", "localhost", False), ("Origin: https://evil.example\r\n", "localhost", False),
    ("Origin: http://localhost.evil.example\r\n", "localhost", False),
    ("", "evil.example:18740", False), ("", "127.0.0.1.evil.example", False), ("", "localhost.evil.example", False)])
def test_websites_cannot_use_the_ports(served, port, headers, host, ok):
    served.chat("hello")
    a = raw(port, post(headers + "Content-Type: text/plain\r\n", host))
    assert (code(a) == 200) is ok and (ok or code(a) == 403), a[:200]


def test_one_request_per_connection_on_the_engine_port(served):
    served.chat("hello")
    assert raw(28742, post("Connection: keep-alive\r\n") + post("Origin: https://evil.example\r\n"), 3).count(b"HTTP/1.1 200") == 1


def test_local_key_covers_the_engine_port(served, lan):
    served.chat("hello")
    s = Settings.load()
    s.require_key_local = True
    s.save()
    assert code(raw(28742, post())) == 401 and code(raw(28742, post(lan))) == 200


def test_a_tunnel_name_works_with_a_key(served, lan):
    assert code(raw(28741, post(host="my-tunnel.example"))) == 403
    assert code(raw(28741, post(lan, host="my-tunnel.example"))) == 200


def test_header_injection():
    assert httpio.parse_head(b"GET / HTTP/1.1\r\nA: b\nEvil: 1\r\n\r\n") is None
    assert httpio.parse_head(b"GET / HTTP/1.1\r\nA: b\r\n\r\n").headers == [("A", "b")]


def test_rejected_requests_are_shown_without_escape_codes(served, lan):
    raw(LAN, b"GET /\x1b]0;owned\x07 HTTP/1.1\r\n\r\n")
    assert security.store().last_failure.isprintable()


@pytest.mark.parametrize("allow", ["LocalSubnet'); Start-Process calc; ('", "", "all", "10.0.0.1-x", "$(calc)"])
def test_the_administrator_script_takes_addresses_only(monkeypatch, allow):
    seen = []
    monkeypatch.setattr(lanwin, "_elevated", lambda script, timeout=0: seen.append(script))
    assert lanwin.setup(18748, allow) and not seen
    assert lanwin.setup(18748, "192.168.1.20, 192.168.1.0/28,10.0.0.1-10.0.0.9") is None
    assert "@('192.168.1.20','192.168.1.0/28','10.0.0.1-10.0.0.9')" in seen[0]
    assert lanwin.setup(18748, "LocalSubnet") is None


def test_an_imported_file_cannot_open_the_network(home):
    import zipfile
    from localai_cli import backup
    Settings.load().save()
    z = home / "x.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr(backup.MANIFEST, '{"format": 1}')
        f.writestr("config/provider-keys.json", '{"keys": [{"id": "x"}]}')
        f.writestr("config/settings.json", json.dumps({"lan_enabled": True, "lan_allow": "'evil", "reply_checks": {"stall_min": 5}}))
        f.writestr("config/../../escape", "x")
    backup.import_(z)
    s = Settings.load()
    assert not s.lan_enabled and s.lan_allow == "LocalSubnet" and s.guards["all"]["stall_min"] == 5
    assert json.loads((home / "config/provider-keys.json").read_text()) == {"secret": True}


def test_the_engine_never_sees_keys_or_origins():
    import asyncio

    async def go():
        got = asyncio.Future()

        async def h(r, w):
            got.set_result(await r.readuntil(b"\r\n\r\n"))
            w.write(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n")
        srv = await asyncio.start_server(h, "127.0.0.1", 28745)
        await httpio.engine_request("127.0.0.1", 28745, "POST", "/x", b"{}", [
            ("Authorization", "Bearer s3cret"), ("X-Api-Key", "s3cret"), ("Cookie", "s3cret"), ("Origin", "http://localhost"), ("X-Ok", "1")])
        srv.close()
        return await got
    head = asyncio.run(go())
    assert b"s3cret" not in head and b"Origin" not in head and b"X-Ok: 1" in head


def test_dependencies_are_pinned():
    from conftest import REPO
    for lock in ("cli/requirements.lock", "tests/requirements.lock"):
        t = (REPO / lock).read_text()
        pins = re.findall(r"^([a-z0-9-]+)==\S+ \\\n    --hash=sha256:[0-9a-f]{64}", t, re.M)
        assert len(pins) == t.count("==") and pins
        for req in ("cli/requirements.txt",) + (("tests/requirements.txt",) if "tests" in lock else ()):
            assert {re.match(r"[\w-]+", x)[0] for x in (REPO / req).read_text().split("\n") if x} <= set(pins)
    for f in (REPO / ".github/workflows").glob("*.yml"):
        for use in re.findall(r"uses: (\S+)", f.read_text()):
            assert re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", use), f"{f.name}: {use} is not pinned to a commit"
    assert re.fullmatch(r"3\.\d+\n", (REPO / ".python-version").read_text())
