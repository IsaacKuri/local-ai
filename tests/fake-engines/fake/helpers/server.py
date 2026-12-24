"""Scripted OpenAI-style server. The last user message picks the behaviour: noise, short-noise, late-noise,
stall, hollow (tokens, no text), empty (finished, no text), nan (error of a damaged model), silent (no answer at all), crash, cut (closes mid-reply), unframed (the reply ends with the connection), drop (the same, but it dies mid-reply), linger linger (drop, but its process takes 2 s to exit), slow, chatty (prints a lot first), error-event (a damaged model's error inside the stream); anything else gets a normal reply."""
import json
import os
import socket
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

if os.environ.get("FAKE_EAT_MB"):
    x = bytearray(int(os.environ["FAKE_EAT_MB"]) << 20)
    print("ate", len(x), flush=True)
time.sleep(float(os.environ.get("FAKE_LOAD_S", 0)))
if os.environ.get("FAKE_MODE") == "load-crash":
    print("error: out of device memory", flush=True)
    sys.exit(4)
print("env", json.dumps({k: v for k, v in os.environ.items() if k.startswith("IK_") or k == "CTX"}), flush=True)
BAD = "\ufffd"
TOKENS = [0]
DAMAGED = []            # after the message 'damage' it answers everything with readable nonsense


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, body, ctype="application/json", code=200):
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        self._send(b"fake:running 0\nfake:tokens %d\n" % TOKENS[0], "text/plain") if self.path == "/metrics" else self._send({"pid": os.getpid()})

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        msg = (data.get("messages") or [{"content": data.get("input", "")}])[-1]["content"]
        mode = os.environ.get("FAKE_MODE") or str(msg).split()[0]
        pieces = {"noise": [BAD * 20] * 40, "short-noise": [BAD * 6], "late-noise": ["fine words here "] * 40 + [BAD * 20] * 40}.get(
            mode, ["one ", "two ", "three"])
        if mode == "crash":
            print("error: device lost", flush=True)
            os._exit(9)
        if mode == "chatty":
            print("a line of the log\n" * 20000, flush=True)
        if mode == "silent":
            time.sleep(60)
        if mode == "damage":
            DAMAGED.append(1)
        elif DAMAGED:
            pieces = ["99999a1a1a18888 "] * 60
        elif str(msg).startswith("Write the numbers from 1 to 20"):
            pieces = [" ".join(str(i) for i in range(1, 21))]
        elif str(msg).startswith("Capital of France"):
            pieces = ["Paris, Tokyo, perro"]
        elif mode == "zeros":
            pieces = ["00100 "] * 200
        if mode == "nan":
            self._send({"error": {"message": "all scores are NaN"}}, code=500)
            return
        usage = {"usage": {"completion_tokens": 200}} if mode == "empty" else {}
        if mode == "empty":
            pieces = [""]
        if mode == "same":
            pieces = ["!" * 20] * 15
        if not data.get("stream"):
            text = "".join(pieces)
            if self.path == "/v1/responses":
                self._send({"object": "response", "model": "x", "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}]})
            elif self.path == "/v1/messages":
                self._send({"type": "message", "model": "x", "content": [{"type": "text", "text": text}]})
            else:
                self._send({"model": "x", "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}], **usage})
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        framed = mode not in ("unframed", "drop", "linger")      # like xe-serve: the reply ends with the connection
        self.send_header(*(("Transfer-Encoding", "chunked") if framed else ("Connection", "close")))
        self.end_headers()

        def ev(obj, raw=None):
            b = raw or f"data: {json.dumps(obj)}\n\n".encode()
            self.wfile.write(f"{len(b):x}\r\n".encode() + b + b"\r\n" if framed else b)
            self.wfile.flush()

        def text(t):
            if self.path == "/v1/messages":
                ev({"type": "content_block_delta", "delta": {"type": "text_delta", "text": t}})
            elif self.path == "/v1/responses":
                ev({"type": "response.output_text.delta", "delta": t})
            else:
                ev({"model": "x", "choices": [{"index": 0, "delta": {"content": t}}]})
        try:
            if mode == "error-event":
                ev({"error": {"message": "all scores are NaN"}})
                return
            if mode == "slow":                      # a long prompt: pings, then text
                for _ in range(15):
                    ev(None, b": ping\n\n")
                    time.sleep(0.2)
            if mode == "hollow":
                for _ in range(300):
                    TOKENS[0] += 1000
                    ev(None, b": ping\n\n")
                    time.sleep(0.1)
            if mode in ("fades", "thin"):                # text, then tokens without any
                text("a few words ")
                for _ in range(300 if mode == "fades" else 0):
                    TOKENS[0] += 400
                    ev(None, b": ping\n\n")
                    time.sleep(0.05)
                pieces, usage = [], {"usage": {"completion_tokens": 5000}}
            for i, t in enumerate(pieces):
                text(t)
                if i == 0 and mode == "stall":
                    for _ in range(300):
                        ev(None, b": ping\n\n")
                        time.sleep(0.2)
                if i == 0 and mode in ("drop", "linger"):
                    if mode == "linger":
                        self.server.socket.shutdown(socket.SHUT_RDWR)
                        self.connection.shutdown(socket.SHUT_RDWR)
                        time.sleep(2)
                    os._exit(9)
                if i == 0 and mode == "cut":
                    self.close_connection = True
                    self.connection.close()
                    return
            ev({"model": "x", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], **usage})
            ev(None, b"data: [DONE]\n\n")
            if framed:
                self.wfile.write(b"0\r\n\r\n")
        except OSError:
            pass


ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
