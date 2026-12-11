"""The adapter's HTTP surface with a stand-in for mote (a small script with mote's command line, /health and
/v1/chat/completions): the catalog without starting it, start on the first request with the right command line,
gateway fields taken out, the GPU owner asked first (its no passed on), release and the idle stop."""
import json
import os
import socket
import sys
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from mote_plugin import app as plugin

FAKE = r'''#!{python}
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
args = sys.argv[1:]
open({record!r}, "a").write(json.dumps(args) + "\n")
port = int(args[args.index("--port") + 1])
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        self._send({{"status": "ok"}})
    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        seen = json.loads(self.rfile.read(n) or b"{{}}")
        self._send({{"choices": [{{"message": {{"role": "assistant", "content": "hi"}}}}], "seen": seen}})
HTTPServer(("127.0.0.1", port), H).serve_forever()
'''


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture
def setup(tmp_path, monkeypatch):
    record = tmp_path / "argv.jsonl"
    binary = tmp_path / "mote" / "mote"
    binary.parent.mkdir()
    binary.write_text(FAKE.format(python=sys.executable, record=str(record)))
    binary.chmod(0o755)
    model = tmp_path / "UD-IQ1_M" / "Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf"
    model.parent.mkdir()
    model.write_bytes(b"GGUF")
    mmproj = tmp_path / "mmproj-F16.gguf"
    mmproj.write_bytes(b"GGUF")
    port = _free_port()
    for k, v in {"MOTE_BIN": str(binary), "MOTE_MODEL": str(model), "MOTE_MMPROJ": str(mmproj), "PACK": "UD-IQ1_M",
                 "CTX": None, "MOTE_PORT": port, "MOTE": f"http://127.0.0.1:{port}", "ASK_GATEWAY": False,
                 "BUDGET_GB": 12, "KEEP_ALIVE_S": 0, "START_TIMEOUT_S": 20, "LOG": tmp_path / "logs" / "mote.log"}.items():
        monkeypatch.setattr(plugin, k, v)
    monkeypatch.setattr(plugin.Server, "find_pid", staticmethod(lambda: None))
    monkeypatch.setattr(plugin, "SERVER", plugin.Server())
    yield {"record": record, "client": TestClient(plugin.app), "model": str(model), "mmproj": str(mmproj), "port": port}
    if plugin.SERVER.pid:
        try:
            os.kill(plugin.SERVER.pid, 9)
        except ProcessLookupError:
            pass


def test_catalog_without_starting(setup):
    [m] = setup["client"].get("/v1/models").json()["data"]
    assert m["id"] == "mote-qwen4-35b-a3b" and "mote" in m["aliases"]
    assert not setup["record"].exists()


def test_not_set_up(setup, monkeypatch):
    monkeypatch.setattr(plugin, "MOTE_MODEL", "")
    c = setup["client"]
    assert c.get("/v1/models").json()["data"] == []
    assert any(f["label"] == "Setup" for f in c.get("/plugin/status").json()["facts"])
    r = c.post("/v1/chat/completions", json={"messages": []})
    assert r.status_code in (404, 500)


def test_stopped(setup):
    c = setup["client"]
    st = c.get("/plugin/status").json()
    assert (st["ready"], st["busy"], st["workers"], st["state"]) == (False, False, [], "stopped")
    assert c.post("/plugin/release", json={}).json() == {"released": []}
    assert c.get("/props").status_code == 503


def test_first_request_starts_mote_and_forwards(setup):
    c = setup["client"]
    r = c.post("/v1/chat/completions", json={"model": "mote", "messages": [{"role": "user", "content": "x"}],
                                             "keep_alive": 300, "ctx_size": 8192, "temperature": 0.3})
    assert r.status_code == 200, r.text
    assert r.json()["seen"] == {"messages": [{"role": "user", "content": "x"}], "temperature": 0.3}
    [argv] = [json.loads(line) for line in setup["record"].read_text().splitlines()]
    assert argv == ["--no-agent", "--port", str(setup["port"]), "--mmproj", setup["mmproj"], setup["model"]]
    st = c.get("/plugin/status").json()
    assert st["ready"] and st["workers"][0]["id"] == "mote"
    c.post("/v1/chat/completions", json={"messages": []})            # the running one serves; no second start
    assert len(setup["record"].read_text().splitlines()) == 1
    assert c.post("/plugin/release", json={}).json() == {"released": ["mote"]}
    assert c.get("/plugin/status").json()["state"] == "stopped"


def test_another_model_is_not_ours(setup):
    r = setup["client"].post("/v1/chat/completions", json={"model": "gemma-4-12b", "messages": []})
    assert r.status_code == 404 and not setup["record"].exists()
    assert setup["client"].post("/plugin/load", json={"model": "gemma-4-12b"}).status_code == 404


def test_gpu_owner_says_no(setup, monkeypatch):
    monkeypatch.setattr(plugin, "ASK_GATEWAY", True)
    real = httpx.AsyncClient
    asked = []

    def refusing(*a, **kw):
        def answer(r):
            asked.append(json.loads(r.content))
            return httpx.Response(200, json={"granted": False, "reason": "GPU 0: gemma-4-12b is busy"})
        return real(transport=httpx.MockTransport(answer), timeout=5)
    monkeypatch.setattr(plugin.httpx, "AsyncClient", refusing)
    r = setup["client"].post("/plugin/load", json={"model": "mote"})
    assert r.status_code == 409 and "gemma-4-12b is busy" in r.json()["detail"]
    assert asked == [{"purpose": "mote UD-IQ1_M", "gpu": 0, "need_mb": 12 * 1024, "plugin": "mote"}]
    assert not setup["record"].exists()


def test_idle_stop(setup, monkeypatch):
    monkeypatch.setattr(plugin, "KEEP_ALIVE_S", 1)
    with TestClient(plugin.app) as c:      # one event loop for all requests, as under uvicorn (the timer lives there)
        assert c.post("/v1/chat/completions", json={"messages": []}).status_code == 200
        deadline = time.time() + 10
        while time.time() < deadline and c.get("/plugin/status").json()["state"] != "stopped":
            time.sleep(0.3)
        assert c.get("/plugin/status").json()["state"] == "stopped"
