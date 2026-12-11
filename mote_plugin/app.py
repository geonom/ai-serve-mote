"""mote as an ai-serve `llm` plugin (ai-serve docs/plugins.md): this small server is what ai-serve starts and talks
to. It starts mote (github.com/ddalcu/mote: Qwen4-35B-A3B in Zig + Metal on Apple Silicon) only when a request needs
it, after asking ai-serve's GPU manager for the memory mote will take (it fills 80 % of Metal's working set with the
weights and the context); forwards the OpenAI API; stops mote on `release`, or after MOTE_KEEP_ALIVE idle seconds so
the Mac's memory is free again.

mote answers one request at a time and binds 127.0.0.1 itself. Settings: .env (written by setup.sh, see
.env.example). Rules without I/O: rules.py."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Any, Optional

import httpx
import psutil
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from mote_plugin import rules

HERE = Path(__file__).resolve().parent.parent
logger = logging.getLogger("mote-plugin")


def _load_env() -> None:
    f = HERE / ".env"
    if not f.is_file():
        return
    for line in f.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def _int(name: str, default: Optional[int]) -> Optional[int]:
    value = os.environ.get(name)
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        return default


_load_env()
MOTE_BIN = os.environ.get("MOTE_BIN") or str(HERE / "mote" / "mote")
MOTE_MODEL = os.environ.get("MOTE_MODEL", "")          # the pack's first shard
MOTE_MMPROJ = os.environ.get("MOTE_MMPROJ", "")        # the vision tower; empty = text only
PACK = os.environ.get("MOTE_PACK", "")
CTX = _int("MOTE_CTX", None)
MOTE_PORT = _int("MOTE_PORT", 8091)
START_TIMEOUT_S = _int("MOTE_START_TIMEOUT", 600)
KEEP_ALIVE_S = _int("MOTE_KEEP_ALIVE", 600)
BUDGET_GB = _int("MOTE_GPU_BUDGET_GB", None)           # from `mote models` at setup
ASK_GATEWAY = os.environ.get("MOTE_ASK_GATEWAY", "1") != "0"
GATEWAY = os.environ.get("AI_SERVE_URL", "http://127.0.0.1:8030").rstrip("/")
LOG = HERE / "logs" / "mote.log"
MOTE = f"http://127.0.0.1:{MOTE_PORT}"


class Server:
    """mote's API server process: started here, or adopted when one of this install already runs on MOTE_PORT."""

    def __init__(self):
        self.proc: Optional[subprocess.Popen] = None
        self.pid: Optional[int] = None
        self.inflight = 0
        self.last_used = 0.0
        self.lock = asyncio.Lock()
        self.keep_alive: Optional[asyncio.Task] = None
        self.error: Optional[str] = None

    @staticmethod
    def find_pid() -> Optional[int]:
        """A mote of *this* install serving on MOTE_PORT (by its program's real path, never by name alone)."""
        own = os.path.realpath(MOTE_BIN)
        for p in psutil.process_iter(["pid", "exe", "cmdline"]):
            try:
                cmd = p.info["cmdline"] or []
                if (os.path.realpath(p.info["exe"] or "") == own and "--no-agent" in cmd
                        and str(MOTE_PORT) in cmd):
                    return p.info["pid"]
            except (psutil.Error, TypeError, ValueError):
                continue
        return None

    def alive(self) -> bool:
        if self.pid and psutil.pid_exists(self.pid):
            try:
                return psutil.Process(self.pid).status() != psutil.STATUS_ZOMBIE
            except psutil.Error:
                return False
        self.pid = self.find_pid()
        return self.pid is not None

    @staticmethod
    async def healthy() -> bool:
        try:
            async with httpx.AsyncClient(timeout=2.0) as c:
                r = await c.get(f"{MOTE}/health")
            return r.status_code == 200 and r.json().get("status") == "ok"
        except (httpx.HTTPError, ValueError, AttributeError):
            return False

    async def state(self) -> str:
        return rules.state_of(self.alive(), await self.healthy())

    # ---- starting
    async def _reserve(self) -> Optional[str]:
        """The memory mote will take, from ai-serve's GPU manager (it unloads idle models for it; a fast no
        otherwise). None when not asked (MOTE_ASK_GATEWAY=0 or no budget known)."""
        if not ASK_GATEWAY or not BUDGET_GB:
            return None
        try:
            async with httpx.AsyncClient(timeout=120.0) as c:
                r = await c.post(f"{GATEWAY}/api/coordination/gpu-preflight", json={
                    "purpose": f"mote {PACK}"[:80], "gpu": 0, "need_mb": BUDGET_GB * 1024, "plugin": "mote"})
                d = r.json()
        except (httpx.HTTPError, ValueError) as e:
            raise HTTPException(status_code=503, detail=f"ai-serve (the GPU owner) not reachable at {GATEWAY}: {e}")
        if r.status_code != 200 or not d.get("granted"):
            raise HTTPException(status_code=409, detail=f"Can't start mote now: {d.get('detail') or d.get('reason') or d}")
        return d.get("reservation_id")

    @staticmethod
    async def _settle(rid: Optional[str], pid: Optional[int]) -> None:
        if not rid:
            return
        try:
            async with httpx.AsyncClient(timeout=10.0) as c:
                if pid:
                    await c.post(f"{GATEWAY}/api/coordination/reservations/{rid}/confirm", json={"pid": pid})
                else:
                    await c.delete(f"{GATEWAY}/api/coordination/reservations/{rid}")
        except httpx.HTTPError:
            pass

    async def start(self) -> None:
        if not (os.path.isfile(MOTE_BIN) and os.access(MOTE_BIN, os.X_OK) and os.path.isfile(MOTE_MODEL)):
            raise HTTPException(status_code=500, detail=(
                f"mote is not set up: need {MOTE_BIN} and MOTE_MODEL ({MOTE_MODEL or 'unset'}) -- run ./setup.sh"))
        mmproj = MOTE_MMPROJ if MOTE_MMPROJ and os.path.isfile(MOTE_MMPROJ) else None
        rid = await self._reserve()
        LOG.parent.mkdir(exist_ok=True)
        log = open(LOG, "w", encoding="utf-8")
        try:
            # cwd = the binary's folder: mote reads its Metal kernels from beside itself
            self.proc = subprocess.Popen(rules.command(MOTE_BIN, MOTE_MODEL, mmproj, MOTE_PORT, CTX),
                                         cwd=os.path.dirname(MOTE_BIN), stdin=subprocess.DEVNULL, stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True)
        except OSError:
            await self._settle(rid, None)
            raise
        finally:
            log.close()
        self.pid, self.error = self.proc.pid, None
        await self._settle(rid, self.proc.pid)
        logger.info(f"Started mote (pid {self.pid}) on 127.0.0.1:{MOTE_PORT}")

    async def ready(self, timeout_s: float = START_TIMEOUT_S) -> None:
        async with self.lock:
            st = await self.state()
            if st == "ready":
                return
            if st == "stopped":
                await self.start()
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if await self.healthy():
                return
            if self.proc is not None and self.proc.poll() is not None:
                code, self.proc, self.pid = self.proc.returncode, None, None
                self.error = f"mote exited while loading (code {code}); see /plugin/logs"
                raise HTTPException(status_code=500, detail=self.error)
            if self.proc is None and not self.alive():
                raise HTTPException(status_code=500, detail="mote stopped while loading")
            await asyncio.sleep(1)
        raise HTTPException(status_code=504, detail=f"mote didn't finish loading in {int(timeout_s)} s")

    # ---- stopping
    async def stop(self) -> list:
        pid = self.pid if self.alive() else None
        if pid:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                await asyncio.to_thread(psutil.Process(pid).wait, 30)
            except psutil.NoSuchProcess:
                pass
            except psutil.TimeoutExpired:
                logger.warning(f"mote (pid {pid}) ignored SIGTERM for 30 s; killing it")
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        if self.proc is not None:
            try:
                self.proc.wait(timeout=5)
            except Exception:
                pass
        self.proc, self.pid = None, None
        if pid:
            logger.info("mote stopped")
        return ["mote"] if pid else []

    def busy(self) -> bool:
        return self.inflight > 0

    # ---- requests
    def begin(self) -> None:
        self.inflight += 1
        self.last_used = time.time()
        if self.keep_alive and not self.keep_alive.done():
            self.keep_alive.cancel()

    def end(self) -> None:
        self.inflight = max(0, self.inflight - 1)
        self.last_used = time.time()
        if KEEP_ALIVE_S and KEEP_ALIVE_S > 0 and self.inflight == 0:
            self.keep_alive = asyncio.create_task(self._idle_stop())

    async def _idle_stop(self) -> None:
        try:
            await asyncio.sleep(KEEP_ALIVE_S)
            if not self.busy():
                logger.info(f"mote idle for {KEEP_ALIVE_S} s; stopping it")
                await self.stop()
        except asyncio.CancelledError:
            pass


SERVER = Server()
app = FastAPI(title="mote plugin for ai-serve")


@app.get("/health")
async def health():
    return {"ok": True}


@app.get("/v1/models")
async def models():
    """The catalog, from the settings -- mote isn't started for it."""
    return rules.catalog(PACK if MOTE_MODEL else None, CTX)


@app.get("/plugin/status")
async def status():
    st = await SERVER.state()
    busy = SERVER.busy()
    workers = [{"id": "mote", "label": f"mote ({PACK})", "pid": SERVER.pid, "loaded": st == "ready", "busy": busy,
                "gpu": 0}] if st != "stopped" and SERVER.pid else []
    facts = [{"label": "mote", "value": {"stopped": "off", "loading": "loading", "ready": "ready"}[st]}]
    if PACK:
        facts.append({"label": "Model", "value": f"Qwen4-35B-A3B {PACK}"})
    if SERVER.error:
        facts.append({"label": "Error", "value": SERVER.error})
    if not MOTE_MODEL:
        facts.append({"label": "Setup", "value": "not set up yet: ./setup.sh"})
    return {"busy": busy, "ready": st == "ready", "state": st, "workers": workers, "facts": facts}


@app.post("/plugin/load")
async def load(body: Any = Body(default={})):
    model = body.get("model") if isinstance(body, dict) else None
    if not rules.picks(PACK if MOTE_MODEL else None, model if isinstance(model, str) else None):
        raise HTTPException(status_code=404, detail=f"no model {model!r} here")
    await SERVER.ready()
    return {"status": "loaded"}


@app.post("/plugin/release")
async def release(body: Any = Body(default={})):
    body = body if isinstance(body, dict) else {}
    if body.get("worker") not in (None, "mote"):
        raise HTTPException(status_code=404, detail="no such worker")
    if SERVER.busy() and body.get("force") is not True:
        raise HTTPException(status_code=409, detail="mote is busy; retry later or force")
    return {"released": await SERVER.stop()}


@app.get("/plugin/logs")
async def logs(tail: int = 200):
    try:
        lines = LOG.read_text(encoding="utf-8", errors="replace").splitlines()[-max(1, min(tail, 5000)):]
    except OSError:
        lines = []
    return {"logs": "\n".join(lines)}


_HOP = {"host", "content-length", "connection", "transfer-encoding", "keep-alive"}


@app.api_route("/{path:path}", methods=["GET", "POST"])
async def forward(path: str, request: Request):
    """POSTs under /v1/ start mote first (the first one waits for the load); other calls only reach a running one."""
    body = await request.body()
    if request.method == "POST" and path.startswith("v1/"):
        data = None
        try:
            data = json.loads(body) if body else None
        except ValueError:
            pass
        asked = data.get("model") if isinstance(data, dict) else None
        if isinstance(asked, str) and asked and not rules.picks(PACK if MOTE_MODEL else None, asked):
            raise HTTPException(status_code=404, detail=f"no model {asked!r} here")
        await SERVER.ready()
        if isinstance(data, dict):
            body = json.dumps(rules.upstream_payload(data)).encode()
    elif await SERVER.state() == "stopped":
        return JSONResponse({"detail": "mote is not running"}, status_code=503)
    headers = {k: v for k, v in request.headers.items() if k.lower() not in _HOP}
    SERVER.begin()
    client = httpx.AsyncClient(timeout=httpx.Timeout(START_TIMEOUT_S * 3, connect=10.0))
    try:
        req = client.build_request(request.method, f"{MOTE}/{path}", params=request.query_params,
                                   headers=headers, content=body)
        resp = await client.send(req, stream=True)
    except httpx.HTTPError as e:
        SERVER.end()
        await client.aclose()
        raise HTTPException(status_code=502, detail=f"mote: {type(e).__name__}")
    out_headers = {k: v for k, v in resp.headers.items() if k.lower() not in _HOP}

    async def chunks():
        try:
            async for chunk in resp.aiter_raw():
                yield chunk
        finally:
            await resp.aclose()
            await client.aclose()
            SERVER.end()

    if "text/event-stream" in resp.headers.get("content-type", ""):
        return StreamingResponse(chunks(), status_code=resp.status_code, headers=out_headers)
    out_headers.pop("content-encoding", None)
    try:
        content = await resp.aread()
    finally:
        await resp.aclose()
        await client.aclose()
        SERVER.end()
    return Response(content=content, status_code=resp.status_code, headers=out_headers)


def main() -> None:
    import argparse
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8077)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
