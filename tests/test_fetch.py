"""The downloader against a real loopback server: sha256 checked, a broken download goes on from its .part, a wrong
file is never kept, the archive is unpacked only inside its folder."""
import hashlib
import io
import os
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from mote_plugin import fetch

DATA = os.urandom(3 * 1024 * 1024 + 17)
SHA = hashlib.sha256(DATA).hexdigest()


class Handler(BaseHTTPRequestHandler):
    files = {}
    ranges = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        body = self.files.get(self.path)
        if body is None:
            self.send_response(404)
            self.end_headers()
            return
        start = 0
        rng = self.headers.get("Range")
        self.ranges.append(rng)
        if rng:
            start = int(rng.split("=")[1].split("-")[0])
            self.send_response(206)
        else:
            self.send_response(200)
        self.send_header("Content-Length", str(len(body) - start))
        self.end_headers()
        self.wfile.write(body[start:])


@pytest.fixture
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    Handler.files, Handler.ranges = {"/f": DATA}, []
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_download_checks_and_resumes(server, tmp_path):
    dest = str(tmp_path / "a" / "f.gguf")
    os.makedirs(os.path.dirname(dest))
    with open(dest + ".part", "wb") as f:
        f.write(DATA[:1000])                         # a broken earlier run
    fetch.download(server + "/f", dest, len(DATA), SHA, say=lambda *_: None)
    assert open(dest, "rb").read() == DATA and not os.path.exists(dest + ".part")
    assert Handler.ranges == ["bytes=1000-"]
    fetch.download(server + "/f", dest, len(DATA), SHA, say=lambda *_: None)   # there: only checked
    assert Handler.ranges == ["bytes=1000-"]


def test_a_wrong_file_is_not_kept(server, tmp_path):
    dest = str(tmp_path / "f.gguf")
    with pytest.raises(SystemExit, match="sha256"):
        fetch.download(server + "/f", dest, len(DATA), "0" * 64, say=lambda *_: None)
    assert not os.path.exists(dest) and not os.path.exists(dest + ".part")


def test_an_existing_wrong_file_is_not_touched(tmp_path):
    dest = tmp_path / "f.gguf"
    dest.write_bytes(b"x" * 10)
    with pytest.raises(SystemExit, match="differs"):
        fetch.download("http://127.0.0.1:9/f", str(dest), 10, SHA)
    assert dest.read_bytes() == b"x" * 10


def _tar(entries):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for name, kind in entries:
            info = tarfile.TarInfo(name)
            if kind == "file":
                info.size = 3
                t.addfile(info, io.BytesIO(b"abc"))
            elif kind == "link":
                info.type, info.linkname = tarfile.SYMTYPE, "/etc/passwd"
                t.addfile(info)
    return buf.getvalue()


@pytest.mark.parametrize("entries", [[("../evil", "file")], [("mote", "link")], [("/abs", "file")]])
def test_archive_entries_outside_or_links_are_refused(tmp_path, entries):
    tar = tmp_path / "m.tar.gz"
    tar.write_bytes(_tar(entries))
    with pytest.raises(SystemExit, match="refusing"):
        fetch.safe_extract(str(tar), str(tmp_path / "out"))


def test_fetch_mote(server, tmp_path, monkeypatch):
    body = _tar([("mote", "file"), ("kernels/a.metal", "file")])
    Handler.files["/mote.tar.gz"] = body
    monkeypatch.setattr(fetch, "MOTE_URL", server + "/mote.tar.gz")
    monkeypatch.setattr(fetch, "MOTE_SHA256", hashlib.sha256(body).hexdigest())
    binary = fetch.fetch_mote(str(tmp_path / "mote"))
    assert binary == str(tmp_path / "mote" / "mote") and os.access(binary, os.X_OK)
    assert (tmp_path / "mote" / "kernels" / "a.metal").read_bytes() == b"abc"


def test_auto_picks_by_budget(tmp_path, monkeypatch, capsys):
    got = {}
    monkeypatch.setattr(fetch, "fetch_pack", lambda d, p, yes=False: got.setdefault("pack", p) or "x")
    fetch.main(["pack", str(tmp_path), "auto", "--budget", "12"])
    assert got["pack"] == "UD-IQ1_M"
    got.clear()
    fetch.main(["pack", str(tmp_path), "auto", "--ram", "16"])
    assert got["pack"] == "UD-IQ1_S"
    with pytest.raises(SystemExit):
        fetch.main(["pack", str(tmp_path), "IQ9"])


def test_env_file_keeps_the_owners_lines(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("# mine\nMOTE_KEEP_ALIVE=60\nMOTE_PACK=old\n")
    monkeypatch.setattr(fetch, "fetch_pack", lambda d, p, yes=False: f"{d}/{p}/first.gguf")
    fetch.main(["pack", str(tmp_path / "m"), "ud-iq1_m", "--budget", "12", "--env", str(env)])
    lines = env.read_text().splitlines()
    assert lines[:3] == ["# mine", "MOTE_KEEP_ALIVE=60", "MOTE_PACK=UD-IQ1_M"]
    assert f"MOTE_MODEL={tmp_path}/m/UD-IQ1_M/first.gguf" in lines and "MOTE_GPU_BUDGET_GB=12" in lines
    assert f"MOTE_MMPROJ={tmp_path}/m/mmproj-F16.gguf" in lines


def test_env_subcommand(tmp_path):
    env = tmp_path / ".env"
    env.write_text("A=1\n")
    fetch.main(["env", str(env), "MOTE_BIN=/x/mote", "A=2"])
    assert env.read_text().splitlines() == ["A=2", "MOTE_BIN=/x/mote"]
    with pytest.raises(SystemExit):
        fetch.main(["env", str(env), "not a pair"])
