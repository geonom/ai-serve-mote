"""This plugin's answers against ai-serve's own rules for plugin answers (ai-serve docs/contracts/plugins.md): the
gateway's checks (backend/plugins/contracts.py) must read every catalog entry, the status and the install list
completely -- so a change here can't silently break the gateway, released or not.

The rules come from a checkout of ai-serve: AI_SERVE_CORE (the CI checks it out), else ../ai-serve-ui or ../ai-serve
next to this plugin, or the repository this plugin is bundled in. Without one the test is skipped."""
import importlib.util
import json
import os
import pathlib
import sys

import pytest
from fastapi.testclient import TestClient

HERE = pathlib.Path(__file__).resolve().parent.parent


def _core():
    for c in (os.environ.get("AI_SERVE_CORE"), HERE.parent / "ai-serve-ui", HERE.parent / "ai-serve", HERE.parent.parent):
        if c and (pathlib.Path(c) / "backend" / "plugins" / "contracts.py").is_file():
            return pathlib.Path(c)
    return None


CORE = _core()
pytestmark = pytest.mark.skipif(CORE is None, reason="no ai-serve checkout (AI_SERVE_CORE) to take the rules from")


def _contracts():
    spec = importlib.util.spec_from_file_location("ai_serve_plugin_contracts", CORE / "backend" / "plugins" / "contracts.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod             # dataclasses look their module up while it loads
    spec.loader.exec_module(mod)
    return mod


MANIFEST = json.loads((HERE / "llama-serve.service.json").read_text())


def make_app(monkeypatch, set_up=True):
    from mote_plugin import app as plugin
    monkeypatch.setattr(plugin, "MOTE_MODEL", "/x/first.gguf" if set_up else "")
    monkeypatch.setattr(plugin, "PACK", "UD-IQ1_M")
    monkeypatch.setattr(plugin.Server, "find_pid", staticmethod(lambda: None))
    monkeypatch.setattr(plugin, "SERVER", plugin.Server())
    return plugin.app


def test_manifest_is_accepted():
    C = _contracts()
    provides = C.parse_provides(MANIFEST["provides"])
    assert provides["llm"].endpoints["openai"] == "/v1" and provides["llm"].gpu == "shared"
    assert len(MANIFEST["description"]) <= 300


@pytest.mark.parametrize("set_up", [True, False])
def test_catalog_and_status_are_read_completely(monkeypatch, set_up):
    C = _contracts()
    with TestClient(make_app(monkeypatch, set_up), client=("127.0.0.1", 50000)) as client:
        raw = client.get(MANIFEST["provides"]["llm"]["openai"] + "/models").json()
        status = client.get(MANIFEST["provides"]["llm"]["status"]).json()
    entries, errors = C.normalize_catalog("llm", MANIFEST["id"], raw)
    assert not errors, errors
    assert [e["id"] for e in entries] == [i["id"] for i in raw["data"]]
    if set_up:
        [e] = entries
        assert e["kind"] == "chat" and e.get("vision") is True and "mote" in e.get("aliases", [])
    st = C.normalize_status(status)
    assert st["busy"] is False and st["workers"] == []
