"""Pure rules: which pack fits this Mac (mote's own rule, models.zig), which files a pack is, the catalog row, the
command line, and when mote counts as loaded."""
import pytest

from mote_plugin import rules

GIB = 1 << 30


def test_budget_from_mote_models():
    out = ("Packs of Qwen4-35B-A3B from huggingface.co/unsloth/Qwen4-35B-A3B-GGUF and huggingface.co/x;\n"
           "this Mac's GPU can hold 12 GB.\n\n   1  UD-IQ1_S  22 GB disk ( 9 GB GPU)   fits\n")
    assert rules.budget_from_listing(out) == 12
    assert rules.budget_from_listing("something else") is None


def test_budget_estimate_without_mote():
    # mote's budget = 80 % of Metal's recommended working set; that set ~2/3 of the RAM up to 36 GB, 3/4 above
    assert rules.estimate_budget(24) == 12
    assert rules.estimate_budget(16) == 8
    assert rules.estimate_budget(64) == 38


@pytest.mark.parametrize("budget,pack", [
    (12, "UD-IQ1_M"),        # a 24 GB Mac (the owner's): 10.8 GB of weights + the vision tower + 1 GB
    (13, "UD-IQ2_XXS"),
    (8, "UD-IQ1_S"),         # a 16 GB Mac: nothing fits by the rule; the smallest, as mote's author ran it there
    (26, "UD-Q5_K_S"),
    (30, "UD-Q6_K"),
    (200, "Q8_0"),           # never past Q8_0 (mote: "the ones after it are larger and no better")
])
def test_choose_pack(budget, pack):
    assert rules.choose_pack(budget) == pack


def test_files_of_a_pack():
    files = rules.files("UD-IQ1_M")
    assert [f.path for f in files] == [
        "mmproj-F16.gguf",
        "UD-IQ1_M/Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf",
        "UD-IQ1_M/Qwen4-35B-A3B-UD-IQ1_M-00002-of-00002.gguf"]
    assert files[1].size == 10825818208 and files[2].size == 11520258240
    assert rules.download_bytes("UD-IQ1_M") == sum(f.size for f in files)
    assert rules.first_shard("/m", "UD-IQ1_M") == "/m/UD-IQ1_M/Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf"
    url = rules.url(files[1])
    assert url.startswith("https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/" + rules.REVISION + "/UD-IQ1_M/")
    with pytest.raises(ValueError):
        rules.files("IQ9")


def test_pack_names_any_case():
    assert rules.pack_name("ud-iq2_xxs") == "UD-IQ2_XXS"
    assert rules.pack_name("nope") is None


def test_catalog():
    [m] = rules.catalog("UD-IQ1_M", ctx=None)["data"]
    assert m["id"] == "mote-qwen4-35b-a3b" and m["kind"] == "chat" and m["vision"] is True and m["thinking"] is True
    assert "mote" in m["aliases"] and "Qwen4-35B-A3B-UD-IQ1_M" in m["aliases"]
    assert m["context_length"] is None
    assert rules.catalog("UD-IQ1_M", ctx=32768)["data"][0]["context_length"] == 32768
    assert rules.catalog(None, ctx=None)["data"] == []          # not set up: nothing to offer


def test_pick():
    assert rules.picks("UD-IQ1_M", None) and rules.picks("UD-IQ1_M", "MOTE") and rules.picks("UD-IQ1_M", "mote-qwen4-35b-a3b")
    assert not rules.picks("UD-IQ1_M", "gemma-4-12b")


def test_command():
    cmd = rules.command("/p/mote/mote", "/m/a.gguf", "/m/mmproj-F16.gguf", 8091, ctx=None)
    assert cmd == ["/p/mote/mote", "--no-agent", "--port", "8091", "--mmproj", "/m/mmproj-F16.gguf", "/m/a.gguf"]
    assert rules.command("/b", "/a.gguf", None, 1, ctx=8192)[-3:] == ["--ctx", "8192", "/a.gguf"]
    assert "--no-vision" in rules.command("/b", "/a.gguf", None, 1, ctx=None)


def test_upstream_payload_drops_gateway_fields():
    body = {"model": "mote", "messages": [], "keep_alive": 300, "ctx_size": 8192, "gpu_id": 0, "temperature": 0.2}
    assert rules.upstream_payload(body) == {"messages": [], "temperature": 0.2}


def test_state():
    assert rules.state_of(False, False) == "stopped"
    assert rules.state_of(True, False) == "loading"
    assert rules.state_of(True, True) == "ready"
