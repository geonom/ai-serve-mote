"""Pure rules of the mote adapter (no I/O): which pack of unsloth's Qwen4-35B-A3B fits this Mac, which files that
pack is, what the gateway learns about it without starting mote, and mote's command line. Tests: tests/test_rules.py.

The pack table and the fit rule are mote's own (src/models.zig of github.com/ddalcu/mote v0.1.1, revision pinned
there): the GPU holds a pack's first shard and the vision tower, the second shard (the n-gram table) is read from disk
as needed; a pack fits when its first shard + the tower + 1 GiB stay within 80 % of Metal's recommended working set.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

REPO = "unsloth/Qwen4-35B-A3B-GGUF"
REVISION = "85a51187d937d87d799be9a10fa30732ee31432c"   # the revision mote v0.1.1's sizes are of
TOWER = "mmproj-F16.gguf"
TOWER_BYTES = 899283200
_GIB = 1 << 30
# what the GPU holds besides the weights: mote's `reserve` (the larger of its two sources' towers + 1 GiB)
RESERVE = 902822048 + _GIB
BEST = "Q8_0"            # mote suggests nothing past it: larger and no better
SMALLEST = "UD-IQ1_S"    # what mote's author ran on a 16 GB M4 Mac mini (51K context)
MODEL_ID = "mote-qwen4-35b-a3b"

# (name, first shard, n-gram table) in bytes -- mote's `packs` for unsloth (BF16 left out: three shards, 113 GB)
PACKS = (
    ("UD-IQ1_S", 9752076384, 11520258240), ("UD-IQ1_M", 10825818208, 11520258240),
    ("UD-IQ2_XXS", 11876524128, 11520258240), ("UD-IQ2_XS", 12954108000, 11520258240),
    ("UD-IQ2_S", 14020075616, 11520258240), ("UD-IQ2_M", 15092736096, 11520258240),
    ("UD-Q2_K_XL", 16161538144, 11520258240), ("UD-IQ3_XXS", 17214963808, 11520258240),
    ("UD-IQ3_S", 18288935008, 11520258240), ("UD-Q3_K_XL", 19360743520, 11520258240),
    ("UD-IQ4_XS", 20516282464, 11520258240), ("UD-IQ4_NL", 21581766752, 11520258240),
    ("UD-Q4_K_S", 22655508576, 11520258240), ("UD-Q4_K_M", 23664328800, 11520258240),
    ("UD-Q4_K_XL", 24719106144, 11520258240), ("UD-Q5_K_S", 25898205792, 15360344256),
    ("UD-Q5_K_M", 27017822816, 15360344256), ("UD-Q5_K_XL", 27838636640, 15360344256),
    ("UD-Q6_K", 29186981984, 21760487616), ("UD-Q6_K_XL", 30450999392, 21760487616),
    ("Q8_0", 38232743776, 21760487616), ("UD-Q8_K_XL", 40530169952, 21760487616),
)
_BY_NAME = {p[0].lower(): p for p in PACKS}

# fields the gateway uses to load models; mote doesn't know them
GATEWAY_FIELDS = ("model", "keep_alive", "ctx_size", "gpu_id", "parallel", "mtp", "device")


@dataclass(frozen=True)
class File:
    path: str     # relative to the model folder (= the repo's layout, as mote keeps it in ~/.mote/models/<repo>)
    size: int


def pack_name(name: str) -> Optional[str]:
    p = _BY_NAME.get((name or "").strip().lower())
    return p[0] if p else None


def budget_from_listing(text: str) -> Optional[int]:
    """GiB the GPU may hold, from `mote models` ("this Mac's GPU can hold 12 GB.") -- mote's own measure."""
    m = re.search(r"GPU can hold (\d+) GB", text or "")
    return int(m.group(1)) if m else None


def estimate_budget(ram_gb: float) -> int:
    """Without mote at hand: Metal's working set is ~2/3 of the RAM up to 36 GB, 3/4 above; mote takes 80 % of it."""
    working = ram_gb * (2 / 3 if ram_gb <= 36 else 3 / 4)
    return int(working * 0.8)


def choose_pack(budget_gib: int) -> str:
    """The largest pack whose weights + RESERVE fit `budget_gib`, up to BEST; none fits: the smallest (a 16 GB Mac
    runs it with a shorter context)."""
    budget = budget_gib * _GIB
    best = None
    for name, first, _ in PACKS:
        if first + RESERVE <= budget:
            best = name
        if name == BEST:
            break
    return best or SMALLEST


def files(pack: str) -> List[File]:
    p = _BY_NAME.get((pack or "").lower())
    if p is None:
        raise ValueError(f"no pack {pack!r}")
    name, first, table = p
    return [File(TOWER, TOWER_BYTES),
            File(f"{name}/Qwen4-35B-A3B-{name}-00001-of-00002.gguf", first),
            File(f"{name}/Qwen4-35B-A3B-{name}-00002-of-00002.gguf", table)]


def download_bytes(pack: str) -> int:
    return sum(f.size for f in files(pack))


def first_shard(model_dir: str, pack: str) -> str:
    return f"{model_dir.rstrip('/')}/{files(pack)[1].path}"


def url(f: File) -> str:
    return f"https://huggingface.co/{REPO}/resolve/{REVISION}/{f.path}"


def catalog(pack: Optional[str], ctx: Optional[int]) -> Dict[str, Any]:
    """The plugin contract's llm catalog (GET /v1/models) -- from the settings; mote isn't started for it."""
    if not pack:
        return {"object": "list", "data": []}
    return {"object": "list", "data": [{
        "id": MODEL_ID, "object": "model", "label": f"Qwen4-35B-A3B ({pack}, mote)",
        "description": "Qwen4-35B-A3B on this Mac's GPU through mote (Zig + Metal); reads images, thinks when asked.",
        "kind": "chat", "context_length": ctx, "thinking": True, "vision": True,
        "aliases": ["mote", f"Qwen4-35B-A3B-{pack}"]}]}


def picks(pack: Optional[str], name: Optional[str]) -> bool:
    """Whether a request's `model` means this model (none named: yes)."""
    if not name:
        return True
    row = catalog(pack, None)["data"]
    return bool(row) and name.lower() in [row[0]["id"].lower(), *(a.lower() for a in row[0]["aliases"])]


def command(binary: str, model: str, mmproj: Optional[str], port: int, ctx: Optional[int]) -> List[str]:
    """mote's API server on loopback (mote binds 127.0.0.1 itself); without a vision tower --no-vision, so its 0.9 GB
    go to the context."""
    cmd = [binary, "--no-agent", "--port", str(port)]
    cmd += ["--mmproj", mmproj] if mmproj else ["--no-vision"]
    if ctx:
        cmd += ["--ctx", str(ctx)]
    return cmd + [model]


def upstream_payload(body: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in body.items() if k not in GATEWAY_FIELDS}


def state_of(alive: bool, healthy: bool) -> str:
    """mote answers /health only once the model is loaded (it listens after loading)."""
    if not alive:
        return "stopped"
    return "ready" if healthy else "loading"
