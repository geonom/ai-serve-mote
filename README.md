# ai-serve-mote

[mote](https://github.com/ddalcu/mote) as a language-model plugin for [ai-serve](https://github.com/geonom/ai-serve):
Qwen4-35B-A3B on an Apple Silicon Mac, through a small inference engine written in Zig and Metal for this one model.
ai-serve starts mote when a request names the model and stops it again after ten idle minutes, so the Mac's memory
is free in between.

mote calls itself an experiment, and so is this plugin: it has not been run on a Mac by us yet.

## Needs

- A Mac with Apple Silicon and macOS 26 or later
- 16 GB of memory or more, and about 25 GB free on the disk (more on Macs with more memory, which get a larger pack)

## Install

From ai-serve's dashboard (Apps & Services → Plugins), or:

```sh
./ai-serve plugin add https://github.com/geonom/ai-serve-mote
```

`setup.sh` downloads mote's release (v0.1.1, sha256-checked) and the pack of
[unsloth's Qwen4-35B-A3B GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) that fits this Mac, by mote's
own rule: the largest pack whose first part fits 80 % of the memory Metal gives the GPU. A 24 GB Mac gets
`UD-IQ1_M` (23 GB to download), a 16 GB Mac `UD-IQ1_S` (22 GB). Every file is checked against Hugging Face's
sha256, and a broken download goes on where it stopped. The files go to `~/.mote/models/`, where mote itself looks,
so a pack mote downloaded before is used as it is.

```sh
./setup.sh --pack UD-IQ2_XXS     # another pack
./setup.sh --no-model            # only mote
```

## Use

The model is `mote-qwen4-35b-a3b` (or `mote`) on ai-serve's `/v1/chat/completions`, with images as data URLs and
thinking when asked. mote answers one request at a time.

Settings are in `.env` (see `.env.example`): the context (`MOTE_CTX`, default: what the memory holds), the idle
time (`MOTE_KEEP_ALIVE`, 600 s), and whether ai-serve's GPU manager is asked before mote starts
(`MOTE_ASK_GATEWAY`).

## Licence

AGPL-3.0. mote is MIT (its own NOTICE lists the parts from llama.cpp and mlx-serve); Qwen4-35B-A3B is Apache-2.0.
