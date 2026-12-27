# token-boy

Chat with AI models on a Game Boy Advance. Ask for a picture and it draws one on the GBA's screen.

![A character walking through snowy woods, drawn by GPT on the GBA screen](docs/img/demo.gif)

This is the real ROM running in an emulator; the console around it is an illustration, and the wait of about 30 seconds for the picture is cut short.

- Talks to hosted models through a small bridge on your computer: River, Claude, a ChatGPT plan, or OpenRouter.
- With no key at all, a tiny story model runs on the GBA's own CPU at about 9 tokens a second.
- Saved chats, a model menu, pictures in 256 colours, word suggestions, and typing from your computer's keyboard.

## Start

You need a Mac with [Homebrew](https://brew.sh), Apple's command line tools and Python 3.11 or newer.

    git clone https://github.com/sfitzgerald-x1/token-boy
    cd token-boy
    ./token-boy

The first run sets itself up in about two minutes: Python packages into `.venv`, and the mGBA emulator built from source with
the link adapter added. SDL2 is installed with Homebrew if it is missing.

Bring any one of these. token-boy uses whatever it finds and puts all the models in one menu.

| Models | What to set up |
|---|---|
| River | `export RIVER_API_KEY=...` |
| Claude | `ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart` |
| ChatGPT plan | `codex login` with the [Codex CLI](https://github.com/openai/codex) |
| OpenRouter | `export OPENROUTER_API_KEY=...`; choose the models in `online-models.txt` |

River, Claude and OpenRouter charge for use. ChatGPT counts towards your plan's Codex limits. Claude Opus 5.6 requires 30-day
data retention on your Anthropic account.

`./token-boy --backend anthropic` uses just one source. `./token-boy --backend mock` tries the screens with no network.

## Keys stay on your computer

- Keys are read from the environment, or from lines such as `RIVER_API_KEY=...` in `~/.env`, which win. Nothing else in that
  file is used.
- They are never written to disk, put in the ROM or sent over the link. Each goes only to its own service, over HTTPS, and
  is not carried along if that service redirects. They are removed from error messages.
- The bridge listens on 127.0.0.1 only. It logs the chat to `build/`, which git ignores; `--quiet` turns that off.

`tools/test_bridge.py` checks these.

## Controls

| GBA | Mac key | |
|---|---|---|
| D-pad, A, B | arrows, X, Z | move, type, delete; B also stops a reply |
| L, R | A, S | take a suggested word |
| START, SELECT | Enter, Backspace | send; open the menu |

Press / to type on the Mac's keyboard: Enter sends, Tab takes the first word, Esc goes back to buttons. The menu has the model
list, last picture, read back, ideas, new chat, saved chats, the local story model and a benchmark.

Suggestions come from 7,000 words and 10,000 word pairs in the ROM. They cut button presses by 61% on 20 test messages
(`tools/typing_cost.py`): 138 to 54 a message.

## Saved chats

Every chat with a hosted model is saved as you go. **Saved chats** in the menu lists the 32 most recent: A opens one and SELECT
deletes it, after asking. An opened chat comes back with its text, its last picture and the model it used, and carries on from
there. Long chats show their last 100 or so lines on the GBA; the whole chat stays in the file. The model is sent the last 20 messages.

They are plain JSON files in `chats/`, readable only by you and ignored by git. `./token-boy --no-save` keeps nothing after you
quit, though pictures are still kept in `out/pictures/`. Deleting a chat leaves its pictures there too. Chats with the story
model on the GBA are not saved.

## Pictures

![The same picture as drawn, as the GBA shows it, and roughly as an original screen looks](docs/img/picture-quality.png)

The bridge shrinks each picture to 240x160 and 256 colours, which the GBA displays exactly. It takes 1.6 s over the link. An
original GBA screen is dimmer and more washed out, as on the right. ChatGPT models draw with their own tool, usually in 30 to 40 s. For
the others, the bridge passes the description to ChatGPT, or to a Gemini image model on OpenRouter. With only a River or
Anthropic key there are no pictures. Full-size originals are kept in `out/pictures/`.

## How it works

    ROM  --link port, 32-bit normal mode-->  tools/link_driver.c in mGBA  --localhost TCP-->  tools/bridge.py  --HTTPS-->  model

- The GBA has no network hardware and no practical way to do TLS, so the bridge does that part.
- The ROM uses the real link-port registers. On hardware, an ESP32 or Pico speaking the word format in `link_driver.c` would
  replace the emulated adapter. That has not been built, and timing there may need work.
- Changing model keeps the conversation. The bridge resends the last 20 messages.
- The ChatGPT source runs `codex app-server`, a coding agent, with everything but image generation switched off, read-only, in
  an empty directory, and stops any reply that starts another tool. When probed, its code tool had no file or network access.
  OpenAI's documented route for apps using a ChatGPT plan is "Sign in with ChatGPT"; its docs do not say whether reusing the
  Codex login like this is covered, so keep it personal.

## What has been tested

Tested in mGBA on an Apple silicon Mac with River, a ChatGPT plan and OpenRouter. Not yet tested: the Claude source against the
live API (only against a stand-in), `./setup` with fresh downloads, Linux, and a real GBA.

## Speed of the local model (mGBA 0.11.0 timing; not yet run on real hardware)

| ROM | Size | Generate | Read prompt | At full context | Perplexity (float) | Context |
|---|---|---|---|---|---|---|
| stories260K-q8 | 0.44 MB | 9.01 tok/s | 11.8 | 3.2 tok/s (512) | 3.05 (3.02) | 512 |
| stories260K-q4 | 0.33 MB | 10.42 tok/s | 13.9 | 3.3 tok/s (512) | 3.54 (3.02) | 512 |
| stories15M-q4 | 9.4 MB | 0.56 tok/s | 0.78 | 0.52 tok/s (168) | 2.62 (2.22) | 168 |
| stories15M-q8 | 16.2 MB | 0.46 tok/s | 0.63 | not run | 2.34 (2.22) | 168 |

"Generate" is the in-ROM benchmark: 64 greedy tokens (8 for 15M). Story perplexity is on 640 tokens
sampled from the float model itself, so it measures quantization loss, not model quality.

## How it fits and why it is this fast

- **Integer only.** Q16 activations, per-vector s8 matrix inputs with a pseudo-float scale, table lookups for exp,
  sigmoid and reciprocals. `src/engine.c` is the same file on host and GBA, so results are bit-identical.
- **Two MACs per multiply** (`src/kernels.s`, run from IWRAM). Q8 packs two weights 24 bits apart into one `SMLAL`;
  Q4 runs two 16-bit lanes per `MLA`. The s8 activation is always the operand that ends the multiply early.
- **KV cache in EWRAM plus 80 KB of unused VRAM.** When it is full, new tokens overwrite the oldest slot.
- **Logits are never stored.** Top-32 is tracked while the output rows stream from ROM.
- **Short output head for 15M.** Only 8,192 of 32,000 tokens are scored. They hold 99.992% of the probability mass on
  held-out samples. This took it from 0.31 to 0.57 tok/s. All 32,000 can still be read as input.

## Swap the model

`tools/convert.py` turns any llama2.c checkpoint into `model.bin`; `tools/pack_rom.py` appends it to the code image at
0x08040000. The code is not rebuilt. It also accepts a Hugging Face Llama directory in
place of the checkpoint (tied embeddings, BF16, GPT-2 style BPE, Alpaca prompt). Limits: dim 512, hidden 2x dim to 1408,
head dim 64, 48 layers x KV heads, vocab 32768, 32 MB ROM.

    .venv/bin/python tools/convert.py ckpt.bin tokenizer.bin build/my.bin --name "my model" --wbits 4 --kvbits 4
    .venv/bin/python tools/pack_rom.py build/gba/rom.bin build/my.bin out/my.gba "MY MODEL"

## Build and test

    brew install llvm lld libpng
    .venv/bin/python -m pip install numpy
    make models     # the TinyStories checkpoints, 62 MB
    make -j8        # ROMs into out/, and rom/token-boy.gba
    make test       # each ROM's benchmark in headless mGBA must match the host engine's hidden-state hash

- `tools/test_chats.py` saves, reopens and deletes chats by working the ROM's menus in headless mGBA, with a mock model.
- `tools/longrun.py stories260K-q8=620` checks parity past the context limit and writes per-token cycles.
- `tools/fidelity.py` compares the integer engine with the float model.
- `tools/profile.py` turns `harness ... profile:N:file` into a per-function cycle profile.
- `tools/demo_video.py` re-records the demo with live models (needs ffmpeg, a ChatGPT plan and a River key).

## Credits

MIT licensed. The ROM contains the TinyStories models from Andrej Karpathy's [llama2.c](https://github.com/karpathy/llama2.c)
(MIT). [mGBA](https://github.com/mgba-emu/mgba) (MPL 2.0) is downloaded and built by `./setup`, not included here. The console
picture was generated with GPT. Not affiliated with or endorsed by Nintendo; Game Boy Advance is its trademark.
