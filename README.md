<img src="web/icon.svg" alt="" width="96">

# HikariLM

A light, local chat page with a code editor beside it. Models run inside HikariLM with Apple's [MLX](https://github.com/ml-explore/mlx), one large model in memory at a time; chats, files and pictures go to disk, so your RAM goes to the model.

No Docker, no Ollama, no account. Your chats never leave your Mac. Latest release: **6.0.1-alpha** ([release notes](https://github.com/Raiden-Makoto/HikariLM/releases)).

## Run it

A Mac with Apple Silicon (M1 or newer) and Python 3.9 or newer. The first time, from the HikariLM folder:

```bash
./start.sh
```

That installs the `hikarilm` command (in `~/.local/bin`, added to your PATH in `~/.zshrc` if needed). Then, from any folder:

```bash
hikarilm start        # start it; the terminal can be closed after
hikarilm stop
hikarilm restart
hikarilm status       # whether it runs, and what is loaded
hikarilm log          # the end of ~/.hikarilm/hikarilm.log
hikarilm update       # git pull, and restart if that brought anything (also in Settings)
hikarilm joycaption   # convert JoyCaption (see Models); --bits 4, 8 or full
```

The first start makes `~/.hikarilm/venv` with `mlx-lm` and `mlx-vlm` (about 1 GB) and downloads `nomic-embed-text-v1.5` (0.55 GB) for finding earlier chats. Then it opens http://127.0.0.1:8787, the welcome page, which lists the models to get and which you have; `/chat` and `/editor` go straight to those.

Options: `--foreground` (run until Ctrl+C), `--port 9000`, `--no-browser`, `--version`.

## Models

Any MLX model works: whatever you download from Hugging Face is listed, quantized or full precision. Get one with `~/.hikarilm/venv/bin/hf download <repo>` and reload the page. Models are found in the Hugging Face cache and in `~/.hikarilm/models` (ones you converted yourself). These fit a Mac with less than 18 GB of RAM:

| For | Repo | Download |
|---|---|---|
| Everyday chat, thinking or not | `mlx-community/Qwen3-8B-4bit` | 4.6 GB |
| Hard math, proofs, step-by-step reasoning | `mlx-community/DeepSeek-R1-0528-Qwen3-8B-4bit` | 4.6 GB |
| Code | `mlx-community/Qwen2.5-Coder-7B-Instruct-4bit` | 4.3 GB |
| Reading pictures | `mlx-community/gemma-3-12b-it-4bit` | 8.1 GB |
| Drawing pictures | `mlx-community/FLUX.2-Klein-4B-4bit` (9B with 18 GB or more: `mlx-community/flux2-klein-9b-4bit`) | 4.6 GB |
| Drawing with LoRAs | `mflux-community/flux-2-klein-base-4b-mflux-q4` | 4.6 GB |
| Speaking instead of typing | `mlx-community/whisper-large-v3-turbo-asr-fp16` (smaller: `whisper-small-asr-fp16`) | 1.6 GB |
| Reading answers aloud | `mlx-community/Kokoro-82M-bf16` | 0.4 GB |
| Optional: BitNet | any BitNet model | varies |

- **Qwen3** follows *Let models think* in Settings. **DeepSeek R1** always thinks at length: best for hard problems, slow on simple ones.
- **Qwen2.5 Coder**, **DeepSeek R1** and BitNet models get no Python tool; Qwen3 and Gemma 3 do.
- **Whisper**: only mlx-community's `-asr-` repos work (the others have no tokenizer).
- **BitNet** (1.58-bit): the Falcon3 and Falcon-E family, `microsoft/bitnet-b1.58-2B-4T`, `HF1BitLLM/Llama3-8B-1.58-100B-tokens`. GGUF files are not MLX and are not listed.
- **FLUX.2 klein**: every variant works (4B, 9B, 9B-KV, base 4B and 9B), from Black Forest Labs or MLX copies. mflux goes in its own venv, `~/.hikarilm/pictures-venv`, on the next `hikarilm restart`. *Get a picture model…* in the model list, or `/setup/pictures`, walks through it.
- **JoyCaption** is a captioner, not a chat model: it is offered only under Settings, *Read pictures with*, and in the LoRA guide's caption script. `hikarilm joycaption` downloads the original (`fancyfeast/llama-joycaption-beta-one-hf-llava`, about 16 GB) and converts it to 4-bit, 8-bit or full precision. Copies converted by others are not used.
- **Not recommended: gpt-oss.** gpt-oss is not recommended due to outdated and not tested.

## What it does

- **Chat** with Markdown, tables, code and math. Thinking folds into one line; Settings can cap it. Long chats are summarized near the context length; the whole chat stays saved.
- **Attach files**: text, code, PDFs, Word, Excel and pictures. Long documents are read in parts, or only the passages closest to the question are sent.
- **Remembers earlier chats**: matching notes from earlier chats and pictures go with your question (nomic-embed-text, beside the chat model). Settings can turn it off.
- **Python tool**: a model can write and run Python (numpy, sympy, pandas, scipy, matplotlib; plots come back as pictures), shown as *Ran Python*. It runs in macOS's sandbox: no internet, nothing of yours to read, 30 seconds and 1.25 GB at most. Its venv, `~/.hikarilm/python-venv`, needs Python 3.11 or newer.
- **Read aloud** with Kokoro: *Listen* under an answer, or auto-read in Settings (28 English voices, speed). Code, tables, math, links and plots are named or said in words. Its venv, `~/.hikarilm/voice-venv`, needs Python 3.11 or 3.12.
- **Speak instead of typing** with Whisper: the microphone by Attach. What you said goes into the message box to fix before sending. The sound never leaves the Mac.
- **Your rules**: standing instructions in Settings, sent before every chat. In the code editor a folder's `HIKARILM.md` (or `AGENTS.md`, `CLAUDE.md`, `.cursorrules`) is added.
- **Make pictures** with FLUX.2 klein. *Rewrite* turns a request into what things look like; up to four reference pictures; a follow-up message edits the last picture.
- **LoRAs** (FLUX.2 klein base 4B only; on the distilled 4B at your own risk): add one in Settings from this Mac (*Add a LoRA from this Mac…* searches the whole Mac or browses; only checked `.safetensors` files are taken, copied to `~/.hikarilm/loras`) or by Hugging Face repo. The trigger word is optional. *Prompt with tags* turns your sentence into booru tags with a tagger model you pick. To train your own, see `/setup/lora`.
- **Code editor**: syntax colors, suggestions, Markdown preview. The open file and files you name go with each message. Apply puts a reply's code into its files, shown in red and green to accept or reject; *Apply all* goes file by file. Nothing is written until Save.
- **Organize chats**: pin, folders, rename.

## Keys

| Keys | Does |
|---|---|
| ⌘B | Hide or show the chat list, or the file list in the code editor |
| ⌘K | Code editor: add the open file to your message |
| ⇧⌘K | Code editor: add the highlighted lines, or the cursor's line |
| ⌃⌥N | New chat (change it in Settings) |
| ⌘S | Code editor: save |
| ⌘⏎ / ⌘⌫ | Code editor: accept / reject all changes from Apply |

## Where things are saved

Everything is in `~/.hikarilm`: chats, drafts, settings, your rules (`rules.md`), pictures, notes of earlier chats (`index/`), LoRAs, converted models and the venvs. Downloaded models are in the Hugging Face cache (`~/.cache/huggingface/hub`).

| Variable | Default | Does |
|---|---|---|
| `HIKARILM_HOME` | `~/.hikarilm` | Where HikariLM saves things |
| `HIKARILM_PORT`, `HIKARILM_HOST` | `8787`, `127.0.0.1` | Where the page is served |
| `HIKARILM_KEEP_ALIVE` | `5m` | How long a model stays loaded after its last reply |
| `HF_HUB_CACHE`, `HF_HOME` | Hugging Face's | Where the downloaded models are |

## Next

- [ ] On the Mac: `hikarilm joycaption`, then caption a few pictures in *Read pictures with* and with `make_captions.py`.

## Development

Rules: Apple Silicon Macs only, everything in MLX, on the Mac. Official weights (or mlx-community's and mflux-community's MLX copies), not fine-tunes. One large model in memory at a time, nothing written to disk until Save, and chats, notes and settings survive every upgrade. No tests on main (they are on the `tests` branch).

The helper is Python with the standard library only; models run in worker processes with the venvs' Python. The page is plain HTML, CSS and JavaScript modules, no build step. The code editor is a CodeMirror bundle in `web/vendor/` (`tools/editor/build.sh` rebuilds it).

Worth knowing before changing things:

- **macOS 27 refuses scipy 1.15 and older** ([scipy#25635](https://github.com/scipy/scipy/issues/25635)), so every venv uses Python 3.11 or newer and `scipy>=1.16.3`.
- **Kokoro**: mlx-audio does not install misaki, and `misaki[en]` brings torch, so its English parts are installed one by one, with spaCy's `en_core_web_sm`.
- **JoyCaption in mlx-vlm 0.8.3**: llava builds plain RoPE and refuses Llama 3.1's `llama3` scaling, so `hikarilm joycaption` converts with the scaling kept as `hikarilm_rope_scaling` and the worker puts `Llama3RoPE` back on every layer. mlx-vlm's llava message format breaks the makers' chat template, so the worker renders that template from plain text, as the model card does.
- **LoRA pictures** are drawn by mflux's own command, `mflux-generate-flux2 --config-from-conf <json>`, in a process group of its own so Stop ends it.

## License

Apache 2.0. The libraries in `web/vendor/` keep their own licenses, next to them.
