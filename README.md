<img src="web/icon.svg" alt="" width="96">

# HikariLM

HikariLM is a local chat app and code editor for Apple Silicon Macs. It runs models with [MLX](https://github.com/ml-explore/mlx), supports image generation and voice, and keeps chats and files on your Mac. It loads one large model at a time.

## Get started

On an Apple Silicon Mac (M1 or newer), install Python 3.11 or newer. Voice setup uses Python 3.11 or 3.12.

```bash
./start.sh  # run from the HikariLM folder
```

The first launch installs the `hikarilm` command, sets up the MLX environment, and downloads the model used to search earlier chats. It opens [HikariLM](http://127.0.0.1:8787), where you can see installed models and copy download commands.

```bash
hikarilm start
hikarilm stop
hikarilm restart
hikarilm status
hikarilm log
hikarilm update
```

Open [Chat](http://127.0.0.1:8787/chat) or the [Code editor](http://127.0.0.1:8787/editor) directly. Use `hikarilm start --foreground` to keep it in the terminal, `--port 9000` to change the port, or `--no-browser` to skip opening the browser.

## Models

Download a supported MLX model and reload the page. For example:

```bash
~/.hikarilm/venv/bin/hf download mlx-community/Qwen3-14B-4bit
```

| Use | Hugging Face repo | Download |
|---|---|---|
| Chat | `mlx-community/Qwen3-14B-4bit` | 8.3 GB |
| Reasoning | `mlx-community/DeepSeek-R1-0528-Qwen3-8B-4bit` | 4.6 GB |
| Code | `mlx-community/gemma-4-12b-coder-fable5-composer2.5-4bit` | 6.7 GB |
| Read images | `mlx-community/gemma-4-12B-it-qat-OptiQ-4bit` | 9.0 GB |
| Draw images | `mlx-community/FLUX.2-Klein-4B-4bit` | 4.6 GB |
| Draw images with 18 GB RAM or more | `mlx-community/flux2-klein-9b-4bit` | 9.5 GB |
| Draw with LoRAs | `mflux-community/flux-2-klein-base-4b-mflux-q4` | 4.6 GB |
| Transcribe speech | `mlx-community/whisper-large-v3-turbo-asr-fp16` | 1.6 GB |
| Transcribe speech with a smaller model | `mlx-community/whisper-small-asr-fp16` | 0.5 GB |
| Read answers aloud | `mlx-community/Kokoro-82M-bf16` | 0.4 GB |
| BitNet chat | `microsoft/bitnet-b1.58-2B-4T` or the Falcon3 and Falcon-E 1.58-bit families | Varies |

To use Gemma 4 OptiQ, install this compatible package set after the first launch.

```bash
~/.hikarilm/venv/bin/python -m pip install mlx-optiq==0.8.11 mlx==0.32.4 \
  mlx-lm==0.32.2 mlx-vlm==0.6.4 mlx-audio==0.4.6 transformers==5.12.1
```

- Run `hikarilm restart` after downloading your first FLUX, Kokoro, or Whisper model to set up its environment. Choose a Whisper `-asr-` repo that includes its tokenizer. See the [picture setup guide](http://127.0.0.1:8787/setup/pictures) for FLUX.2 klein.
- Add LoRAs for FLUX.2 klein base 4B in Settings from a local `.safetensors` file or a Hugging Face repo. Choose the adapter and its strength under Options. See the [LoRA guide](http://127.0.0.1:8787/setup/lora) for training and captioning.
- Run `hikarilm joycaption --bits 4` to download and convert JoyCaption Beta One for image captions. The original download is about 16 GB. Use `--bits 8` or `--bits full` for other precisions, then select JoyCaption in Settings under *Read pictures with*.

## Features

- **Chat and files.** Attach images, text, code, PDFs, Word files, and Excel files. HikariLM summarizes long chats and can search earlier chats for relevant context.
- **Code editor.** Open a project folder, send files or selected lines to chat, and review generated edits before saving. Add standing instructions in Settings or project instructions in `HIKARILM.md`, `AGENTS.md`, `CLAUDE.md`, or `.cursorrules`.
- **Pictures.** Generate images from prompts and up to four references. Use *Rewrite* to refine a prompt or send a follow-up to edit the last picture.
- **Voice.** Use the microphone by *Attach* to dictate a message or select *Listen* under a reply to hear it.
- **Python.** Supported chat models can run Python in a local sandbox for calculations and plots. Select *Ran Python* to see the code and output.

## Keyboard shortcuts

| Shortcut | Action |
|---|---|
| ⌘B | Toggle the chat or file list |
| ⌃⌥N | New chat |
| ⌘K | Add the open file to a message |
| ⇧⌘K | Add selected lines to a message |
| ⌘S | Save in the editor |
| ⌘⏎ / ⌘⌫ | Accept / reject all suggested changes |

## Storage and settings

HikariLM stores chats, settings, images, LoRAs, and virtual environments in `~/.hikarilm`. Downloaded models are in `~/.cache/huggingface/hub`. Put your own converted models in `~/.hikarilm/models`.

| Variable | Default | Controls |
|---|---|---|
| `HIKARILM_HOME` | `~/.hikarilm` | App data location |
| `HIKARILM_HOST`, `HIKARILM_PORT` | `127.0.0.1`, `8787` | Local server address |
| `HIKARILM_KEEP_ALIVE` | `5m` | How long a model stays loaded after use |
| `HF_HUB_CACHE`, `HF_HOME` | Hugging Face defaults | Model cache location |

## License

[Apache 2.0](LICENSE). Bundled libraries retain their own licenses.
