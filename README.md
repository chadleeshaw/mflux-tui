# mflux-tui

A terminal app for generating images with [mflux](https://github.com/filipstrand/mflux) (MLX image models on Apple Silicon). Type a prompt, watch the image form step by step, browse and remix what you've made, and download models and LoRAs without leaving the terminal.

![mflux-tui showing the gallery, a preview with its settings, and the prompt and controls](mflux-tui.jpg)

## Requirements

- An Apple Silicon Mac, because mflux runs on MLX.
- [uv](https://docs.astral.sh/uv/), which installs the app and its Python dependencies.
- mflux, in the version range this release is tested with (currently `mflux>=0.25.0,<0.26`). If it's missing, or outside that range, the launcher offers to run `uv tool install --force` with that requirement for you.

## Install and run

```sh
uv tool install git+https://github.com/chadleeshaw/mflux-tui
mflux-tui
```

Or from a checkout, without installing: `./tui.py`.

Before the app starts it checks for mflux and creates `~/mflux-tui/` with `models/`, `loras/` and `output/` inside. After it starts it checks GitHub for a newer mflux-tui.

## Updating

When a newer release exists, a toast says so. Open the command palette (ctrl+p) and run **Update mflux-tui**: it installs the release's wheel with `uv tool install --force` and asks you to restart. From a checkout it tells you to `git pull` instead. Each release is a tag (`v0.2.0`) with the wheel attached; the release workflow builds it from the tag after running the tests.

mflux itself is not updated on its own. It's 0.x, so a minor release can change what this app depends on, and each mflux-tui release declares the mflux range it was tested with (`MFLUX_MIN` and `MFLUX_BELOW` in `mflux_tui/catalog.py`). To move to a newer mflux, update mflux-tui.

The first model you use is Qwen Image 2.1 Turbo, 8-bit, which downloads on first generation. Open the manager (F2) to get others.

## Using it

The screen has the gallery on the left, a preview of the highlighted image beside it, the prompt and negative prompt boxes, and a row of controls: model, seed (🎲 clears it for a random one), steps, size, LoRA, LoRA strength and Generate. Leave steps empty to use the model's own default.

**Generate** with ctrl+g, Enter in any input, or the button. The button shows progress while it runs and doubles as Cancel. The preview shows the newest denoising step. mflux's other output goes to a log you can toggle with ctrl+l, and it opens by itself if a run fails.

**Remix**: press Enter (or double-click) on an image. Its prompt, negative prompt, seed, steps, size, model, LoRA and strength are loaded into the controls. mflux stores these in the PNG, so any image it made works, wherever it came from.

### Keys

| Key | Does |
|---|---|
| ctrl+g | Generate (or cancel) |
| F1 | Key help panel |
| F2 or ctrl+e | Manager (models and LoRAs) |
| ctrl+p | Command palette, including "Check for mflux updates" |
| Esc | Back to the gallery |
| ctrl+l | Show or hide the log |
| ctrl+r | Redraw the screen (clears graphics left behind) |
| ctrl+q | Quit; asks first if a generation or download is running |

In the gallery:

| Key | Does |
|---|---|
| Enter, double-click | Open the folder, or remix the image |
| Space, ctrl+o | View the image full screen (←/→ step through the folder, p opens Preview, Space or Esc closes); a folder opens in Finder |
| r | Rename |
| m | Move the image to another folder |
| n | New folder |
| d, Delete | Delete (folders only when empty) |
| Backspace | Up one folder |

The gallery shows `output/` and its subfolders, newest images first. Folders starting with a dot are hidden, and nothing here can reach outside `output/`.

In the prompt boxes: Home/End, ctrl+a/ctrl+e (line start/end), F7 (select all), and the Mac shortcuts Cmd+←/→/↑/↓, Option+←/→ and Cmd+A. Terminals only send Cmd keys if they report the Cmd key to apps (kitty, Ghostty, WezTerm, iTerm2 with CSI u); on others, use the plain keys. Option+arrows need "Option as Meta/Esc+" in terminals that don't send them by default.

### Manager (F2)

**LoRAs tab.** Pick the base model, a source (Civitai or Hugging Face), a sort period and an optional search, then install a file. Installed LoRAs land in `loras/<model>/` and appear in the LoRA picker. If the source lists trigger words they're saved beside the file and shown when you pick the LoRA. The NSFW switch is off by default. Civitai needs a token for some downloads; the error says so (see below).

**Models tab.** Every text-to-image model mflux supports that has quantized builds published by [mflux-community](https://huggingface.co/mflux-community), with downloads in the last 30 days, last update, the best quantization that fits in half your RAM, size, how fast it ran for you (from your own images), and what you've downloaded. Choose bits, then Download or Delete. Downloads keep going if you close the manager, and cancelling keeps what was fetched so the next try resumes. The list is cached in `models/catalog.json` and rebuilt when it's a day old or when you press Refresh list.

## Configuration

| Variable | Default | Does |
|---|---|---|
| `MFLUX_TUI_HOME` | `~/mflux-tui` | Parent of the three folders below |
| `MFLUX_TUI_MODELS` | `$MFLUX_TUI_HOME/models` | Hugging Face weights cache |
| `MFLUX_TUI_OUTPUT` | `$MFLUX_TUI_HOME/output` | The gallery and where images are saved |
| `MFLUX_TUI_LORAS` | `$MFLUX_TUI_HOME/loras` | `<model>/*.safetensors` |
| `CIVITAI_TOKEN` | unset | Civitai API key for downloads that need one |
| `HF_TOKEN` | unset | Hugging Face token (sent only to huggingface.co) |
| `MFLUX_TUI_HALFCELL` | unset | Draw images with text cells instead of terminal graphics. Used automatically in Orca, whose terminal garbles graphics |

`~` is expanded in the folder variables. Changing one doesn't move what's already downloaded; move the folder yourself.

## gen.sh

The app runs `mflux_tui/gen.sh` for each image, and you can run it yourself. Run it without arguments for usage.

```sh
./mflux_tui/gen.sh "a lighthouse at dusk" -s 42 -w 768 -h 1344
```

It defaults to Qwen Image 2.1 Turbo, 8-bit. To use another model, give `-c` the mflux command, `-r` the Hugging Face repo and `-b` the mflux model name; `python3 -m mflux_tui.catalog` prints the models and their commands. It prints the saved file's path.

## Adding a model family

mflux's model list doesn't say which command runs a model. If a new family shows up in mflux but not in the Models tab, add its registry key prefix to `COMMANDS` in `mflux_tui/catalog.py`. To make LoRA search work for it on Civitai, add its Civitai base model names to `CIVITAI_BASES`.

## Limits

- Text-to-image only. Models that need an input image or a second model (edit, fill, depth, ControlNet, upscalers) are left out.
- Only models with published mflux-community quantized repos are listed.
- macOS only: it uses `open` for Finder and Preview.

## Layout

| File | Contains |
|---|---|
| `tui.py` | Runs the app from a checkout |
| `mflux_tui/tui.py` | The app: controls, generation, remix, pickers |
| `mflux_tui/gallery.py` | The gallery list and its file actions, full-screen view, dialogs |
| `mflux_tui/preview.py` | The preview pane and the live step view |
| `mflux_tui/generation.py` | One `gen.sh` run and its progress parsing |
| `mflux_tui/manager.py` | The F2 screen |
| `mflux_tui/catalog.py` | The model catalog, the supported mflux range and its install, reading image settings |
| `mflux_tui/downloads.py` | Model and LoRA downloads, on-disk sizes and cleanup |
| `mflux_tui/lora_search.py` | Civitai and Hugging Face LoRA search |
| `mflux_tui/selfupdate.py` | Finding and installing a newer mflux-tui release |
| `mflux_tui/widgets.py` | Shared widgets (upward select, confirm dialog, prompt box) |
| `mflux_tui/common.py` | Folder locations and the HTTP helper |

## Tests

```sh
uv run --with pytest pytest
```

Network calls and mflux are stubbed; the tests need neither, and they never touch `~/mflux-tui`.

## License

[MIT](LICENSE)
