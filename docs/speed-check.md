# Speed check: two candidate models on a 36 GB Mac

`scripts/speed-check.py` measures the reading and writing speed of two models and prints one block of numbers per model to copy:

| Name | Model | Download |
|---|---|---|
| `glimmer` | Muse Glimmer 1.5 30B, INT4 Q4_K, with Meta's INT4 draft | 16.24 GiB |
| `thinkingcap` | ThinkingCap-Qwen4-35B-A3B, RCO Q3_K, with the DFlash2 draft | 36.48 GiB |
| both | | 52.71 GiB |

20.27 GiB of `thinkingcap` is its n-gram table, a file of its own. The model that `setup-qwen4-local.sh` installs has no such file to share, so it must be downloaded.

You need Splash 1.9.1, 21 GiB of free memory, and free disk for the download plus 16 GiB. Plug the Mac in, turn Low Power Mode off and close big apps.

The short way, with the small download:

```bash
git -C ~/qwen4-mac-local pull && python3 ~/qwen4-mac-local/scripts/speed-check.py --only glimmer
```

Without `--only glimmer` it measures both, Glimmer first. Without a copy of this repo yet: `git clone --depth 1 https://github.com/zenmaxxxr/qwen4-mac-local.git ~/qwen4-mac-local` first.

If the installed qwen4 server runs, stop it first with `qwen4-splash-stop`. The script does not stop it for you. It looks only for Splash servers and at two ports: its own and the installed server's. Quit any other app that runs a model yourself.

Delete everything the script downloaded:

```bash
python3 ~/qwen4-mac-local/scripts/speed-check.py --remove
```

The [candidate setup](candidate-setup.md) uses this same folder, so nothing is downloaded twice. While it is installed, `--remove` deletes nothing and says so.

## What it does

1. Checks the Mac. A problem is one line, and nothing is changed.
2. Shows the download size and the free disk, and asks. The files go to `~/.cache/qwen4-speed-check`, from pinned revisions, with a sha256 check. A download that stopped goes on when you run the command again. A file starts over, with one line that says so, if the network cannot continue a download or sent a web page in place of a model file. It uses your shell's proxy and CA settings and never weakens the TLS check.
3. Loads one model at a time on `127.0.0.1:18396`, with a 20 GiB cap. After a warm-up that is not timed, it reads made-up text of about 7K, 55K and 110K tokens, twice each.
4. If the engine reports the Neural Engine part of `glimmer` as `refused`, `no_gain` or `unavailable` after the warm-up, loads it once more with a new calibration.
5. Reads the 55K text two more times with `thinkingcap`, each from a fresh load, with `--ple-file-cache off` and then `on`.
6. Prints the block of a model as soon as it is done. If something stops, the block has the numbers up to there.
7. Writes the cold reading speeds of the model to `speed-<name>.json` in its folder. The candidate setup works out its limits from it. The file has numbers and fixed words only; one word says how the run ended: `none` (no stop), `memory`, `swap`, `pressure` or `other`. A run that did not get to the end replaces no older result, unless it showed that the model does not fit (`memory`, `swap` or `pressure`). The `on` load of step 5 counts for that too. The `off` load is only for comparison: a stop in it is not a failure of the run. Ctrl-C writes nothing.

A model is stopped when swap grows by more than 50 MB, memory pressure leaves normal, or the engine takes more than 20.5 GiB or its memory cannot be read. It is also stopped when the Mac is not on mains power after a timed read. It is not loaded again after that. Ctrl-C stops and unloads; a second Ctrl-C does it faster.

During a run macOS's own `caffeinate` keeps the Mac from going to sleep by itself. Leave the lid open.

It needs no admin rights, changes no settings and does not touch an existing install. Nothing is uploaded. Outside its folder, macOS keeps two small things of the engine: compiled Neural Engine programs and their calibration, in the system's cache folder for your user.

## The block

| Field | Meaning |
|---|---|
| `load_s` | Seconds from the engine's launch to its first answer, for each load. The downloaded files were checked before; for the installed model (`qwen4`) the engine's own check of the files is included |
| `neural` | `on:0.56` is the Neural Engine's share of the split layers; `off` for models without dense layers, such as `thinkingcap`; `off:unsupported` means it cannot be used here; `pending` means the engine had not decided. Other words are the engine's own |
| `recalibrated` | `no` (not needed, or it cannot help), `helped`, `no_help`, `undecided`, `no_flag` (this Splash has no such option), or `failed` (the engine ended, so the model was measured without it) |
| `table_rows` | Rows read from the n-gram table so far. Over 0 means the table is in use; `-` for a model without one |
| `peak_gib`, `wired_gib`, `resident_gib` | Highest footprint, wired and resident memory of the engine. For the footprint also the highest value that macOS kept, so a short peak counts |
| `wired_rise_gib` | Highest rise of the whole Mac's wired memory since before the load |
| `swap_mb` | Swap in use before the load / after |
| `cached` | Prompt tokens of the first read that came from the cache. Over 512 it was not a cold read, and its reading speed is left out |
| `read_s`, `read_tps` | First read: seconds to the first token, prompt tokens per second |
| `write_tps`, `write_by` | Writing speed after the first read, at temperature 0; measured by the engine, or by this script (`client`) if the engine gives no rate |
| `again_...` | The same request again, with the model's normal sampling: tokens from the cache, seconds, writing speed |
| `out`, `draft` | Tokens written, and the share of draft tokens accepted: first / again |
| `table_cache` | The value of `--ple-file-cache`. `auto` acts as `off` for this model |
| `file_gib`, `compressed_gib` | The Mac's file cache and compressed memory: before the load / at the end |

The file cache cannot be emptied without admin rights. So what ran before can make a read faster: both `table_cache` lines follow the main series, which ran with `on`; the second line also follows the first; and a first run follows the download. Compare the `file_gib` before each load.

The block has no names, paths or addresses.

## Options

| Option | Use |
|---|---|
| `--dry-run` | Do every check and show the plan; write and start nothing |
| `--only glimmer`, `--only thinkingcap` | One model |
| `--baseline` | Also measure the installed Qwen4 model with its `36gb-tight` settings |
| `--only qwen4` | Only that one, with no download |
| `--yes` | Download without the question |
| `--dir`, `--port` | Another folder or port |
| `--skip-power-check` | For a desktop Mac: no check for mains power or Low Power Mode |
| `--other-version` | Measure with another Splash version. The candidate setup uses such a result only while that version is installed |
| `--keep-log` | Keep the engine's log. It holds local paths, so do not share it |
