# Qwen4-35B-A3B Local Mac Setup (`36 GB` & `48 GB+` Apple Silicon)

One-command, 100% local setup for **Qwen4-35B-A3B (MoE)** on Apple Silicon Macs (`36 GB` M3/M4 Pro and `48 GB+` M4/M5 Pro) using [Splash](https://github.com/splash-ml/splash) + `oh-my-pi` (`omp`).

- **100% local & corporate-safe:** Runs strictly on loopback `127.0.0.1` (never `0.0.0.0`), zero cloud API calls, zero telemetry, Apache-2.0 open source.
- **Proven base profiles (no private fine-tune):**
  - `--profile 36gb` (few other apps open): `25G` max-memory, `c=1`, `int8` KV cache, `256K` context (`12+ GiB` headroom for macOS/IDE/browser).
  - `--profile 36gb-tight` (default below 46 GB RAM): `20G` max-memory via `--expert-memory auto --expert-file-cache on`, `c=4`, `--verify-rows auto` (leaves `~16.7 GiB` calculated headroom on `36 GB` Macs when Chrome/Docker/Slack stay open).
  - `--profile 48gb`: `34G` max-memory, `c=4`, `16G` SSD `--persistent-cache`, `512K` context (`71.8x` SSD warm restore).
- **Safe & reversible:** `--dry-run` previews every edit without writing; files it replaces are backed up first, and the docs say how to remove it (links below).

## One-Line Install (Inspect First with `--dry-run`!)

```bash
# 1) Preview only (zero writes)
git clone --depth 1 https://github.com/zenmaxxxr/qwen4-mac-local.git ~/qwen4-mac-local && bash ~/qwen4-mac-local/scripts/setup-qwen4-local.sh --dry-run
```

```bash
# 2a) 36 GB work Mac (the default there; keeps Chrome/IDE/Docker comfortable)
git clone --depth 1 https://github.com/zenmaxxxr/qwen4-mac-local.git ~/qwen4-mac-local && bash ~/qwen4-mac-local/scripts/setup-qwen4-local.sh --profile 36gb-tight

# 2b) 36 GB Mac with few other apps open (all experts in memory)
git clone --depth 1 https://github.com/zenmaxxxr/qwen4-mac-local.git ~/qwen4-mac-local && bash ~/qwen4-mac-local/scripts/setup-qwen4-local.sh --profile 36gb

# 2c) 48 GB+ Mac (up to 4 parallel coding agents, 512K context)
git clone --depth 1 https://github.com/zenmaxxxr/qwen4-mac-local.git ~/qwen4-mac-local && bash ~/qwen4-mac-local/scripts/setup-qwen4-local.sh --profile 48gb
```

**Remove it:** there is no uninstall option; the commands are in the docs. For the Qwen4 profiles (`36gb`, `36gb-tight`, `48gb`): [Uninstall](docs/work-laptop-setup.md#uninstall). For `glimmer` and `thinkingcap`: [Remove it](docs/candidate-setup.md#remove-it). Your backups stay; copy back by hand what you want.

**`omp-qwen4` hangs at `Working...`?** Update: `git -C ~/qwen4-mac-local pull && bash ~/qwen4-mac-local/scripts/setup-qwen4-local.sh --update-profile`. [What went wrong and how to check](docs/work-laptop-setup.md#omp-qwen4-hangs-at-working).

`omp-qwen4` reads a prompt file (`omp-qwen4 -p < prompt.txt`) but ignores a pipe unless you set `QWEN4_STDIN=1`. For omp commands such as `config` or `update`, run plain `omp`.

Full documentation, verification commands, security checklist, and hardware caveats: [docs/work-laptop-setup.md](docs/work-laptop-setup.md).

Want to run one quick 5-minute benchmark round with your own assistant and bring back safe hardware numbers? See [docs/work-laptop-bench-guide.md](docs/work-laptop-bench-guide.md).

Want to measure the reading and writing speed of two candidate models on a 36 GB Mac? See [docs/speed-check.md](docs/speed-check.md).

Want to install one of those two models with omp on a 36 GB Mac, with other apps open? See [docs/candidate-setup.md](docs/candidate-setup.md).

Want to know which local setup solves your small daily jobs best? `bash ~/qwen4-mac-local/scripts/work-ab-day.sh` compares two on made-up coding tasks in up to an hour, then starts your own model server again. During the test omp cannot write outside its folders or reach the internet, but it can read your files. See [docs/work-ab-tuning.md](docs/work-ab-tuning.md).

## License

Apache-2.0 — see [LICENSE](LICENSE).
