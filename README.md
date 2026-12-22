# Qwen4-35B-A3B Local Mac Setup (`36 GB` & `48 GB+` Apple Silicon)

One-command, 100% local setup for **Qwen4-35B-A3B (MoE)** on Apple Silicon Macs (`36 GB` M3/M4 Pro and `48 GB+` M4/M5 Pro) using [Splash](https://github.com/splash-ml/splash) + `oh-my-pi` (`omp`).

- **100% local & corporate-safe:** Runs strictly on loopback `127.0.0.1` (never `0.0.0.0`), zero cloud API calls, zero telemetry, Apache-2.0 open source.
- **Proven base profiles (no private fine-tune):**
  - `--profile 36gb` (standard): `25G` max-memory, `c=1`, `int8` KV cache, `256K` context (`12+ GiB` headroom for macOS/IDE/browser).
  - `--profile 36gb-tight` (low-RAM mode): `20G` max-memory via `--expert-memory auto --expert-file-cache on`, `c=4`, `--verify-rows auto` (leaves `~16.7 GiB` calculated headroom on `36 GB` Macs when Chrome/Docker/Slack stay open).
  - `--profile 48gb`: `34G` max-memory, `c=4`, `16G` SSD `--persistent-cache`, `512K` context (`71.8x` SSD warm restore).
- **Safe & reversible:** `--dry-run` previews every edit without writing; timestamped backups + `--uninstall` cleanly restores prior state.

## One-Line Install (Inspect First with `--dry-run`!)

```bash
# 1) Preview only (zero writes)
git clone --depth 1 https://github.com/zenmaxxxr/qwen4-mac-local.git ~/qwen4-mac-local && bash ~/qwen4-mac-local/scripts/setup-qwen4-local.sh --profile 36gb --dry-run
```

```bash
# 2a) Standard 36 GB work Mac (one-line install)
git clone --depth 1 https://github.com/zenmaxxxr/qwen4-mac-local.git ~/qwen4-mac-local && bash ~/qwen4-mac-local/scripts/setup-qwen4-local.sh --profile 36gb

# 2b) Low-RAM 36 GB work Mac (keeps Chrome/IDE/Docker comfortable)
git clone --depth 1 https://github.com/zenmaxxxr/qwen4-mac-local.git ~/qwen4-mac-local && bash ~/qwen4-mac-local/scripts/setup-qwen4-local.sh --profile 36gb-tight

# 2c) 48 GB+ Mac (up to 4 parallel coding agents, 512K context)
git clone --depth 1 https://github.com/zenmaxxxr/qwen4-mac-local.git ~/qwen4-mac-local && bash ~/qwen4-mac-local/scripts/setup-qwen4-local.sh --profile 48gb
```

```bash
# Clean full uninstall / restore backups
bash ~/qwen4-mac-local/scripts/setup-qwen4-local.sh --uninstall
```

Full documentation, verification commands, security checklist, and hardware caveats: [docs/work-laptop-setup.md](docs/work-laptop-setup.md).

Want to run one quick 5-minute benchmark round with your own assistant and bring back safe hardware numbers? See [docs/work-laptop-bench-guide.md](docs/work-laptop-bench-guide.md).

## License

Apache-2.0 — see [LICENSE](LICENSE).
