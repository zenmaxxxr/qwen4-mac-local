# Local Qwen4-35B-A3B Setup for Apple Silicon Work Laptops

This guide installs a local coding stack on a 36 GB or 48 GB+ Apple Silicon Mac: **Qwen4-35B-A3B-oQ4e-mtp** + **Splash 1.9.1** + **DFlash2** + **omp**. The model server listens on loopback only (`127.0.0.1:18096`). Prompts do not leave the machine.

The script is safe on a managed company laptop. It runs as your user, it only coexists with company security tools, and it never edits your existing omp, AWS/Bedrock or Claude settings.

## Requirements

- **Mac:** Apple Silicon (`arm64`), **macOS 26+**
- **Memory:** **36 GB** (for example M3 Pro) or **48 GB+** unified memory (`>=32 GiB` hard minimum)
- **Disk:** **>=45 GiB** free SSD space (about 34 GiB of weights)
- **Tools:** Xcode Command Line Tools, [Homebrew](https://brew.sh), `python3`, `curl`, `omp`, and one of `hf`, `huggingface-cli` or `uvx`

On a managed Mac, get Homebrew and the Command Line Tools from your company's Self Service app or from IT if they are not there yet.

## Install

Preview every action first. The dry run writes nothing. It shows each file it would create, update or skip, with a diff for each update:

```bash
./scripts/setup-qwen4-local.sh --dry-run
```

Run the installer as your own user. Do not use `sudo`: the script needs no admin rights, and its files and weights go in your home folder. It picks the `36gb-tight` profile below 46 GB of RAM (see [36gb-tight](#36gb-tight-busy-work-laptop-under-20-gib-for-splash)) and `48gb` from there. With few other apps open on a 36 GB Mac, you can pass `--profile 36gb`:

```bash
./scripts/setup-qwen4-local.sh
```

The installer does these steps in this order:

1. It checks the Mac (Apple Silicon, macOS 26+, RAM, free SSD).
2. It checks the proxy and CA settings in your shell (see [Corporate network](#corporate-network)).
3. It checks that it can write every install folder. If one is read-only, it stops before any download.
4. It installs Splash `>=1.9.1` with `brew install incoai/tap/splash` if Splash is missing.
5. It downloads the two public repos at pinned commits into `$HOME/local-llm-lab/models`.
6. It checks the sha256 of every downloaded file against the manifest in the script.
7. It writes its own files (see [Files](#files-and-no-clobber-rules)).

### Options

```bash
# Use a set profile or another weight folder
./scripts/setup-qwen4-local.sh --profile 36gb --model-dir "$HOME/models"

# Override settings with a profile JSON
./scripts/setup-qwen4-local.sh --profile-json ./my_profile.json --dry-run

# Make the launchers again; weights that are already there get the sha256 check
./scripts/setup-qwen4-local.sh --skip-download

# No network at all: Splash and the weights must already be on the Mac
./scripts/setup-qwen4-local.sh --offline --skip-download

# Rewrite only the generated files with the current profile (see below)
./scripts/setup-qwen4-local.sh --update-profile --dry-run
```

`--update-profile` updates an earlier install to the current profile:

- It reads the profile, port, model folder and offline default from the installed `qwen4-splash-start`, and keeps them.
- It does no brew install and no download. It still runs the sha256 check of the weights.
- It stops and changes nothing if there is no install, if `qwen4-splash-start` is not ours, if Splash is missing, or if the weights are missing.
- It lists the Splash settings that change. Values from an earlier `--profile-json` are not kept: pass the same file again with `--update-profile --profile-json <file>`.
- It never restarts a running Splash. Run `qwen4-splash-stop && qwen4-splash-start` to use the new flags.

## Company security tools: coexist only

The script only coexists with company security tools. It never disables, bypasses, hides from or weakens a security tool, an MDM profile, a proxy or a certificate policy. When a step would need that, the script stops and tells you to ask IT.

| Tool or policy | What the script does | What the script never does | If it blocks you |
|---|---|---|---|
| **Device management** (your company's MDM, self-service app store) | Runs as your user. Writes only in `~/.local/bin`, `~/.config/qwen4-splash`, `~/.local/state/qwen4-splash` and the model folder. | Uses admin rights, changes or removes profiles, adds launchd items, cron jobs or login items, changes system settings. | Ask IT for Homebrew, the Command Line Tools or Splash through your company's self-service app store. |
| **VPN or web filter** (also TLS inspection) | Downloads use your `HTTPS_PROXY` / `NO_PROXY` and your company CA (`SSL_CERT_FILE` / `REQUESTS_CA_BUNDLE`) as they are. The launchers put `127.0.0.1,localhost` first in `NO_PROXY` and `no_proxy`, so local calls do not go to the proxy. Each one keeps your own hosts (an unset one takes the other's value), and `*` stays `*`. | Turns off TLS checks, unsets or changes proxy settings for other hosts, changes network or firewall settings. | Ask IT to allow `huggingface.co` and the Hugging Face download CDN, or to give you the company CA bundle. Or use `--offline` with weights that IT gives you. |
| **Endpoint protection** (antivirus, EDR) | Leaves it alone. Splash runs as a normal user process that it can see. | Stops, pauses or excludes it, removes quarantine flags, hides files or processes, looks for it. | If it quarantines Splash, ask IT. Do not work around it. |
| **Certificates and keychain** | Reads the CA bundle path that you set. | Adds, removes or trusts certificates. | Ask IT for the CA bundle file. |
| **Company telemetry** | The omp overlay has no telemetry keys, so a company OTLP export in your omp config stays on. | Turns off telemetry or audit exports. | Not applicable. |
| **AWS Bedrock, Claude Code, omp** | `omp-qwen4` passes `AWS_PROFILE`, `CLAUDE_CODE_USE_BEDROCK` and the proxy settings through unchanged. Plain `omp` keeps working as before. | Reads or writes the AWS config and credentials, the Claude settings or `~/.omp/agent/config.yml`. | Not applicable. |

The script stops before any network use if your shell turns TLS checks off:

| Setting in your shell | Result |
|---|---|
| `PYTHONHTTPSVERIFY` is `0` | Stop |
| `NODE_TLS_REJECT_UNAUTHORIZED` is `0` | Stop |
| `GIT_SSL_NO_VERIFY`, `UV_INSECURE_HOST` or `PIP_TRUSTED_HOST` has any value | Stop |
| A `UV_*` or `PIP_*` index, find-links or Python mirror URL starts with `http://` | Stop |
| A uv config file (`UV_CONFIG_FILE`, `~/.config/uv/uv.toml` or `/etc/uv/uv.toml`) has `allow-insecure-host` or an `http://` source | Stop |
| Only when brew installs Splash: `HOMEBREW_CURLRC` is set (in the shell or a `brew.env` file) and the curlrc, or a file it includes, has `insecure`, `proxy-insecure` or `-k` | Stop |
| Only when brew installs Splash: your git config sets `http.sslVerify` to false | Stop |
| `SSL_CERT_FILE`, `REQUESTS_CA_BUNDLE` or `CURL_CA_BUNDLE` is set but empty, or points to a missing file | Stop |
| `SSL_CERT_DIR` is set but is not a folder | Stop |
| `HF_ENDPOINT` is set but empty, or does not start with `https://` | Stop |
| All of these are unset (the usual case) | Continue |

The script prints only safe text from these settings. It replaces control characters with `?`, and user names, passwords and tokens with `***`.

`--offline` and `--skip-download` (with Splash already installed) use no network, so this check does not run for them.

## Corporate network

Set `HTTPS_PROXY`, `NO_PROXY` and `SSL_CERT_FILE` in your shell as IT tells you, before you run the installer. The script uses them as they are. Check the `Proxy` and `CA` lines of the dry run:

```bash
./scripts/setup-qwen4-local.sh --dry-run
```

- The dry run shows the proxy with any user name and password replaced by `***`.
- Python downloaders read either `SSL_CERT_FILE` or `REQUESTS_CA_BUNDLE`. When you set only one, the script also gives the other one the same value, for the downloader only.
- If a download fails, the script stops and prints what to check (proxy, CA bundle, allowlist). It never retries with TLS checks off.
- `HF_TOKEN` is passed to the downloader through the environment and is never printed or written.

## Offline mode

Use offline mode when the laptop cannot reach Hugging Face. Copy the weights into the model folder first (for example from IT or from another Mac), then run:

```bash
./scripts/setup-qwen4-local.sh --offline --skip-download
```

- The installer does no brew install and no download. Splash must already be installed.
- The weights must be in the model folder, and they still get the sha256 check. A missing or wrong file stops the install, also with `--skip-download`.
- The launchers then start in offline mode by default (`splash serve --offline`, `HF_HUB_OFFLINE=1`, `omp --offline`).

You can choose the mode at each start. The first match wins:

| Order | Setting | Example |
|---|---|---|
| 1 | Flag | `qwen4-splash-start --offline` or `--online` |
| 2 | `QWEN4_OFFLINE` (`0` or `1`) | `QWEN4_OFFLINE=1 qwen4-splash-start` |
| 3 | `SPLASH_OFFLINE` (`0` or `1`) | `SPLASH_OFFLINE=1 qwen4-splash-start` |
| 4 | Install mode | `1` after `--offline`, else `0` |

`omp-qwen4` reads `QWEN4_OFFLINE` and the install mode in the same way.

Splash gets about 5 MB of tokenizer files from `Qwen/Qwen4-35B-A3B` on its first online start and keeps them in its cache. A Mac that never started Splash online needs that cache before an offline start.

## Supply chain: pinned revisions and sha256

The script downloads two public repos at fixed commits. It checks every file against a sha256 manifest that is part of the script.

| Repo | Pinned commit | Files checked |
|---|---|---|
| `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` | `b2ba2a33a33b9885ec2795ad418bcf54735499d1` | 22 |
| `incoai/Qwen4-35B-A3B-DFlash2` | `c5a9152602aa9af9165e518f1df3aa09688217fe` | 6 |

- A missing file, a wrong size or a wrong sha256 stops the install. The script deletes nothing. Move the folder away and run again for a clean copy.
- An extra file in a model folder also stops the install, because Splash reads the whole folder. Move the file out. Only `.DS_Store` and the `.cache/huggingface/` download notes can stay.
- A profile JSON can repeat the pinned repo or commit but cannot change it. A branch or tag name is refused because it can move.
- The `uvx` downloader is pinned to `huggingface-hub==2.6.0`.

Known gaps: the Homebrew tap `incoai/tap/splash` and the Splash tokenizer cache are not pinned by this script.

## Files and no-clobber rules

The script writes only its own files. Each file has the line `Generated by setup-qwen4-local.sh` near the top.

| File | Path | Mode |
|---|---|---|
| Start script | `~/.local/bin/qwen4-splash-start` | `755` |
| Stop script | `~/.local/bin/qwen4-splash-stop` | `755` |
| omp launcher | `~/.local/bin/omp-qwen4` | `755` |
| omp extension | `~/.config/qwen4-splash/omp/local-splash.ts` | `644` |
| omp overlay | `~/.config/qwen4-splash/omp/local.yml` | `644` |
| Saved port, log, pid | `~/.local/state/qwen4-splash/` | user |
| Backups | `~/.local/state/qwen4-splash/backups/` | `700` |
| Proposed copies | `~/.local/state/qwen4-splash/pending/` | `700` |

What happens to each target:

| Target state | Action |
|---|---|
| Missing | Create it. |
| Our file, same content | Leave it. |
| Our file, other content | Back it up, then replace it in one atomic step. |
| Not our file, a symlink, a folder or unreadable | Leave it untouched. Put the new copy in `pending/` and print a `diff -u` command. A candidate setup stops instead, before any change. |

- The omp extension and overlay are loaded only by `omp-qwen4` (`--extension` and `--config`). Other omp providers named `local` keep working in plain `omp`.
- An earlier version of this script wrote `~/.omp/agent/extensions/local-splash.ts` and `~/.omp/agent/local.yml`. When those copies have the marker line, the installer moves them to `backups/`. A file without the marker stays where it is.
- If that earlier version replaced your own `local.yml`, the installer prints the backup path and the `cp -p` command to put it back. It does not restore it for you.

## Hardware profiles

The built-in profiles are the proven qwen4 winning profile (v1, 2026-12-21, schema `2.0.0`). An exact paired benchmark on 2026-12-21 (the c=1/c=4 speed and memory runs only) found the wave2-turbo v2 flags slower at c=1 by more than the run spread (wall +8.4%, over 2x the v1 spread). A separate single fresh 6-task run then scored 4/6 against v1's earlier baseline of 5/6; that task comparison was not paired. So v1 stays the 48 GB / 36 GB standard default, and the profile ships only the 36gb-tight mode from v2. A share-safe copy is in the repo at `profiles/winning_base_profile.json` (the paired-bench record is inside it), and a test keeps the script and the file the same. The old v1.0 rollback file is deleted: its flags are now the standard sections.

| Setting | `36gb` (M3 Pro, 32-45 GB) | `48gb` (48 GB+) |
|---|---|---|
| Context window (`--max-context`) | `262144` (256K) | `524288` (512K) |
| Output tokens (omp `maxTokens`) | `32768` | `65536` |
| Server concurrency (`--max-concurrent-requests`) | `1` | `4` |
| omp wait for the first token (`streamFirstEventTimeoutSeconds`) | `600` | `900` |
| Subagent concurrency (`task.maxConcurrency`) | `1` | `3` |
| KV cache / activations (`--kv-format` / `--activations`) | `int8` / `auto` | `int8` / `auto` |
| PLE file cache (`--ple-file-cache`) | `on` | `auto` |
| Row verification (`--verify-rows`) | `auto` (Splash default; rolled back after the paired speed bench and a single fresh 6-task run: 4/6 vs v1's earlier baseline 5/6) | `auto` (same) |
| Memory cap (`--max-memory`) | `25G` | `34G` |
| SSD prompt cache (`--persistent-cache`, `--max-cache-disk`) | on, `12G` | on, `16G` |
| Thinking (`--strict-thinking`, `preserveThinking`) | `auto`, `true` | `auto`, `true` |
| Decode gap (`--decode-gap`) | Splash default (`500` ms) | `150` ms (the proven v1 value) |
| Default thinking level / top role effort | `high` / `high` | `high` / `xhigh` |
| Compaction (`thresholdTokens` / `keepRecentTokens`) | `100000` / `20000` | `100000` / `20000` |
| Bind address | `127.0.0.1:18096` | `127.0.0.1:18096` |

- Splash `auto` turns the PLE file cache on only for 48 GB+ Macs, so both 36 GB profiles set `--ple-file-cache on` themselves.
- `--decode-gap 150` is the proven v1 value for 48gb. The exact paired bench (2026-12-21) measured the full v2 flag set (`--verify-rows all` + `--decode-gap 5000` + `--ple-file-cache on`) at -27.9% per-lane decode on the c=4 growing run (40.8 -> 29.4 t/s), even though the wall time was -13.1% and TTFT -50.2%; no single flag was isolated.
- `--decode-gap 5000` stays only in `36gb-tight`: the wave2 run measured -40.8% max TTFT at c=4 under the full v2 flag set, and the paired bench did not re-measure the tight mode.
- The script keeps its own port (`18096`) and idle release (`10m`). It does not take the eval port or `--idle-release off` from the eval file.
- **xhigh guard:** `xhigh` needs `maxTokens >= 65536`. On the `36gb` profiles the extension does not offer `xhigh`, and `omp-qwen4 --thinking xhigh` stops with an error. Use `high`.
- **Thinking levels:** `low`, `high` and `off` (`xhigh` on `48gb`). `omp-qwen4` refuses every other level, because omp would quietly run a nearby one: `medium`, for example, as `low`.

### 36gb-tight (busy work laptop, under 20 GiB for Splash)

The default below 46 GB of RAM, for a 36 GB Mac that runs Chrome, Slack, Zoom and Docker at the same time:

```bash
./scripts/setup-qwen4-local.sh --profile 36gb-tight
```

It streams expert rows through the file cache instead of holding them in Metal: `--expert-memory auto --expert-file-cache on --max-memory 20G --decode-gap 5000`, concurrency `4`, and `--verify-rows auto` (Splash's streamed-expert cycle cost line then optimizes the draft verify width; see `verify_rows_note` in the profile). Measured on a 48 GB Mac with --max-memory 20G: 18.59-19.27 GiB used, 12/12 at 230K; on a 36 GB Mac that leaves ~16.7 GiB for macOS and all apps (calculated, not tested on a 36 GB Mac). The measured 18.59-19.27 GiB figures are at 64K context; the profile's own estimate at 230K context is 20.14 GiB, just over the 20 GiB floor. This retires the 3-bit `oQ3h-mtp` fallback. Do NOT pass a fixed `--expert-memory 15G` with `--max-memory 20G`: it needs 20.214 GiB, over the 20G floor.

### glimmer and thinkingcap (candidate setups)

Two other models, each with its own download, for a 36 GB Mac with other apps open. `auto` never picks them. They are the only profiles that write a file in `~/.omp`: `~/.omp/agent/model-instructions/qwen4-mac-local.md`, one instruction for that model only. Installing another profile removes it, unless you changed it. Unlike the other profiles they stop, before they change anything, when a file that is not the installer's own is in the way. See [candidate-setup.md](candidate-setup.md).

### Your own profile JSON

`--profile-json` takes two kinds of file:

- A copy of `winning_base_profile.json` (schema `1.x` or `2.x`). The script checks every value against its own rules and uses the `profile_36gb` or `profile_48gb` section. In schema `2.x` the `36gb` section nests its splash flags under `standard_full_ram` (for `--profile 36gb`) or `tight_work_laptop_under20g` (for `--profile 36gb-tight`). The model, draft model and commit must be the pinned ones. An unknown Splash flag, a flag given twice, or a flat key such as `kv_format` next to the sections stops the run, and nothing changes.
- A flat file with only the keys you want to change, for example `{"kv_format": "nvfp4"}`. The script warns about a key it does not know. Two values for one setting, or one key twice, stop the run.
- Sizes follow Splash's rules: a number with `K`, `M` or `G` (for example `24G`), and `"0"` turns the SSD cache off.

Use `--update-profile` with `--profile-json` to change an install that is already there. Run it with `--dry-run` first to see the diff.

## 36 GB RAM tips (stay at 0 swap)

- Keep open apps at 10-11 GiB or less, so Splash has 25 GiB.
- If company apps leave you only 23.5-25 GiB, use `--profile 36gb-tight`: it fits Splash under 20 GiB with expert rows streamed through the file cache (the profile retired the old nvfp4 fallback).
- To cap Splash below the winning 25G budget, use a profile JSON with `{"max_memory": "24G", "max_cache_disk": "10G"}` and `--update-profile`.
- Keep concurrency at `1` on 36 GB Macs; `36gb-tight` ran safely at `4` with the 20G cap (48 GB measurement; 36 GB headroom is calculated).
- Splash releases the model after 10 idle minutes (`--idle-release 10m`). Set `SPLASH_IDLE_RELEASE=30m` or `off` to change this.
- omp compacts the context at about 100K tokens.

### SSD prompt cache

`--persistent-cache` keeps KV pages made from your prompts on the SSD, so a restart does not compute them again.

- Folder: `~/Library/Caches/Splash/prefix-cache`, up to `12G` (`36gb`) or `16G` (`48gb`).
- The folder holds data made from your prompts. It stays on this Mac, under your user.
- To clear it, stop Splash, then delete the folder.
- To turn it off, use a profile JSON with `{"persistent_cache": false, "max_cache_disk": "0"}` and `--update-profile`.

## Start, self-test and daily use

Make sure that `$HOME/.local/bin` is on your `PATH`, then:

```bash
# 1. Start the loopback Splash server (waits until /v1/models answers)
qwen4-splash-start

# 2. Run the 60-second self-test
./scripts/setup-qwen4-local.sh --self-test

# 3. Start omp on the local model
omp-qwen4

# 4. Stop Splash to free the RAM
qwen4-splash-stop
```

`qwen4-splash-start` refuses to start when:

- another `qwen4-splash-start` runs at the same time (it holds `~/.local/state/qwen4-splash/start.lock`),
- another server already answers on the port,
- `QWEN4_SPLASH_PORT` is not a number from `1024` to `65535`.

`qwen4-splash-stop` sends a signal only to the Splash server that `qwen4-splash-start` started. Start records its pid, port and start time, so a reused pid gets no signal and the stale PID file is removed. When Splash already runs on another port, start stops and tells you to run `qwen4-splash-stop` first.

`--self-test` runs three checks against `http://127.0.0.1:18096` (or `QWEN4_SPLASH_PORT`, or the saved port):

1. `/v1/models` lists `local/qwen4-35b-a3b`.
2. A tool call returns the exact JSON arguments.
3. A Python answer passes an AST guard, a 2 s time limit and 4 unit checks. The test also shows tok/s and swap change.

## Troubleshooting

- **macOS older than 26:** Splash 1.9.1 needs macOS 26+.
- **Download fails behind the VPN:** check `HTTPS_PROXY`, `NO_PROXY` and `SSL_CERT_FILE`, then ask IT to allow Hugging Face. Do not turn off TLS checks.
- **"TLS checks are weakened in this shell":** unset or fix the settings that the message lists, then run again.
- **"failed the sha256 check":** move the named model folder away and run again. If it fails again, your network may change files in transit; tell IT.
- **"Left ... untouched":** a file at that path is not ours. Compare it with the proposed copy (`diff -u` command in the output) and merge by hand.
- **Port `18096` in use:** set `"port"` in a profile JSON and run the installer again, or use `QWEN4_SPLASH_PORT=18097 qwen4-splash-start` with `SPLASH_URL=http://127.0.0.1:18097 omp-qwen4`. `SPLASH_URL` must point at `127.0.0.1` or `localhost`; any other host stops the extension.
- **Splash exited before ready:** read `~/.local/state/qwen4-splash/splash.log`.
- **"not in the pinned manifest":** move the named extra file out of the model folder, then run again.
- **"xhigh needs max_tokens >= 65536":** use `--thinking high` on the `36gb` profile.
- **omp cannot find `splash/local/qwen4-35b-a3b`** (`local/splash_35b` in earlier versions): start omp with `omp-qwen4`. It loads `~/.config/qwen4-splash/omp/local-splash.ts` and `~/.config/qwen4-splash/omp/local.yml`.

### omp-qwen4 hangs at Working

Earlier versions wrote a request limit (`maxInFlightRequests.local`, `1` on the `36gb` profile) into the generated omp overlay. Each request took one slot in omp and then asked for a second one, so with a limit of 1 omp waited on itself: it printed `Working...` and sent nothing. A limit of 4 did the same once 4 requests overlapped. The overlay now sets no limit (Splash queues requests itself), and the extension only describes the model and checks the address: omp's own client sends the requests, once. omp's wait for the first token (600 s, 900 s on `48gb`) also runs while a request waits in Splash's queue: on `36gb`, which runs one request at a time, long turns behind each other can end in a timeout error although the server is healthy. That is an error, not a hang; `36gb-tight` runs up to 4 requests side by side. The model is now called `splash/local/qwen4-35b-a3b`.

Check whether a run was hit (any number above 0 means yes):

```bash
grep -c "in-flight limit blocked" ~/.omp/logs/*.log
```

Update, then try it:

```bash
git -C ~/qwen4-mac-local pull
bash ~/qwen4-mac-local/scripts/setup-qwen4-local.sh --update-profile
grep maxInFlightRequests ~/.config/qwen4-splash/omp/local.yml   # prints nothing
qwen4-splash-start
omp-qwen4 -p "Reply with ok"
```

The update backs up the old `local.yml` and `local-splash.ts` first and lists what it replaced. If you edited `local.yml` and removed its marker line, the script leaves it alone and prints the one command that updates it, or says what to change by hand. Limits for other providers stay.

`omp-qwen4` uses only the local model and stops with an error when no server answers. For other models and other omp commands (`config`, `update`, `commit` and so on), run plain `omp`; `omp-qwen4` refuses them, except `acp` and `models` (which prints the model and the address it would use). It also refuses `--config` and ignores `PI_CONFIG_FILES`: change its own `local.yml` instead.

**Where prompts go:** before each start, and again before each request, `omp-qwen4` checks that omp uses the server at `127.0.0.1`. If not, it stops and sends nothing. The usual cause is a provider named `splash` in your own `~/.omp/agent/models.yml`: rename it there. Side jobs of omp (titles, compaction, sub-agents, describing an attached image) can only pick the local model too; it reads text only, so an attached image is not described. omp's web tools still work: a search query or a page address the model asks for goes to the internet. omp's memory is off in the `local.yml` that setup writes, because it can send the conversation to another server (if you keep an edited `local.yml`, setup prints the lines to add); plain `omp` keeps your setting. Three more omp features are outside these checks. `/live` voice and the cloud actions of `security_scan` need a separate cloud login. Telemetry is sent if `OTEL_*` names in your environment or a `.env` file turn it on, and it includes message text if its content option is set. The check does not wait for other providers, so a network that blocks them does not matter.

**A silent server:** omp waits for the first token (600 s, 900 s on `48gb`), tries once more, then ends with an error: after at most 20 minutes, or 30 on `48gb`. With `-p`, a reply without any text is an error too.

**Piped input:** a file works as usual (`omp-qwen4 -p < prompt.txt`). A pipe is ignored, with a note, because omp waits forever on a pipe that its writer never closes. To send a pipe, set the switch: `git diff | QWEN4_STDIN=1 omp-qwen4 -p "Review this"`.

## Uninstall

Stop the server, then remove only the files that have the marker line:

```bash
qwen4-splash-stop 2>/dev/null || true
for f in "$HOME/.local/bin/qwen4-splash-start" \
         "$HOME/.local/bin/qwen4-splash-stop" \
         "$HOME/.local/bin/omp-qwen4" \
         "$HOME/.config/qwen4-splash/omp/local-splash.ts" \
         "$HOME/.config/qwen4-splash/omp/local.yml"; do
  if [ -f "$f" ] && [ ! -L "$f" ] && head -n 5 "$f" | grep -q 'Generated by setup-qwen4-local.sh'; then
    rm -f "$f"
  fi
done
rm -f "$HOME/.local/state/qwen4-splash/splash.log" \
      "$HOME/.local/state/qwen4-splash/splash.pid" \
      "$HOME/.local/state/qwen4-splash/start.lock" \
      "$HOME/.local/state/qwen4-splash/port"
```

To also clear the SSD prompt cache (while Splash is stopped):

```bash
rm -rf "$HOME/Library/Caches/Splash/prefix-cache"
```

Keep `~/.local/state/qwen4-splash/backups/` until you have looked at it. It can hold the only copy of a file that an earlier run replaced.

To also remove the weights (about 34 GiB) and Splash:

```bash
rm -rf "$HOME/local-llm-lab/models/Qwen4-35B-A3B-oQ4e-mtp" \
       "$HOME/local-llm-lab/models/Qwen4-35B-A3B-DFlash2"
brew uninstall incoai/tap/splash
```

## Open work

- Verify `profile_36gb` directly on a physical 36 GB M3 Pro laptop. The tight-mode numbers were measured on a 48 GB Mac with `--max-memory 20G`; the ~16.7 GiB left for macOS and all apps on a 36 GB Mac is calculated, not tested on a 36 GB Mac.
