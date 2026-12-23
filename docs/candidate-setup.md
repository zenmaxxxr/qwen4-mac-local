# Candidate setup: a local coding agent on a 36 GB Mac

This installs one of two candidate models with Splash and omp, for a 36 GB Apple-silicon Mac on which other apps stay open. One of them is the default; the other one is installed on request, by its name.

| Name | Model | Download |
|---|---|---|
| `glimmer` | Muse Glimmer 1.5 30B, INT4 Q4_K, with its INT4 draft | 16.24 GiB |
| `thinkingcap` | ThinkingCap-Qwen4-35B-A3B, RCO Q3_K, with the DFlash2 draft | 36.48 GiB |

## The one command

```bash
bash ~/qwen4-mac-local/scripts/laptop-setup.sh
```

This installs the default and prints its name first. For the other one, on request, put its name at the end: `laptop-setup.sh <name>`. The default is set in one place, `DEFAULT_PROFILE` in `scripts/candidate_setup.py`. Without a copy of this repo yet: `git clone https://github.com/zenmaxxxr/qwen4-mac-local.git ~/qwen4-mac-local` first.

It does this, in this order:

1. Looks if a model server runs. If so it stops there and says how to end it. It never stops a server that it did not start.
2. Updates this repo (`git pull --ff-only`, always with the TLS check on). If that fails, or if your git settings switch the TLS check off for this address, it says so and goes on with the copy you have.
3. With `--measure` only: first looks if anything would stop the install (for example a file of yours in the way, or omp or Bun missing), then runs the [speed check](speed-check.md) for this model. The speed check looks at power, memory and the Splash version before it downloads anything, and it downloads the same files into the same folder. If it stops, nothing is installed.
4. Installs the setup: `setup-qwen4-local.sh --install-omp` with `--profile <name>`, or with `--default-candidate` when you gave no name. After a speed check it finds the files and the measured speed by itself. Just before it writes the setup files it looks again if a model server runs; if so, it stops and changes none of them. The same holds for `--update-profile`.
5. Checks it: starts the server, reads about 7K tokens cold and once more (then most of them must come from the cache), gives omp one small coding task, stops the server, and prints one table. Copy the lines from `BEGIN` to `END`.

After the check the model server is stopped. To use the setup, run `qwen4-splash-start`, then `omp-qwen4` in your project folder; the check prints these two after a `PASS`, and under them that omp [runs commands without asking](#what-is-installed). A running server holds up to 20 GB of memory until you run `qwen4-splash-stop`. If you had a Qwen4 profile installed before, the check also prints the command that goes back to it; the model files of that profile were not touched. It leaves that command out when it would not give the same setup again: when the earlier one had its own port, engine flags, model folder or offline default. The files that were replaced are in `~/.local/state/qwen4-splash/backups`.

Close big apps first: the check needs 21 GiB of free memory. Splash 1.9.1 or later is installed with Homebrew when it is missing. omp needs [Bun](https://bun.sh) 1.4.4 or later: `brew install oven-sh/bun/bun`.

See first what it would do. This changes nothing, and it fails when the install would fail:

```bash
bash ~/qwen4-mac-local/scripts/laptop-setup.sh --dry-run
```

| Option | Use |
|---|---|
| `--check-only` | Only step 5 (no update, no install) |
| `--no-update` | Leave out step 2 |
| `--measure` | Before the install run the speed check for this model (step 3: 30 minutes or more, on mains power) and set the limits from it. It needs Splash 1.9.1 to be there already. An old result does not stop it: it measures again |
| `--other-version` | With `--measure`: measure with the Splash version that is there, also when it is not 1.9.1 |
| `--read-speed <n>` | Use this cold read speed, in tokens per second |
| `--speed-file <path>` | Use this result file of the speed check, when it is not in the speed check's own folder |
| `--skip-agent` | Leave out the coding task |

Daily use: `qwen4-splash-start`, then `omp-qwen4`, then `qwen4-splash-stop`.

## What is installed

- **Model files** in `~/.cache/qwen4-speed-check`, the folder of the speed check, so a model it downloaded is used again. Repo, revision, size and sha256 of each file are pinned in `scripts/speed-check.py`, and only there. A wrong size or sha256 stops the install before any file of the setup is written.
- **The engine's settings**, also from `scripts/speed-check.py`, so the installed setup is the one that was measured: 256K context (262,144 tokens), one request at a time, `--max-memory 20G`, on `127.0.0.1` only.
- **omp 19.8.9** through Bun, when omp is missing or older. A newer omp is kept, with a warning.
- **omp settings** in `~/.config/qwen4-splash/omp`: thinking level `xhigh` for every role, the local server only, and no request limit in omp. The add-on `keep-task.ts` puts your own messages back in view after omp shortened the conversation.
- **The omp window** sends nearly the same request as `omp-qwen4 -p`, which is how the setup was tested. So omp's tone text, its notes on each tool call, its drawings (diagrams, figures, charts under tables, embedded pictures and pages) and its emoji reactions are off, and sessions get no title. What stays different: in the window the model can ask you a question (the `ask` tool), and omp adds some lines that have no setting: on formatting, on omp's own settings and on background jobs.
- **No question before a command.** omp runs commands and changes files without asking, unless you set `tools.approvalMode` in your own omp settings (`~/.omp/agent/config.yml`). Its default is `yolo`: everything runs. `write` asks before commands, `always-ask` also before file changes, and `always-ask-cached` before file reads too, with answers it can remember. The model is told to ask before destructive commands in the window, but that is only text in its prompt, not a check. So commit your work first.
- **One instruction** in `~/.omp/agent/model-instructions/qwen4-mac-local.md`. It asks this model to check each requirement before it finishes. omp reads such files from that folder only. It names this model, so other models do not get it. Installing a Qwen4 profile takes the file away only if it is still exactly what the installer wrote; if you changed it, it stays and the installer says so.

The installer never replaces a file that is not its own. If one is in the way (a start or stop script, `omp-qwen4`, a file in `~/.config/qwen4-splash/omp`, or the instruction), it stops before it downloads or writes anything, and lists the files. Move them away or rename them, then run it again; `--dry-run` shows the same list. A link or a folder in such a place counts as not its own, and so does the instruction after you changed it. The installer's own older files are replaced, with a backup of all but the instruction. `--update-profile` works too; it keeps the model.

| Setting | Value |
|---|---|
| Context | 262,144 tokens |
| Requests at a time | 1 |
| Engine memory cap | 20 GiB |
| Thinking level | `xhigh` |
| Longest answer | 65,536 tokens |
| omp retries (`retry.maxRetries`) | 0: a server that does not answer is an error, not a longer wait |
| Shrink point | 60,000 to 180,000 tokens, from the read speed |
| First-token timeout | 600, 900 or 1,200 s, from the read speed, see [below](#the-limits-from-the-read-speed) |

## Memory: the 20.5 GiB rule

The engine's cap is 20 GiB. The check looks at the engine's memory every second, and at the highest value that macOS kept for it. Over 20.5 GiB it stops the server and prints `MEMORY TOO HIGH` as a failure. It also stops when swap grows by more than 50 MB or memory pressure leaves normal. The server keeps its memory until you run `qwen4-splash-stop`: `--idle-release` is `off`, as in the measured setup.

## The limits, from the read speed

omp shortens ("compacts") a conversation at a set size, the shrink point. After that, or after a restart, the engine may have to read the whole request again without its cache. If that takes longer than omp's wait for the first token, the turn is lost. So both numbers come from the cold read speed `v` of your Mac:

- `L = 0.8 x timeout x v` is what a cold read can cover, with 20% to spare.
- The shrink point is the lower of `L - 22,000` and `L / 1.22`, rounded down to a full 1,000 (to a full 10,000 when the speed is only assumed), and never above 180,000. A request can be that much longer than the point.
- The timeout is the shortest of 600, 900 and 1,200 s with which the point reaches 180,000. If none does, it is 1,200 s, and the point is what that allows. A lower point means that omp shortens the conversation more often.
- If the point is below 60,000 even with 1,200 s, the model is too slow on this Mac for this setup. The installer says so and installs nothing.

Where `v` comes from, first match first (if the model fits is another question, see below the list):

1. `--read-speed <n>`, given in this call.
2. `--speed-file <path>`, a result file of the speed check. It must be valid, for this model, from this Mac, from the Splash version that is installed now, and from a speed check that ran to its end with a cold read of the largest size, 110K tokens; otherwise the installer stops.
3. The result file that the speed check left in its own folder (`speed-<name>.json`). If it cannot be used, for the same reasons, the installer warns and goes on to the next source.
4. An assumption for this class of Mac: 170 tokens/s for `glimmer`, 700 tokens/s for `thinkingcap`. This is only a start value until the Mac is measured. The output and `local.yml` then say that the limits are an estimate, how long the screen can stay silent, and the command that measures the speed.

From a result file it takes the cold read of 110K tokens, and the slowest one if there are more. It never uses the speed of a smaller read.

If a result in 2 or 3 is from this Mac and the installed Splash version and says that the model did not fit, nothing is installed, wherever the speed comes from: the engine took more than 20.5 GiB, swap grew by more than 50 MB, or memory pressure left normal. The message has the reason and the highest memory. Close apps and run the speed check again, or install the other one; it prints both commands. `--measure` runs the speed check again by itself. `--read-speed` replaces the speed of a good result, but it does not get past this one.

After the speed check, run the one command again, or `setup-qwen4-local.sh --update-profile`. Both take the measured speed by themselves, with no extra option. `--update-profile` keeps a speed you once gave with `--read-speed` or `--speed-file` only while there is no usable result file in the speed check's folder.

| Read speed | Timeout | Shrink point | Longest silent read |
|---|---|---|---|
| 700 tokens/s, assumed or measured | 600 s | 180,000 tokens | about 6 minutes |
| 170 tokens/s, assumed | 1,200 s | 130,000 tokens | about 16 minutes |
| 170 tokens/s, measured | 1,200 s | 133,000 tokens | about 16 minutes |
| 110 tokens/s | 1,200 s | 83,000 tokens | about 16 minutes |

The longest silent read is the shrink point plus 22,000 tokens, or times 1.22 if that is more, at the read speed. It is never more than 80% of the timeout, so 16 minutes at most.

A longer wait also means that omp takes longer to notice a server that is stuck. omp itself does not retry, but its client tries each request twice, so the error can take two timeouts: 40 minutes at most.

### When the default is slow on this Mac

If you gave no name, the speed was measured (not assumed, not given with `--read-speed`) and the shrink point would be below 75,000, nothing is installed. The message has the measured speed, the point, the command for the other one, and the command that installs the default anyway, by its name. With a name, a setup is installed down to the 60,000 above. The same holds after `--measure`: the speed is measured then, so a slow default is not installed until you choose.

## What it leaves alone

No admin rights, no system settings, no start at login. It uses the proxy and CA settings of your shell as they are, never turns off a TLS check, and does not touch other software or the network setup. If a download is blocked, it stops and says so; ask the people who run your network.

The table has numbers and fixed words only. The logs `check-server.log` and `check-omp.log` in `~/.local/state/qwen4-splash` hold local paths, so do not share them.

## Remove it

Stop the server, remove the start script (then the speed check may delete the model files), and delete the rest. The line with `shasum` removes the instruction only if you did not change it; it prints `FAILED` and keeps the file if you did. Every other line deletes files of this setup by name, so a file of yours stays.

```bash
qwen4-splash-stop
rm ~/.local/bin/qwen4-splash-start ~/.local/bin/qwen4-splash-stop ~/.local/bin/omp-qwen4
shasum -a 256 -c ~/.local/state/qwen4-splash/instruction.sha256 && rm ~/.omp/agent/model-instructions/qwen4-mac-local.md
rm -f ~/.local/state/qwen4-splash/instruction.sha256 ~/.local/state/qwen4-splash/port
rm -f ~/.local/state/qwen4-splash/splash.log ~/.local/state/qwen4-splash/check-server.log ~/.local/state/qwen4-splash/check-omp.log
rm -f ~/.config/qwen4-splash/omp/local.yml ~/.config/qwen4-splash/omp/local-splash.ts ~/.config/qwen4-splash/omp/keep-task.ts
python3 ~/qwen4-mac-local/scripts/speed-check.py --remove
```

`~/.local/state/qwen4-splash/backups` stays, if it is there. It has your old files: copies of what the installer replaced, with any change you made in them. Look through them and delete by hand what you do not need.

The engine's own prompt cache stays too. See [SSD prompt cache](work-laptop-setup.md#ssd-prompt-cache).
