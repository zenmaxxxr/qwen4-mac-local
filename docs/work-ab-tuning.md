# Which local setup for small daily jobs? Test it, then decide

`scripts/work-ab.py` gives [omp](https://github.com/can1357/oh-my-pi) the same small made-up coding tasks with two local setups and prints one block of numbers. A second command adds up several days and says what the numbers mean for the daily default.

```
 one run, at most 60 minutes                              several days
+-----------------------------+                         +--------------------+
| today's first setup         |   same tasks,           | day 1  a then b    |
|   load, warm up, tasks 1..n | --------------+         | day 2  b then a    |
| stop its server             |               |         | day 3  a then b    |
+-----------------------------+               v         | ...                |
| the other setup             |   pairs: tasks that     +--------------------+
|   load, warm up, tasks 1..n |   both finished  -----> summarize -> verdict
+-----------------------------+
```

## Run it

You need Splash 1.9.1, omp, the model files of both setups, 21 GiB of free memory and mains power. Nothing is downloaded. Stop the installed server first (`qwen4-splash-stop`).

```bash
python3 -I -B ~/qwen4-mac-local/scripts/work-ab.py run --dry-run
python3 -I -B ~/qwen4-mac-local/scripts/work-ab.py run
python3 -I -B ~/qwen4-mac-local/scripts/work-ab.py run --subset quick
```

The first line only checks and shows the plan. The second takes up to 60 minutes, the third up to 25 with one task of each kind. Then add up all days so far:

```bash
python3 -I -B ~/qwen4-mac-local/scripts/work-ab.py summarize
```

It reads the files that each run saves in `~/.local/state/qwen4-work-ab`. You can also name files with blocks that you copied; the same block counts once.

Side a is the baseline (`--baseline`; without it, the setup that the installer takes when you name none). Side b is the one you try (`--variant`; without it, `36gb-tight`).

Both take `glimmer`, `thinkingcap`, `36gb-tight` or a name from [`profiles/work-ab-variants.json`](../profiles/work-ab-variants.json). For variants of your own, copy that file and give it with `--config`. For one try, change side b on the command line: `--extra-splash-flag=--FLAG=VALUE`, `--thinking-budget N`, `--role-level ROLE=LEVEL`, `--omp-overlay-patch FILE`.

## What it does, and what it does not

| | |
|---|---|
| Tasks | 15, all invented: Python 3, Bash 2, unit tests 2, Terraform plans 2, logs 2, SQL 2, a bug to explain and a commit message |
| Checks | Hidden, and outside the folder omp works in. Code is run, tests must find planted bugs, answers are compared. A task counts only when every check passes |
| Fair pairs | The same tasks for both. Which setup goes first changes every day, and so does the first task |
| Time | The run ends by itself within 60 minutes. A task without its partner does not count. A task over 10 minutes is not solved |
| Stop line | It looks every second. Over 20.5 GiB of engine memory, 50 MB more swap, or memory pressure that is not normal ends the whole run at once |
| Your setup | Not touched. It has its own port, its own work folder (deleted afterwards) and its own result files. It stops only the server it started, and does not start beside another one |
| omp in the test | Runs in the sandbox of macOS: it can write only in its task folder, and reach only this model server. It cannot read this repo or end other programs |
| The block | Numbers and fixed words. No path, no name, no time of day, no text of a prompt or a model |

It tests short single tasks. It says nothing about long sessions or big changes across many files.

## The rule for the daily default

Accuracy comes first. Being faster never makes up for lost tasks.

| Pairs | Tasks b lost minus tasks b won | Time and memory | Verdict |
|---|---|---|---|
| under 60 | any | any | `play_on`: no verdict yet |
| 60 or more | 3 or less | b's median time is at most two thirds of a's, and its memory stayed within 20.5 GiB without more swap | `make_b_the_default` |
| 60 or more | 3 or less | one of these is not so | `keep_a` |
| 60 or more | 4 to 6 | any | `play_on` |
| 60 or more | 7 or more | any | `keep_a` |

60 pairs are about 4 or 5 days. Do not stop early because a day looks good: with few pairs, luck decides. The summary also shows wins and losses for each kind of task. Read them before you switch: losses that are all in SQL or Terraform matter more than the sum says.

Whatever the verdict, the other setup stays useful: keep it installed as files and load it for the jobs it is better at.

To switch, stop the server and install the other one. Neither command downloads anything:

```bash
bash ~/qwen4-mac-local/scripts/setup-qwen4-local.sh --profile 36gb-tight --skip-download
bash ~/qwen4-mac-local/scripts/setup-qwen4-local.sh --profile glimmer --skip-download
```

## What to try, best first

One change at a time. Every line below is one comparison with its own summary. The gains are expectations, not measurements; that is what the runs are for. The memory limit is 20.5 GiB in all of them.

| # | Change | Expected gain | Memory risk |
|---|---|---|---|
| A | `36gb-tight` against `glimmer` | Large. This repo assumes that Qwen4 reads about 4 times as fast, and a model with experts also writes faster. But it can write more tokens for the same task, so look at `wall_s`, not at `write_tps`. Its accuracy on small jobs is the open question | Low: the same 20G cap |
| B | `thinkingcap` against `glimmer` | Large, for the same reason. It needs its own download | Low: the same 20G cap |
| C | `tight-low`, `tight-xhigh` | `low`: faster, may lose tasks. `xhigh`: may win tasks, and costs time. The installed level is `high` | None |
| D | `glimmer-disk-12g` | None in this test. In daily use an old conversation can open faster | None; up to 8 GiB more disk |
| E | `tight-budget-8k`, `tight-budget-12k`, `glimmer-budget-12k` | Cuts only the longest thinking, so the median hardly moves. Can cost accuracy | None |
| F | `glimmer-verify-all` | Unknown, likely small. It checks more draft tokens in each step | Low |
| G | `glimmer-kv-int8` | Small at best: a more exact cache may help the draft. The model was trained with the 4-bit one | Medium: a bigger cache, close to the limit. The stop line ends the run if it does not fit |
| H | `tight-sparse-kv`, `tight-spacing-4k` | None expected in short sessions | Low |

### A and B: another model

```bash
python3 -I -B ~/qwen4-mac-local/scripts/work-ab.py run --baseline glimmer --variant 36gb-tight
```

For `thinkingcap`, get the files first with `speed-check.py --only thinkingcap`, then use `--variant thinkingcap`.

### C: thinking level of `36gb-tight`

```bash
python3 -I -B ~/qwen4-mac-local/scripts/work-ab.py run --baseline 36gb-tight --variant tight-low
python3 -I -B ~/qwen4-mac-local/scripts/work-ab.py run --baseline 36gb-tight --variant tight-xhigh
```

`xhigh` needs longer answers, so this variant also raises `max_tokens` to 65,536. To keep it, install with `--profile-json` and a file with `{"max_tokens": 65536, "default_thinking_level": "xhigh"}`.

Every role of Glimmer stays at `xhigh`, also the side roles (`smol`, `tiny`, `commit`): below that it is not usable. The script refuses a Glimmer variant with a lower level.

### D: a bigger disk cache for Glimmer

```bash
python3 -I -B ~/qwen4-mac-local/scripts/work-ab.py run --baseline glimmer --variant glimmer-disk-12g
```

With more room on the disk, a conversation from an earlier day is more likely to open without reading all of it again. Each run here starts with an empty cache, so it cannot show that gain. It only shows that the change costs nothing in small jobs.

### E: a limit for thinking

```bash
python3 -I -B ~/qwen4-mac-local/scripts/work-ab.py run --baseline 36gb-tight --variant tight-budget-8k
python3 -I -B ~/qwen4-mac-local/scripts/work-ab.py run --baseline 36gb-tight --variant tight-budget-12k
python3 -I -B ~/qwen4-mac-local/scripts/work-ab.py run --baseline glimmer --variant glimmer-budget-12k
```

To keep a limit that proved good, start the installed server with it: `SPLASH_THINKING_TOKEN_BUDGET=8192 qwen4-splash-start`.

### Settings that this test cannot measure

The settings that make omp's window send a shorter request (`tools.intentTracing: false`, `personality: none`, `--no-title`) change nothing here. The harness uses `omp -p`, which leaves these things out already.

### F and G: Glimmer's draft and cache

```bash
python3 -I -B ~/qwen4-mac-local/scripts/work-ab.py run --baseline glimmer --variant glimmer-verify-all
python3 -I -B ~/qwen4-mac-local/scripts/work-ab.py run --baseline glimmer --variant glimmer-kv-int8
```

### H: only after all others

```bash
python3 -I -B ~/qwen4-mac-local/scripts/work-ab.py run --baseline 36gb-tight --variant tight-sparse-kv
python3 -I -B ~/qwen4-mac-local/scripts/work-ab.py run --baseline 36gb-tight --variant tight-spacing-4k
```

`--sparse-kv-memory` keeps parts of long conversations in memory, and `--cache-history-spacing` helps when you go back to an earlier turn. A short session does neither.

### Not worth a run

- `--sparse-kv-memory` with Glimmer: the flag is only for models with block-sparse attention, such as Qwen4.
- `--decode-gap` with Glimmer: it only matters when two requests run at once, and this setup runs one.
- `--disable-ane` with Glimmer: it turns off the Neural Engine, which Splash uses only when that is faster.
- `--verify-rows all` with `36gb-tight`: the setup streams its experts, and `auto` takes their cost into account.
- Two setups at once: 36 GB does not hold two.
