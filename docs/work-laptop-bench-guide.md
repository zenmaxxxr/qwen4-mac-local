# 36 GB Work-Laptop Quick Bench & Report-Back Guide

No need to write custom benchmark scripts — this repo includes a zero-dependency standalone runner (`scripts/bench-36gb.py`) that measures speed, memory, swap, thermal state, and 3 synthetic coding checks, then prints a privacy-safe table.

**Privacy rule:** `scripts/bench-36gb.py` uses only loopback `127.0.0.1` and synthetic prompts — it never reads company repos, paths, or logs.

---

## 1. One-Command Run (or Tell Your Work Claude to Run It)

```bash
# Standard 36 GB test (c=1 at 8K & 32K + 3 synthetic coding evals)
python3 ~/qwen4-mac-local/scripts/bench-36gb.py --profile 36gb

# Low-RAM 36 GB tight mode with 4 parallel lanes
python3 ~/qwen4-mac-local/scripts/bench-36gb.py --profile 36gb-tight --concurrency 4
```

Or paste this into Enterprise Claude on your work laptop:

> Pull latest `~/qwen4-mac-local` and run `python3 ~/qwen4-mac-local/scripts/bench-36gb.py --profile 36gb`.
> If swap delta > 250 MB or memory feels tight with my normal apps open, also test `--profile 36gb-tight --concurrency 4`.
> Do NOT write custom benchmark scripts or touch any work repositories — just paste the printed Safe Report-Back Table so I can tune the base profile on my home Mac.
