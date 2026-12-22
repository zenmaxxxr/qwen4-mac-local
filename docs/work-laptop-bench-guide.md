# 36 GB Work-Laptop Quick Bench & Report-Back Guide

Run **one clean 5-minute test round** on a 36 GB Apple Silicon Mac using your own coding assistant (e.g., Enterprise Claude), then copy ONLY the generic hardware numbers below back to your tuning machine.

**Privacy rule:** Never paste company code, repo names, file paths, emails, or logs into the report table. Only share the generic speed and memory numbers below.

---

## 1. Copy-Paste Prompt for Your Work-Laptop Coding Assistant

Paste this into Claude on your 36 GB Mac after installing:

> Help me run one clean, synthetic benchmark round on my local Qwen4-35B-A3B setup (`~/qwen4-mac-local`).
>
> Rules:
> - Do NOT touch or read any work repositories or company files. Use only synthetic prompts in `/tmp`.
> - Test our installed `36gb` profile first (and `36gb-tight` if free RAM feels tight with browser/IDE open).
> - Measure with realistic apps open:
>   1. Hardware baseline: chip, RAM GB, macOS version, free RAM before start.
>   2. Cold start boot time (seconds) and warm health check on `127.0.0.1`.
>   3. Single-stream (`c=1`) test at ~8K and ~32K synthetic prompt tokens: TTFT (s), decode tok/s, peak Metal / phys memory (GiB), swap delta (MB), thermal state.
>   4. If testing `36gb-tight` (`c=4`): repeat with 2 and 4 concurrent synthetic requests.
>   5. Optional 1-round safe tweak: if swap > 250 MB or memory pressure hits warn, test `--profile 36gb-tight` (20G cap + streamed experts) and compare.
> - Finish by printing ONLY the filled **Report-Back Table** below with zero paths, filenames, or work info.

---

## 2. Report-Back Table (What to Paste Back for Tuning)

| Field | Value |
| --- | --- |
| Chip / RAM / macOS | e.g. M3 Pro / 36 GB / macOS 15.x |
| Open apps during test | e.g. Chrome (20 tabs), IDE, Slack |
| Profile tested | `36gb` or `36gb-tight` |
| Splash version | e.g. `1.9.1` |
| Boot time (s) | |
| c=1 8K TTFT (s) / Decode (tok/s) | |
| c=1 32K TTFT (s) / Decode (tok/s) | |
| c=4 (if tested) TTFT (s) / Decode (tok/s) | |
| Peak memory (GiB) / Swap delta (MB) | |
| Memory pressure / Thermal state | e.g. nominal / normal |
| Max stable context tested | e.g. 64K / 128K / 256K |
| One-line verdict / bottleneck | e.g. smooth, or swapped at 64K |
