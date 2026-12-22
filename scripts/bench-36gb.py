#!/usr/bin/env python3
"""Standalone 36 GB / 48 GB local Qwen4-35B-A3B benchmark & synthetic coding eval.

Zero third-party dependencies (Python 3 stdlib only). Loopback-only (127.0.0.1).
Never reads any project/work files; runs strictly synthetic prompts and prints
a privacy-safe Markdown report table to paste back for profile tuning.

Usage:
  python3 scripts/bench-36gb.py --profile 36gb
  python3 scripts/bench-36gb.py --profile 36gb-tight --concurrency 4
  python3 scripts/bench-36gb.py --dry-run
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import platform
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any


SYNTHETIC_CODE_TASKS = [
    {
        "id": "parse_duration",
        "prompt": (
            "Write a single Python function `parse_duration(s: str) -> int` that parses "
            "compact durations like '1h30m', '45s', '2d1h', '90m' into total seconds. "
            "Support units d (86400), h (3600), m (60), s (1) in any order without duplicates. "
            "Raise ValueError on empty, negative, duplicate units, or invalid tokens. "
            "Output ONLY a ```python code block with the function."
        ),
        "test": """
assert parse_duration("45s") == 45
assert parse_duration("1h30m") == 5400
assert parse_duration("2d1h5s") == 2*86400 + 3600 + 5
for bad in ("", "0", "-5s", "1h1h", "10x", "1h 30m"):
    try:
        parse_duration(bad)
        raise AssertionError(f"should fail: {bad}")
    except ValueError:
        pass
""",
    },
    {
        "id": "merge_intervals",
        "prompt": (
            "Write a single Python function `merge_intervals(items: list[tuple[int, int]]) -> list[tuple[int, int]]` "
            "that merges overlapping or touching closed intervals (e.g. (1,3) and (3,5) -> (1,5)), "
            "handles unsorted input and empty lists, and raises ValueError if any start > end. "
            "Output ONLY a ```python code block with the function."
        ),
        "test": """
assert merge_intervals([]) == []
assert merge_intervals([(5, 7), (1, 3), (3, 5)]) == [(1, 7)]
assert merge_intervals([(1, 2), (4, 6), (5, 8)]) == [(1, 2), (4, 8)]
try:
    merge_intervals([(5, 2)])
    raise AssertionError("should raise ValueError")
except ValueError:
    pass
""",
    },
    {
        "id": "lru_ttl",
        "prompt": (
            "Write a single Python class `MiniLRU` with `__init__(self, cap: int)` and methods "
            "`put(self, key: str, val: object) -> None` and `get(self, key: str) -> object | None` "
            "using O(1) LRU eviction (updating an existing key refreshes recency and does not evict). "
            "Output ONLY a ```python code block with the class."
        ),
        "test": """
c = MiniLRU(2)
c.put("a", 1)
c.put("b", 2)
assert c.get("a") == 1
c.put("c", 3)
assert c.get("b") is None
assert c.get("a") == 1 and c.get("c") == 3
c.put("a", 10)
c.put("d", 4)
assert c.get("c") is None and c.get("a") == 10 and c.get("d") == 4
""",
    },
]


def _run_cmd(cmd: list[str], timeout: int = 5) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=timeout).strip()
    except Exception:
        return ""


def collect_hw_info() -> dict[str, str]:
    chip = _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.machine()
    mem_bytes_s = _run_cmd(["sysctl", "-n", "hw.memsize"])
    ram_gb = f"{int(mem_bytes_s) // (1024**3)} GB" if mem_bytes_s.isdigit() else "unknown"
    macos = _run_cmd(["sw_vers", "-productVersion"]) or platform.platform()
    splash_v = _run_cmd(["splash", "--version"]).splitlines()[0] if _run_cmd(["which", "splash"]) else "not in PATH"
    return {"chip": chip, "ram": ram_gb, "macos": f"macOS {macos}", "splash": splash_v}


def read_swap_mb() -> float:
    out = _run_cmd(["sysctl", "-n", "vm.swapusage"])
    m = re.search(r"used\s*=\s*([0-9.]+)([MG])", out)
    if not m:
        return 0.0
    val = float(m.group(1))
    return val * 1024.0 if m.group(2) == "G" else val


def read_thermal() -> str:
    out = _run_cmd(["pmset", "-g", "therm"])
    if not out:
        return "unknown"
    if "CPU_Speed_Limit" in out:
        m = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", out)
        if m and int(m.group(1)) < 100:
            return f"throttled ({m.group(1)}%)"
    return "nominal"


def read_splash_mem_gib() -> float | None:
    out = _run_cmd(["ps", "-axo", "rss,comm"])
    peak_kb = 0
    for line in out.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and parts[0].isdigit() and "splash" in parts[1].lower():
            peak_kb = max(peak_kb, int(parts[0]))
    return round(peak_kb / (1024 * 1024), 2) if peak_kb else None


def detect_endpoint(port: int | None) -> tuple[str, str]:
    ports = [port] if port else [18080, 4100, 8080]
    for p in ports:
        url = f"http://127.0.0.1:{p}/v1/models"
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
                models = data.get("data") or []
                mid = models[0]["id"] if models else "qwen4_35b"
                return f"http://127.0.0.1:{p}", mid
        except Exception:
            continue
    raise RuntimeError(
        "No local OpenAI-compatible server found on 127.0.0.1 (checked ports 18080, 4100, 8080). "
        "Start Splash first (e.g. ~/.local/bin/qwen4-splash-start) or pass --port <PORT>."
    )


def stream_request(base_url: str, model: str, user_text: str, max_tokens: int = 128, timeout: int = 300) -> dict[str, Any]:
    payload = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a concise coding assistant."},
            {"role": "user", "content": user_text},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    ttft = None
    content_parts: list[str] = []
    usage: dict[str, Any] = {}
    chunks = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                ev = json.loads(body)
            except Exception:
                continue
            if ev.get("usage"):
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or ""
                rsn = delta.get("reasoning_content") or ""
                if (txt or rsn) and ttft is None:
                    ttft = time.monotonic() - t0
                if txt:
                    content_parts.append(txt)
                chunks += 1
    total_s = time.monotonic() - t0
    ttft_s = ttft if ttft is not None else total_s
    comp_tok = int(usage.get("completion_tokens") or chunks or 1)
    gen_s = max(0.05, total_s - ttft_s)
    tps = round(comp_tok / gen_s, 1)
    return {
        "ttft_s": round(ttft_s, 2),
        "total_s": round(total_s, 2),
        "decode_tps": tps,
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": comp_tok,
        "content": "".join(content_parts),
    }


def make_synthetic_prompt(target_tokens: int, salt: str) -> str:
    # ~20 tokens per sentence
    n = max(20, target_tokens // 20)
    lines = [
        f"Record {i} ({salt}): deterministic synthetic benchmark payload measuring local KV cache and prefill speed."
        for i in range(n)
    ]
    return "\n".join(lines) + "\n\nSummarize in 10 words what these synthetic records measure."


def extract_python_block(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else text.strip()


def run_coding_evals(base_url: str, model: str) -> tuple[int, int, list[str]]:
    passed = 0
    details = []
    for task in SYNTHETIC_CODE_TASKS:
        res = stream_request(base_url, model, task["prompt"], max_tokens=1024, timeout=300)
        code = extract_python_block(res["content"])
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(code + "\n\n" + task["test"] + "\nprint('PASS')\n")
            tf_path = tf.name
        try:
            proc = subprocess.run([sys.executable, tf_path], capture_output=True, text=True, timeout=15)
            ok = proc.returncode == 0 and "PASS" in proc.stdout
        except Exception:
            ok = False
        finally:
            try:
                import os
                os.unlink(tf_path)
            except OSError:
                pass
        if ok:
            passed += 1
            details.append(f"{task['id']}:PASS")
        else:
            details.append(f"{task['id']}:FAIL")
    return passed, len(SYNTHETIC_CODE_TASKS), details


def main() -> int:
    ap = argparse.ArgumentParser(description="Standalone local Qwen4 benchmark & synthetic coding eval")
    ap.add_argument("--profile", default="36gb", help="Profile label (e.g. 36gb, 36gb-tight, 48gb)")
    ap.add_argument("--port", type=int, default=None, help="Local loopback port (default: auto-detect 18080/4100/8080)")
    ap.add_argument("--concurrency", type=int, default=1, help="Parallel lanes to also test (e.g. 2 or 4)")
    ap.add_argument("--skip-32k", action="store_true", help="Skip the 32K prompt test for a faster smoke run")
    ap.add_argument("--dry-run", action="store_true", help="Print plan and hardware detection without calling the model")
    args = ap.parse_args()

    hw = collect_hw_info()
    if args.dry_run:
        print(json.dumps({"dry_run": True, "profile": args.profile, "hw": hw, "tasks": [t["id"] for t in SYNTHETIC_CODE_TASKS]}, indent=2))
        return 0

    base_url, model = detect_endpoint(args.port)
    swap_before = read_swap_mb()
    print(f"Benchmarking {model} @ {base_url} (profile={args.profile})...", file=sys.stderr)

    # 1. Warmup + 8K single-stream
    r8 = stream_request(base_url, model, make_synthetic_prompt(8000, "8k-a"), max_tokens=128)
    # 2. 32K single-stream
    r32 = None if args.skip_32k else stream_request(base_url, model, make_synthetic_prompt(32000, "32k-a"), max_tokens=128)
    # 3. Optional concurrency test
    rc_summary = "not tested"
    if args.concurrency > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = [
                ex.submit(stream_request, base_url, model, make_synthetic_prompt(4000, f"c{args.concurrency}-{i}"), 128)
                for i in range(args.concurrency)
            ]
            cres = [f.result() for f in futs]
        med_ttft = round(sorted(x["ttft_s"] for x in cres)[len(cres) // 2], 2)
        agg_tps = round(sum(x["decode_tps"] for x in cres), 1)
        rc_summary = f"c={args.concurrency}: {med_ttft}s TTFT / {agg_tps} agg tok/s"

    # 4. 3 synthetic coding checks
    c_pass, c_total, c_details = run_coding_evals(base_url, model)

    swap_delta = round(max(0.0, read_swap_mb() - swap_before), 1)
    peak_rss = read_splash_mem_gib()
    thermal = read_thermal()

    print("\n### Safe Report-Back Table (Zero Work Data)\n")
    print("| Field | Value |")
    print("| --- | --- |")
    print(f"| Chip / RAM / macOS | {hw['chip']} / {hw['ram']} / {hw['macos']} |")
    print(f"| Profile tested | `{args.profile}` |")
    print(f"| Splash version | {hw['splash']} |")
    print(f"| c=1 8K ({r8['prompt_tokens']} tok) | {r8['ttft_s']}s TTFT / {r8['decode_tps']} tok/s |")
    if r32:
        print(f"| c=1 32K ({r32['prompt_tokens']} tok) | {r32['ttft_s']}s TTFT / {r32['decode_tps']} tok/s |")
    else:
        print("| c=1 32K | skipped |")
    print(f"| Concurrency | {rc_summary} |")
    print(f"| Synthetic coding eval | {c_pass}/{c_total} ({', '.join(c_details)}) |")
    print(f"| Splash RSS / Swap delta | {peak_rss if peak_rss is not None else 'n/a'} GiB / +{swap_delta} MB |")
    print(f"| Thermal state | {thermal} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
