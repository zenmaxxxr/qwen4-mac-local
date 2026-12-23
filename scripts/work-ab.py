#!/usr/bin/env python3
"""Compare two local model setups on the same small coding tasks, on one Mac, in at most 60 minutes.

Each run gives omp the same made-up tasks with setup a (the baseline) and then with setup b, or the
other way round: which one goes first changes every day, and so does the order of the tasks. Only a
task that both finished counts, as one pair. It prints one block of numbers and fixed words to copy.

  python3 -I -B scripts/work-ab.py run                      the usual setup against 36gb-tight
  python3 -I -B scripts/work-ab.py run --dry-run            the plan and every check; starts nothing
  python3 -I -B scripts/work-ab.py run --baseline 36gb-tight --variant tight-low
  python3 -I -B scripts/work-ab.py summarize [FILE ...]     add up several days, and the rule's verdict

It downloads nothing and changes no installed setup. It has its own port, folders and result files,
and it stops only the server it started. Python 3.9+, standard library.
"""

from __future__ import annotations

import argparse
import datetime
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import NamedTuple

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import candidate_check as cc  # noqa: E402
import work_ab_tasks as wt  # noqa: E402

sc = cc.sc  # speed-check.py: the memory checks and the server's start and stop

PORT = 18496
WORK = ".cache/qwen4-work-ab"  # deleted after each run, but for the lock
RESULTS = ".local/state/qwen4-work-ab"
CONFIG = HERE.parent / "profiles" / "work-ab-variants.json"
MAX_MINUTES = 60
MINUTES = {"full": 60, "quick": 25}
TASK_LIMIT_S = 600  # a task that takes longer is not solved
CHECK_LIMIT_S = 20  # for one run of the agent's code by a check
LEAST_TASK_S = 60  # with less time than this left no task is started
UNLOAD_S = 60  # kept free at the end, to stop the server
PRIME = "Reply with the single word ready. Use no tool."
BEGIN, END = "----- qwen4 work-ab v1 -----", "----- end -----"
SUM_BEGIN = "----- qwen4 work-ab summary v1 -----"

# --- the rule for the daily default ---
MIN_PAIRS = 60  # no verdict before
MAX_NET_LOST = 3  # tasks b may lose more than it wins, to become the default
SURE_NET_LOST = 7  # from here a stays
TIME_SHARE = 2 / 3  # b's median time may be at most this part of a's

# --- the setups ---
# name -> (setup of speed-check.py, its part of the time; a dense model needs about twice as long)
BASES = {"glimmer": ("glimmer", 2), "thinkingcap": ("thinkingcap", 1), "36gb-tight": ("qwen4", 1)}
LEVELS = ("low", "high", "xhigh")
ROLES = ("default", "smol", "tiny", "commit")
# Engine flags that a variant may change, with the form of the value. Nothing here can change the
# address, the port, the model, a folder, or raise the memory cap.
FLAGS = {
    "--thinking-token-budget": r"[1-9]\d{2,5}",
    "--kv-format": r"int8|bf16|nvfp4|q4_gs32_zpf16",
    "--state-format": r"fp32|bf16",
    "--cached-states": r"int8|exact",
    "--activations": r"auto|bf16",
    "--verify-rows": r"auto|all",
    "--decode-gap": r"[1-9]\d{0,3}|[12]\d{4}|30000",
    "--sparse-kv-memory": r"[1-9]\d{0,4}M|[1-9]G",
    "--max-cache-disk": r"[1-9]G|1[0-6]G",
    "--cache-history-spacing": r"[1-9]\d{0,2}K",
    "--strict-thinking": r"auto|on|off",
    "--ple-file-cache": r"on|off|auto",
    "--expert-file-cache": r"on|off",
    "--expert-memory": r"auto|[1-9]G|1\d?G",
    "--max-concurrent-requests": r"[1-4]",
    "--max-memory": rf"1\dG|{sc.MEMORY_CAP_GIB}G",
    "--disable-ane": "",
    "--recalibrate-ane": "",
}
# What an omp patch may set. Models, providers, roles and limits of requests stay as installed.
PATCH_KEYS = (
    "async compaction composer personality recap startup temperature title todo tools topK topP tui"
).split()


class Variant(NamedTuple):
    base: str
    flags: dict  # engine flag -> value, "" for a flag without one
    roles: dict  # omp role -> thinking level
    patch: str  # text of an omp settings file, or ""

    @property
    def label(self) -> str:
        """The setup in fixed words and numbers; the same settings always give the same label."""
        parts = [f"{k[2:]}:{v}" if v else k[2:] for k, v in self.flags.items()]
        parts += [f"{k}:{v}" for k, v in self.roles.items()]
        if self.patch:
            parts.append("omp:" + hashlib.sha256(self.patch.encode()).hexdigest()[:8])
        return "+".join([self.base, *sorted(parts)])

    @property
    def setup(self) -> str:
        return BASES[self.base][0]


def check_variant(v: Variant) -> Variant:
    """Refuses what could reach another server, another model or more memory, or is no real setting."""
    if v.base not in BASES:
        raise sc.Refused(f"a setup must be one of {', '.join(BASES)}, or a name of the config file.")
    for flag, value in v.flags.items():
        if flag not in FLAGS:
            raise sc.Refused(f"an engine flag that is not allowed here. Allowed: {' '.join(FLAGS)}")
        if not re.fullmatch(FLAGS[flag], value):
            raise sc.Refused(f"{flag} has a value that is not allowed.")
    if v.flags.get("--kv-format") == "nvfp4" and v.base == "glimmer":
        raise sc.Refused("--kv-format nvfp4 is for Qwen4 only.")
    if v.flags.get("--kv-format") == "q4_gs32_zpf16" and v.base != "glimmer":
        raise sc.Refused("--kv-format q4_gs32_zpf16 is for Glimmer only.")
    for role, level in v.roles.items():
        if role not in ROLES or level not in LEVELS:
            raise sc.Refused(f"a role level is ROLE=LEVEL, with {', '.join(ROLES)} and {', '.join(LEVELS)}.")
    if v.base == "glimmer" and set(v.roles.values()) - {"xhigh"}:
        raise sc.Refused("every role of Glimmer stays at xhigh: below that it is not usable.")
    keys = patch_keys(v.patch)
    if bad := [k for k in keys if k not in PATCH_KEYS]:
        raise sc.Refused(f"the omp patch sets {len(bad)} things that it may not. Allowed: {' '.join(PATCH_KEYS)}")
    return v


def patch_keys(text: str) -> list[str]:
    """The top keys of a settings file: a JSON object, or YAML in its plain block form."""
    with suppress(ValueError):
        data = json.loads(text or "{}")
        return list(data) if isinstance(data, dict) else ["not an object"]
    tops = [x for x in text.splitlines() if x.strip() and x[0] not in " #"]
    found = [re.match(r"([A-Za-z]\w*):(\s|$)", x) for x in tops]
    return [m[1] if m else "not a plain key" for m in found]


def from_config(path: Path) -> dict[str, Variant]:
    """The variants of a config file: {"variants": {name: {"base", "splash", "roles", "omp"}}}."""
    try:
        rows = json.loads(path.read_text())["variants"].items()
        out = {}
        for name, row in rows:
            if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,40}", name) or name in BASES:
                raise ValueError
            if set(row) - {"base", "splash", "roles", "omp"}:
                raise ValueError
            flags = {k: str(v) for k, v in row.get("splash", {}).items()}
            omp = json.dumps(row["omp"], sort_keys=True) if row.get("omp") else ""
            out[name] = Variant(row["base"], flags, dict(row.get("roles", {})), omp)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise sc.Refused(
            'the config file cannot be used. It is JSON: {"variants": {"my-name": {"base": "glimmer", '
            '"splash": {"--flag": "value"}, "roles": {"commit": "low"}, "omp": {}}}}'
        ) from None
    return out


def pick(name: str, path: Path) -> Variant:
    if name in BASES:
        return Variant(name, {}, {}, "")
    known = from_config(path)
    if name not in known:
        raise sc.Refused(f"no such setup. There are: {', '.join([*BASES, *known])}")
    return known[name]


def split_pair(text: str) -> tuple[str, str]:
    key, _, value = text.partition("=")
    return key, value


def variants(args: argparse.Namespace) -> dict[str, Variant]:
    """a and b. The options of the command line change b only."""
    a, b = pick(args.baseline, args.config), pick(args.variant, args.config)
    flags = {**b.flags, **dict(map(split_pair, args.extra_splash_flag))}
    if args.thinking_budget is not None:
        flags["--thinking-token-budget"] = str(args.thinking_budget)
    patch = b.patch
    if args.omp_overlay_patch:
        try:
            patch = args.omp_overlay_patch.read_text()
        except (OSError, ValueError):
            raise sc.Refused("the omp patch file cannot be read.") from None
    b = Variant(b.base, flags, {**b.roles, **dict(map(split_pair, args.role_level))}, patch)
    found = {"a": check_variant(a), "b": check_variant(b)}
    if a == b:
        raise sc.Refused("both setups are the same. Change one thing in --variant.")
    return found


# --- what is run on which day ---
def first_side(day: int) -> str:
    return "ab"[day % 2]


def task_order(day: int, subset: str, only: list[str] | None = None) -> list[str]:
    """All tasks, starting at another one each day; quick takes one of each kind, another one each day."""
    names = [t.id for t in wt.ALL]
    if subset == "quick":
        kinds = [[t.id for t in wt.ALL if t.kind == k] for k in wt.KINDS]
        names = [ids[day % len(ids)] for ids in kinds]
    start = day * 7 % len(names)
    names = names[start:] + names[:start]
    return [n for n in names if n in only] if only else names


# --- folders ---
def work_root() -> Path:
    return sc.home() / WORK


def model_folder(setup: str, given: Path | None) -> Path:
    """Where the files of a setup are: the folder given, that of the installed setup, or the usual one."""
    usual = sc.home() / ("local-llm-lab/models" if setup == "qwen4" else sc.FOLDER)
    if given:
        return Path(os.path.abspath(given.expanduser()))
    installed = sc.installed()[1]
    return installed if not missing(setup, installed) else usual


def missing(setup: str, folder: Path) -> bool:
    """True when a model file is not there or has the wrong size."""
    if setup == "qwen4":
        parts = [folder / sc.SETUPS[setup][k] / "config.json" for k in ("model", "draft")]
        return not all(p.is_file() for p in parts)
    rows = sc.files_of([setup])
    return any(sc.size_of(sc.place(folder, r)) != r["size"] for r in rows)


@contextmanager
def locked(root: Path):
    """One run at a time. Everything in the work folder goes at the end, but for the lock."""
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    with open(root / "lock", "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise sc.Refused("another run of this script is going on.") from None
        clean(root)
        try:
            yield
        finally:
            if not sc.Engine.stuck:  # its record says which server is left
                clean(root)


def clean(root: Path) -> None:
    for name in ("run", "side-a", "side-b", "tasks"):
        shutil.rmtree(root / name, ignore_errors=True)


# --- the sandbox of macOS: for omp with all its commands, and for the checks ---
def sandbox(writable: list[Path], port: int | None) -> list[str]:
    """A command in front of another one. It may write only in `writable`, reach nothing but our own
    model server, end only its own processes, and not read this repo, which has the hidden checks."""
    quoted = lambda p: json.dumps(str(p.resolve()), ensure_ascii=False)  # noqa: E731
    folders = " ".join(f"(subpath {quoted(p)})" for p in writable)
    rules = [
        "(version 1)(allow default)",
        f'(deny file-write*)(allow file-write* {folders} (subpath "/dev"))',
        "(deny network*)",
        f'(allow network* (remote ip "localhost:{port}"))' if port else "",
        "(deny signal)(allow signal (target same-sandbox))",
        f"(deny file-read* (subpath {quoted(HERE.parent)}))",
    ]
    return ["/usr/bin/sandbox-exec", "-p", "".join(rules)]


def sandbox_works(folder: Path) -> bool:
    try:
        cmd = [*sandbox([folder], PORT), "/usr/bin/true"]
        return subprocess.run(cmd, capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


class Box:
    """Runs the code of the agent for a check: in the sandbox, without a network, with a time limit."""

    def __init__(self, root: Path) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="check-", dir=root))
        self.late = 0

    def folder(self) -> Path:
        return Path(tempfile.mkdtemp(dir=self.root))

    def run(self, cmd: list[str], cwd: Path, text: str = "") -> subprocess.CompletedProcess | None:
        if self.late > 1:  # code that hangs costs seconds, not minutes
            return None
        env = {
            "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
            "HOME": str(self.root),
            "TMPDIR": str(self.root),
            "LANG": "en_US.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        with tempfile.TemporaryFile(dir=self.root) as out, tempfile.TemporaryFile(dir=self.root) as given:
            given.write(text.encode())
            given.seek(0)
            try:
                job = subprocess.Popen(
                    [*sandbox([self.root], None), *cmd],
                    cwd=cwd, env=env, stdin=given, stdout=out,
                    stderr=subprocess.DEVNULL, start_new_session=True,
                )  # fmt: skip
            except OSError:
                return None
            try:
                code = job.wait(CHECK_LIMIT_S)
            except subprocess.TimeoutExpired:
                self.late += 1
                return None
            finally:
                end_group(job)
            out.seek(0)
            text = out.read(wt.MAX_ANSWER).decode("utf-8", "replace")
            return subprocess.CompletedProcess(cmd, code, text)


def end_group(job: subprocess.Popen) -> None:
    """Ends our own child and what it left in its process group."""
    with suppress(OSError):
        os.killpg(job.pid, signal.SIGKILL)
    job.wait()


# --- omp, set up as the installer does it, in a HOME of its own ---
def tool_env(home: Path) -> dict[str, str]:
    keep = {k: v for k, v in cc.tool_env().items() if not k.upper().startswith("XDG_")}
    tmp = home / "tmp"
    return {**keep, "HOME": str(home), "TMPDIR": str(tmp), "PYTHONDONTWRITEBYTECODE": "1",
            "BUN_RUNTIME_TRANSPILER_CACHE_PATH": str(tmp / "bun")}  # fmt: skip


def install_omp_files(v: Variant, home: Path, models: Path) -> dict[str, str]:
    """The real installer writes the omp files into `home`; then the changes of the variant.
    Gives the thinking level of each role."""
    (home / "tmp").mkdir(parents=True, mode=0o700)
    cmd = ["/bin/bash", str(HERE / "setup-qwen4-local.sh"), "--profile", v.base]
    cmd.append("--skip-download")
    if v.base != "36gb-tight":  # that one needs no model to write these files, and would hash all of it
        cmd += ["--model-dir", str(models)]
    if v.base == "36gb-tight" and "xhigh" in v.roles.values():
        # Without this the installer allows no xhigh: it needs longer answers.
        config = home / "profile.json"
        config.write_text(json.dumps({"max_tokens": 65536, "default_thinking_level": "high"}))
        cmd += ["--profile-json", str(config)]
    res = subprocess.run(
        cmd, env=tool_env(home), stdin=subprocess.DEVNULL, capture_output=True,
        text=True, errors="replace", start_new_session=True,
    )  # fmt: skip
    if res.returncode:
        said = (res.stdout + res.stderr).replace(str(sc.home().resolve()), "~").replace(str(sc.home()), "~")
        why = re.findall(r"^\[ERROR\] (.*)$", said, re.M)
        raise sc.Refused(f"the omp files of {v.base} could not be made. {' '.join(why[-2:])}")
    folder, launcher = home / ".config/qwen4-splash/omp", home / ".local/bin/omp-qwen4"
    overlay = folder / "local.yml"
    text = set_levels(overlay.read_text(), v.roles)
    overlay.write_text(text)
    if v.patch:
        (folder / "work-ab.yml").write_text(v.patch)
        line = 'OMP_ARGS+=(--model "${MODEL}")\n'
        script = launcher.read_text()
        if script.count(line) != 1:
            raise sc.Refused("the omp launcher has changed, so the patch cannot be added.")
        added = 'OMP_ARGS+=(--config "${QWEN4_OMP_DIR}/work-ab.yml")\n'
        launcher.write_text(script.replace(line, added + line))
    return {role: level_of(text, role) for role in ROLES}


def level_of(text: str, role: str) -> str:
    m = re.search(rf"^  {role}: \S+:(low|high|xhigh)$", text, re.M)
    if not m:
        raise sc.Refused("the omp settings have changed, so the thinking levels cannot be read.")
    return m[1]


def set_levels(text: str, roles: dict) -> str:
    """The levels in local.yml. default is also that of the task role and of sub-agents."""
    for role, level in roles.items():
        level_of(text, role)
        names = "default|task" if role == "default" else role
        text = re.sub(rf"^(  (?:{names}): \S+:)\w+$", rf"\g<1>{level}", text, flags=re.M)
        if role == "default":
            text = re.sub(r"^(    task: \S+:)\w+$", rf"\g<1>{level}", text, flags=re.M)
            text = re.sub(r"^(defaultThinkingLevel|  maxEffort): \w+$", rf"\1: {level}", text, flags=re.M)
    return text


# --- the model server ---
def engine_command(v: Variant, models: Path, root: Path, port: int) -> list[str]:
    """The arguments of speed-check.py for this setup, with our folders and the flags of the variant."""
    # For qwen4 it takes the folder of the models, for the others the one above files/.
    argv = sc.command(v.setup, models, models, port)
    argv[argv.index("--cache-dir") + 1] = str(root / "run" / "cache")
    for flag, value in v.flags.items():
        if not value:
            argv.append(flag)
        elif flag in argv:
            argv[argv.index(flag) + 1] = value
        else:
            argv += [flag, value]
    return argv


class Server(sc.Engine):
    """One server of ours. The checks of memory, swap and pressure are those of speed-check.py."""

    def __init__(self, v: Variant, models: Path, root: Path, port: int) -> None:
        self.grown = 0.0  # MB of swap, the most that was seen
        run_dir = root / "run"
        shutil.rmtree(run_dir, ignore_errors=True)
        for d in ("home", "cache"):
            (run_dir / d).mkdir(parents=True, mode=0o700)
        env = {
            "HOME": str(run_dir / "home"),
            "PATH": "/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin",
            "LANG": "en_US.UTF-8",
            "HF_HUB_OFFLINE": "1",
            "NO_PROXY": "127.0.0.1,localhost",
            "no_proxy": "127.0.0.1,localhost",
        }
        cmd = [str(sc.find("splash")), *engine_command(v, models, root, port)]
        self.launch(sc.SETUPS[v.setup], port, run_dir, cmd, env, Path(os.devnull))

    def check(self) -> None:
        try:
            super().check()
        finally:
            self.grown = max(self.grown, self.swap[1] - self.swap0)


class Halt(sc.Stopped):
    """Ends the whole run, not only one model: what the user has open comes first."""


@contextmanager
def loaded(side: dict, args: argparse.Namespace, root: Path, limit: float):
    """A fresh server for one side, always stopped at the end. Its numbers go into side."""
    if sc.Engine.stuck:
        raise Halt("the model server before did not end")
    total, end = sc.memory_bytes(), time.monotonic() + sc.SETTLE_S
    while (free := sc.free_memory(total) / sc.GIB) < sc.FREE_MEMORY_GIB or sc.swap_and_pressure()[1] != 1:
        if time.monotonic() > end:
            raise Halt(f"free memory is {free:.1f} GiB or memory pressure is not normal", "pressure")
        time.sleep(sc.POLL_S)
    if sc.splash_running() or sc.port_answers(args.port):
        raise Halt("another Splash server was started")
    sc.say(f"{side['label']}: loading")
    server = Server(side["variant"], side["models"], root, args.port)
    try:
        server.watch(server.wait_ready, min(sc.LOAD_LIMIT_S, limit))
        side["load_s"] = server.load_s
        yield server
    finally:
        side["peak"] = server.peak["footprint"]
        side["swap"] = server.grown
        server.stop()


# --- one task ---
def descendants(pid: int) -> dict[int, str]:
    """pid -> start time of every process under this one."""
    table, todo, found = sc.processes(), [pid], {}
    while todo:
        parent = todo.pop()
        for p, (above, start) in table.items():
            if above == parent and p not in found:
                found[p] = start
                todo.append(p)
    return found


def ask_omp(server: Server, side: dict, folder: Path, prompt: str, level: str, limit: float) -> dict:
    """One prompt through the launcher, as omp-qwen4 -p. Gives the time and omp's own numbers."""
    home, log = side["home"], side["home"] / "tmp" / "events.jsonl"
    cmd = [str(home / ".local/bin/omp-qwen4"), "-p", "--mode", "json", "--no-session"]
    cmd += ["--auto-approve", "--thinking", level, "--no-title", "--only-mcp", "none"]
    # Nothing of the folders above may change the request.
    cmd += ["--no-context-files", "--no-rules", "--no-skills", "--no-lsp", prompt]
    env = {**tool_env(home), "SPLASH_URL": f"http://127.0.0.1:{server.port}"}
    job, late, t0 = None, False, time.monotonic()
    seen: dict[int, str] = {}

    def work() -> bool:
        try:
            job.wait(limit)
            return False
        except subprocess.TimeoutExpired:
            return True

    try:
        with sc.SIGNALS.hold(), open(log, "wb") as out:
            job = subprocess.Popen(
                [*sandbox([home, folder], server.port), *cmd],
                cwd=folder, env=env, stdin=subprocess.DEVNULL, stdout=out,
                stderr=subprocess.DEVNULL, start_new_session=True,
            )  # fmt: skip
        late = server.watch(work, limit + 60)
    finally:
        took = time.monotonic() - t0
        if job:
            seen = descendants(job.pid)  # also those in a group of their own
            end_group(job)
            table = sc.processes()
            for pid, start in seen.items():
                if table.get(pid, (0, ""))[1] == start:
                    with suppress(OSError):
                        os.kill(pid, signal.SIGKILL)
    return {"wall": took, "late": late, "failed": bool(job.returncode), "requests": requests_of(log)}


def requests_of(log: Path) -> list[dict]:
    """Of each answer of the model: tokens and times, from omp's own messages."""
    out = []
    with open(log, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.startswith('{"type":"message_end"'):
                continue
            with suppress(ValueError, KeyError, TypeError):
                m = json.loads(line)["message"]
                if m["role"] != "assistant" or not m["usage"]["output"]:
                    continue
                out.append(
                    {
                        "read": m["usage"]["input"],  # without what came from the cache
                        "written": m["usage"]["output"],
                        "ttft": m["ttft"] / 1000,
                        "write_s": (m["duration"] - m["ttft"]) / 1000,
                    }
                )
    return out


def run_task(server: Server, side: dict, task: wt.Task, root: Path, limit: float) -> dict:
    """The agent works in an empty folder with the files of the task; the checks come after it."""
    with tempfile.TemporaryDirectory(prefix="task-", dir=root / "tasks") as tmp:
        folder = Path(tmp)
        for name, text in task.files.items():
            (folder / name).write_text(text)
        res = ask_omp(server, side, folder, task.prompt, side["levels"][task.role], limit)
        checks = [False] * task.checks
        if not res["late"]:
            box = Box(root / "tasks")
            checks = server.watch(lambda: wt.grade(task, folder, box), 600)
            shutil.rmtree(box.root, ignore_errors=True)
    return {**res, "right": sum(checks), "checks": task.checks, "pass": all(checks)}


def run_side(side: dict, names: list[str], args: argparse.Namespace, root: Path, end: float) -> None:
    """As many of these tasks as fit before `end`. One that the end cuts off does not count."""
    left = lambda: end - time.monotonic()  # noqa: E731
    with loaded(side, args, root, left()) as server:
        sc.warm_up(server, sc.new_row(side["label"]), {})
        # Not measured: afterwards omp's own long prompt is in the cache, as it is all day.
        with tempfile.TemporaryDirectory(prefix="task-", dir=root / "tasks") as tmp:
            first = ask_omp(server, side, Path(tmp), PRIME, side["levels"]["default"], max(1, min(TASK_LIMIT_S, left())))
        if left() > LEAST_TASK_S and (first["late"] or not first["requests"]):
            raise Halt("omp got no answer to its first prompt")
        for i, name in enumerate(names, 1):
            limit = min(TASK_LIMIT_S, left())
            if limit < LEAST_TASK_S:
                return
            if not args.skip_power_check and not sc.on_power():
                raise Halt("not on mains power any more", "power")
            res = run_task(server, side, wt.TASKS[name], root, limit)
            if res["late"] and limit < TASK_LIMIT_S:
                return
            side["done"][name] = res
            word = "right" if res["pass"] else "too slow" if res["late"] else "not right"
            sc.say(f"{side['label']}: {i} of {len(names)}, {name}, {res['wall']:.0f} s, {word}")


def run_pairs(run: dict, args: argparse.Namespace, root: Path, t0: float) -> None:
    """The first side gets its part of the time; the other one then does the same tasks."""
    sides, order = run["sides"], [run["first"], "ba"["ab".index(run["first"])]]
    end = t0 + 60 * args.minutes - UNLOAD_S
    parts = {k: BASES[s["variant"].base][1] for k, s in sides.items()}
    share = parts[order[0]] / sum(parts.values())
    names = run["tasks"]
    for k, until in zip(order, (t0 + (end - t0) * share, end)):
        if not names:  # no pair can come of it
            return
        try:
            run_side(sides[k], names, args, root, until)
        except sc.Stopped as e:
            if e.word == "other" and time.monotonic() > until - LEAST_TASK_S:
                sc.say(f"{sides[k]['label']}: the time is over")
                continue
            sides[k]["stop"] = e.word if e.word != "other" else "engine"
            sc.say(f"{sides[k]['label']}: stopped, {e}. The run ends here.")
            return
        except sc.Interrupted:
            sides[k]["stop"] = "interrupted"
            raise
        names = [n for n in names if n in sides[k]["done"]]


# --- the block ---
def num(value: float | None, digits: int = 1) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def middle(values: list) -> float | None:
    return statistics.median(values) if values else None


def p95(values: list) -> float | None:
    return sorted(values)[math.ceil(0.95 * len(values)) - 1] if values else None


def numbers_of(results: list[dict]) -> dict:
    """What one task or all tasks of one side say about speed."""
    rows = [r for res in results for r in res["requests"]]
    # A read of a few tokens is all start-up time and says nothing about speed.
    reads = [r["read"] / r["ttft"] for r in rows if r["read"] >= 500 and r["ttft"] > 0]
    writes = [(r["written"] - 1) / r["write_s"] for r in rows if r["written"] > 1 and r["write_s"] > 0]
    return {
        "ttft": [r["ttft"] for r in rows],
        "read_tps": middle(reads),
        "write_tps": middle(writes),
        "written": sum(r["written"] for r in rows),
    }


def pairs_of(run: dict) -> list[str]:
    a, b = (run["sides"][k]["done"] for k in "ab")
    return [n for n in run["tasks"] if n in a and n in b]


def block(run: dict) -> str:
    """Numbers and fixed words only: no path, no name of a person or a Mac, no time of day, no text of
    a model. summarize reads it back, so a change of its form needs a new version number."""
    f, pairs = run["facts"], pairs_of(run)
    out = [
        BEGIN,
        sc.line(
            day=run["day"], task_set=wt.TASK_SET, chip=f["chip"].replace(" ", "-"), memory_gb=f["memory_gb"],
            macos=f["macos"], splash=f["engine"], omp=f["omp"], first=run["first"],
            pairs=len(pairs), minutes=num(run["minutes"], 0),
        ),
    ]  # fmt: skip
    for k, s in run["sides"].items():
        done = [s["done"][n] for n in pairs]
        n = numbers_of(done)
        out.append(
            sc.line(
                side=k, setup=s["label"], stop=s["stop"],
                passed=f"{sum(d['pass'] for d in done)}/{len(done)}",
                checks=f"{sum(d['right'] for d in done)}/{sum(d['checks'] for d in done)}",
                wall_s=num(middle([d["wall"] for d in done])), wall_sum_s=num(sum(d["wall"] for d in done), 0),
                ttft_s=num(middle(n["ttft"]), 2), ttft_p95_s=num(p95(n["ttft"]), 2),
                read_tps=num(n["read_tps"]), write_tps=num(n["write_tps"]), written=n["written"],
                load_s=num(s.get("load_s"), 0), peak_gib=num(s["peak"] / sc.GIB if s["peak"] else None, 2),
                swap_mb=num(s["swap"], 0),
            )
        )  # fmt: skip
    for name in pairs:
        cells = {}
        for k, s in run["sides"].items():
            d = s["done"][name]
            n = numbers_of([d])
            cells[k] = ",".join(
                [str(int(d["pass"])), f"{d['right']}/{d['checks']}", num(d["wall"]), num(middle(n["ttft"]), 2),
                 num(n["read_tps"]), num(n["write_tps"]), str(n["written"])]
            )  # fmt: skip
        out.append(sc.line(task=name, **cells))
    return "\n".join([*out, "# task cells: passed,checks,wall_s,ttft_s,read_tps,write_tps,written", END])


def save(run: dict, text: str) -> None:
    """One file per run, in our own folder. An older one is never replaced."""
    folder = sc.home() / RESULTS
    try:
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        for i in range(1, 100):
            with suppress(FileExistsError), open(folder / f"day-{run['day']}-{i}.txt", "x") as f:
                f.write(text + "\n")
                sc.say(f"Saved in {sc.shown(folder)} as day-{run['day']}-{i}.txt")
                return
    except OSError:
        sc.say("The result file could not be written; copy the block.")


# --- summarize ---
def read_blocks(texts: list[str]) -> list[dict]:
    """The blocks in some texts, each once, also when it was pasted twice."""
    found: dict[str, dict] = {}
    for text in texts:
        for body in re.findall(rf"^{BEGIN}\n(.*?)^{END}$", text.replace("\r\n", "\n"), re.M | re.S):
            rows = [dict(w.split("=", 1) for w in x.split() if "=" in w) for x in body.splitlines() if x[:1] != "#"]
            try:
                head, sides = rows[0], {r["side"]: r for r in rows if "side" in r}
                tasks = [
                    {"task": r["task"], **{k: (int(r[k].split(",")[0]), float(r[k].split(",")[2])) for k in "ab"}}
                    for r in rows if "task" in r
                ]  # fmt: skip
                key = (head["task_set"], sides["a"]["setup"], sides["b"]["setup"])
                if len(tasks) != int(head["pairs"]) or any(t[k][0] not in (0, 1) for t in tasks for k in "ab"):
                    raise ValueError
                peaks = {k: 0.0 if sides[k]["peak_gib"] == "-" else float(sides[k]["peak_gib"]) for k in "ab"}
                swaps = {k: float(sides[k]["swap_mb"]) for k in "ab"}
                stops = {k: sides[k]["stop"] for k in "ab"}
                day = int(head["day"])
            except (KeyError, ValueError, IndexError):
                raise sc.Refused("a block is not complete or was changed. Copy it again, from BEGIN to end.") from None
            found[body] = {"day": day, "key": key, "tasks": tasks, "peak": peaks, "swap": swaps, "stop": stops}
    return list(found.values())


def verdict(pairs: int, net_lost: int, time_ok: bool, memory_ok: bool) -> str:
    """The rule. Accuracy comes first: being fast does not make up for lost tasks."""
    if pairs < MIN_PAIRS or MAX_NET_LOST < net_lost < SURE_NET_LOST:
        return "play_on"
    if net_lost <= MAX_NET_LOST and time_ok and memory_ok:
        return "make_b_the_default"
    return "keep_a"


def summary(blocks: list[dict]) -> str:
    """One block for one comparison: same tasks, same two setups."""
    tasks = [t for b in blocks for t in b["tasks"]]
    score = lambda rows: [sum((t["a"][0], t["b"][0]) == x for t in rows) for x in ((0, 1), (1, 0), (1, 1), (0, 0))]  # noqa: E731
    won, lost, both, none = score(tasks)
    walls = {k: middle([t[k][1] for t in tasks]) for k in "ab"}
    share = walls["b"] / walls["a"] if tasks and walls["a"] else None
    peak, swap = max(b["peak"]["b"] for b in blocks), max(b["swap"]["b"] for b in blocks)
    stops = {k: sum(b["stop"][k] in sc.NO_FIT for b in blocks) for k in "ab"}
    time_ok = share is not None and share <= TIME_SHARE
    memory_ok = 0 < peak <= sc.MEMORY_LIMIT_GIB and swap <= 0 and not stops["b"]
    task_set, a, b = blocks[0]["key"]
    yes = lambda ok: "yes" if ok else "no"  # noqa: E731
    out = [
        SUM_BEGIN,
        sc.line(a=a, b=b, task_set=task_set, days=len({x["day"] for x in blocks}), runs=len(blocks), pairs=len(tasks)),
        sc.line(b_won=won, b_lost=lost, both_passed=both, both_failed=none, net_lost=lost - won),
        sc.line(a_wall_s=num(walls["a"]), b_wall_s=num(walls["b"]), time_share=num(share, 2)),
        sc.line(b_peak_gib=num(peak, 2), b_swap_mb=num(swap, 0), a_memory_stops=stops["a"], b_memory_stops=stops["b"]),
    ]
    for kind in wt.KINDS:
        rows = [t for t in tasks if t["task"] in wt.TASKS and wt.TASKS[t["task"]].kind == kind]
        if rows:
            w, l, *_ = score(rows)
            out.append(sc.line(kind=kind, pairs=len(rows), b_won=w, b_lost=l))
    out += [
        sc.line(
            rule_pairs=yes(len(tasks) >= MIN_PAIRS), rule_accuracy=yes(lost - won <= MAX_NET_LOST),
            rule_time=yes(time_ok), rule_memory=yes(memory_ok),
        ),
        sc.line(verdict=verdict(len(tasks), lost - won, time_ok, memory_ok)),
        END,
    ]  # fmt: skip
    return "\n".join(out)


def summarize(args: argparse.Namespace) -> int:
    files = args.files or sorted((sc.home() / RESULTS).glob("day-*.txt"))
    try:
        blocks = read_blocks([p.read_text(errors="replace") for p in files])
    except OSError:
        raise sc.Refused("a file cannot be read.") from None
    if not blocks:
        raise sc.Refused("there is no result to add up.")
    groups: dict[tuple, list] = {}
    for b in blocks:
        groups.setdefault(b["key"], []).append(b)
    print("\n".join(map(summary, groups.values())))
    return 0


# --- the checks before a run ---
def preflight(args: argparse.Namespace, sides: dict, root: Path) -> tuple[dict, list[str]]:
    """What the block says about the Mac, and one line per problem. Changes nothing."""
    bad: list[str] = []
    macos = re.match(r"\d+(\.\d+)*", sc.run("sw_vers", "-productVersion").strip())
    omp = re.search(r"\d+\.\d+\.\d+", sc.run("omp", "--version"))
    facts = {
        "chip": sc.chip_name() or "unknown",
        "memory_gb": round(sc.memory_bytes() / sc.GIB),
        "macos": macos[0] if macos else "unknown",
        "engine": sc.splash_version() or "unknown",
        "omp": omp[0] if omp else "unknown",
    }
    if facts["memory_gb"] < sc.MIN_MEMORY_GB:
        bad.append(f"this Mac has {facts['memory_gb']} GB of memory; {sc.MIN_MEMORY_GB} GB or more is needed.")
    if facts["engine"] != sc.ENGINE_VERSION and not args.other_version:
        bad.append(f"Splash {sc.ENGINE_VERSION} is needed, found {facts['engine']}. To run anyway: --other-version")
    if not omp:
        bad.append("omp was not found.")
    if not args.skip_power_check and (not sc.on_power() or sc.low_power_mode()):
        bad.append("not on mains power, or Low Power Mode is on (on a desktop Mac: --skip-power-check).")
    for s in {s["variant"].base: s for s in sides.values()}.values():
        base = s["variant"].base
        if missing(s["variant"].setup, s["models"]):
            how = (
                "name its folder with --qwen4-dir"
                if base == "36gb-tight"
                else f"get them with speed-check.py --only {base}, or name the folder with --candidate-dir"
            )
            bad.append(f"the model files of {base} are not there or not complete: {how}.")
        elif base != "36gb-tight" and sc.in_use(s["models"]):
            bad.append("a speed check or an install is using the model files now.")
    port = sc.installed()[0]
    if args.port == port:
        bad.append(f"port {port} belongs to the installed server. Choose another one with --port.")
    if pid := sc.left_over(root):
        bad.append(f"a model server of an earlier run still runs. Stop it with: kill {pid}")
    elif sc.installed_runs(port):
        bad.append("the installed server is running. Stop it first with qwen4-splash-stop")
    elif sc.splash_running():
        bad.append("another Splash server is running. Stop it where you started it.")
    elif sc.port_answers(args.port):
        bad.append(f"port {args.port} is in use. Choose another one with --port.")
    if not sandbox_works(sc.home()):
        bad.append("sandbox-exec of macOS does not work here, and omp is not run without it.")
    need = max(disk_need(s["variant"]) for s in sides.values())
    if (free := sc.disk_free(root) / sc.GIB) < need:
        bad.append(f"free disk is {free:.1f} GiB; {need} GiB is needed.")
    if sc.swap_and_pressure()[1] != 1:
        bad.append("memory pressure is not normal. Close some apps.")
    if not bad and (free := sc.free_memory(sc.memory_bytes()) / sc.GIB) < sc.FREE_MEMORY_GIB:
        bad.append(f"free memory is {free:.1f} GiB; {sc.FREE_MEMORY_GIB} GiB is needed. Close some apps.")
    return facts, bad


def disk_need(v: Variant) -> int:
    """GiB: what sc.spare_gib asks for the setup, and more when the variant has a bigger cache."""
    usual = sc.SETUPS[v.setup]["cache_gib"]
    cache = int(v.flags.get("--max-cache-disk", f"{usual}G")[:-1])
    return sc.spare_gib([v.setup]) + max(0, cache - usual)


def show_plan(run: dict, args: argparse.Namespace, root: Path) -> None:
    for k, s in run["sides"].items():
        argv = engine_command(s["variant"], s["models"], root, args.port)
        words = [sc.shown(Path(a)) if a.startswith("/") else a for a in argv]
        print(f"Side {k}: {s['label']}\n  splash {' '.join(words)}")
    print(f"First today: side {run['first']}. At most {args.minutes} minutes, {len(run['tasks'])} tasks:")
    for name in run["tasks"]:
        t = wt.TASKS[name]
        print(f"  {name:<14} {t.kind:<10} {t.checks} checks, thinking level of the role {t.role}")
    print("Dry run: nothing was written or started.")


def compare(args: argparse.Namespace) -> int:
    root, day = work_root(), datetime.date.today().toordinal()
    given = {"qwen4": args.qwen4_dir}
    sides = {
        k: {
            "variant": v, "label": v.label, "models": model_folder(v.setup, given.get(v.setup, args.candidate_dir)),
            "home": root / f"side-{k}", "done": {}, "stop": "none", "peak": 0, "swap": 0.0,
        }
        for k, v in variants(args).items()
    }  # fmt: skip
    names = task_order(day, args.subset, args.only)
    run = {"day": day, "first": first_side(day), "tasks": names, "sides": sides, "minutes": 0}
    run["facts"], bad = preflight(args, sides, root)
    if args.dry_run:
        show_plan(run, args, root)
    for line in bad:
        sc.say(f"STOP: {line}")
    if bad or args.dry_run:
        return 1 if bad else 0
    sc.REQUEST_LIMIT_S = 600  # of the warm-up; speed-check.py waits longer, for its long prompts
    with locked(root), sc.awake():
        t0 = time.monotonic()
        try:
            for s in sides.values():
                sc.say(f"{s['label']}: making its omp files")
                s["levels"] = install_omp_files(s["variant"], s["home"], s["models"])
            (root / "tasks").mkdir()
            sc.say(f"Running, at most {args.minutes} minutes. Leave the lid open. Ctrl-C stops it.")
            run_pairs(run, args, root, t0)
        finally:
            with sc.SIGNALS.hold():
                if sc.Engine.active:
                    sc.Engine.active.stop()
                run["minutes"] = (time.monotonic() - t0) / 60
                if any(s["done"] or s["stop"] != "none" for s in sides.values()):
                    text = block(run)
                    save(run, text)
                    sc.say("Copy the lines from here:")
                    print(text, flush=True)
    if not pairs_of(run):
        sc.say("No task was finished with both setups, so this run counts for nothing.")
    if sc.Engine.stuck:
        sc.say(f"STOP: the model server of this run still runs. Stop it with: kill {sc.Engine.stuck_pids}")
        return 1
    return 0 if pairs_of(run) and all(s["stop"] == "none" for s in sides.values()) else 1


# --- main ---
def options() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Compare two local model setups on the same small coding tasks.")
    sub = ap.add_subparsers(dest="action", required=True)
    run = sub.add_parser("run", help="run the tasks with both setups")
    run.add_argument("--baseline", default=cc.cs.DEFAULT_PROFILE, metavar="NAME", help="side a (without it: the setup that is installed when none is named)")
    run.add_argument("--variant", default="36gb-tight", metavar="NAME", help="side b (default: 36gb-tight)")
    run.add_argument("--config", type=Path, default=CONFIG, help="JSON file with more setups")
    run.add_argument("--extra-splash-flag", action="append", default=[], metavar="--FLAG=VALUE", help="for side b; write --extra-splash-flag=--FLAG=VALUE")
    run.add_argument("--thinking-budget", type=int, metavar="N", help="for side b: --thinking-token-budget N")
    run.add_argument("--role-level", action="append", default=[], metavar="ROLE=LEVEL", help="for side b: thinking level of default, smol, tiny or commit")
    run.add_argument("--omp-overlay-patch", type=Path, metavar="FILE", help="for side b: one more omp settings file")
    run.add_argument("--subset", choices=list(MINUTES), default="full", help="quick: one task of each kind")
    run.add_argument("--only", type=lambda s: s.split(","), metavar="TASK,...", help="only these tasks")
    run.add_argument("--minutes", type=int, help=f"at most this long (default 60, quick 25; never over {MAX_MINUTES})")
    run.add_argument("--dry-run", action="store_true", help="every check and the plan; writes and starts nothing")
    run.add_argument("--port", type=int, default=PORT, help=f"port on 127.0.0.1 (default: {PORT})")
    run.add_argument("--qwen4-dir", type=Path, help="folder with the Qwen4 model of 36gb-tight")
    run.add_argument("--candidate-dir", type=Path, help="folder of speed-check.py with glimmer and thinkingcap")
    run.add_argument("--skip-power-check", action="store_true", help="for a desktop Mac")
    run.add_argument("--other-version", action="store_true", help=f"with a Splash other than {sc.ENGINE_VERSION}")
    add = sub.add_parser("summarize", help="add up the results of several days")
    add.add_argument("files", type=Path, nargs="*", help=f"files with blocks (default: all in ~/{RESULTS})")
    args = ap.parse_args()
    if args.action == "run":
        if args.only and (bad := [n for n in args.only if n not in wt.TASKS]):
            run.error(f"{len(bad)} unknown tasks. There are: {', '.join(wt.TASKS)}")
        if args.only:
            args.subset = "full"
        args.minutes = args.minutes or MINUTES[args.subset]
        if not 5 <= args.minutes <= MAX_MINUTES:
            run.error(f"--minutes must be from 5 to {MAX_MINUTES}")
        if not 1024 <= args.port <= 65535:
            run.error("--port must be from 1024 to 65535")
    return args


def main() -> int:
    args = options()
    sc.SIGNALS.install()
    try:
        return compare(args) if args.action == "run" else summarize(args)
    except (sc.Refused, sc.Stopped) as e:
        sc.say(f"STOP: {e}")
        return 1
    except sc.Interrupted:
        sc.say("Interrupted.")
        return 130
    except Exception as e:  # noqa: BLE001  (a traceback would print local paths)
        tb = e.__traceback__
        while tb and tb.tb_next:
            tb = tb.tb_next
        sc.say(f"STOP: unexpected {type(e).__name__} at line {tb.tb_lineno if tb else '?'}.")
        return 1
    finally:
        sc.SIGNALS.held += 1  # from here a signal no longer cuts anything short
        if sc.Engine.active:
            sc.Engine.active.stop()


if __name__ == "__main__":
    raise SystemExit(main())
