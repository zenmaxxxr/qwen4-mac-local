#!/usr/bin/env python3
"""Measure reading and writing speed of two candidate models on a 36 GB Mac.

Downloads two pinned model setups into one folder of its own, loads them one
after the other in Splash on 127.0.0.1, reads made-up prompts of about 7K, 55K
and 110K tokens, and prints one short block of numbers per model to copy. Python
3.9+ standard library only. Nothing is uploaded; the only network use is the
download from huggingface.co.

  python3 scripts/speed-check.py             check, ask, download, measure
  python3 scripts/speed-check.py --dry-run   every check and the plan; writes and starts nothing
  python3 scripts/speed-check.py --remove    delete the download folder this script made
"""

from __future__ import annotations

import argparse
import ctypes
import fcntl
import hashlib
import http.client
import json
import os
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

GIB = 1024**3
ENGINE_VERSION = "1.9.1"
INSTALLED_PORT = 18096
DEFAULT_PORT = 18396
MIN_MACOS = 26
MIN_MEMORY_GB = 32
MEMORY_CAP_GIB = 20  # the engine's --max-memory in every setup below
MEMORY_LIMIT_GIB = 20.5  # over this the model is stopped
FREE_MEMORY_GIB = 21  # the cap and 1 GiB
SWAP_GROWTH_MB = 50
POLL_S = 1.0  # memory, swap and pressure are checked this often, also during a read
LOAD_LIMIT_S = 1200
REQUEST_LIMIT_S = 2700
STOP_WAIT_S = 40
KILL_WAIT_S = 10
SETTLE_S = 60
OUTPUT_TOKENS = 400
# The engine sets up the Neural Engine split only after it has read one full chunk of
# 2048 tokens, so the warm-up is longer than that.
WARM_UP_TOKENS = 5000
WARM_UPS = 3  # at most, while the split is still pending
PENDING_S = 20
COLD_TOKENS = 512  # more than this from the cache is not a cold read
CACHED_SHARE = 0.5  # a repeated prompt must get more than this part from the cache
# How a run ended, in one word for the result file. With these the model does not fit:
NO_FIT = {
    "memory": f"the engine took more than {MEMORY_LIMIT_GIB} GiB",
    "swap": f"swap grew by more than {SWAP_GROWTH_MB} MB",
    "pressure": "memory pressure was not normal",
}
STOP_WORDS = ("none", *NO_FIT, "other")
SIZES = ((7000, "7K"), (55000, "55K"), (110000, "110K"))
CONTEXT = 262144
RECALIBRATE = "--recalibrate-ane"
TABLE_CACHE = "--ple-file-cache"
FOLDER = ".cache/qwen4-speed-check"
MARKER = ".made-by-speed-check"
MARKER_TEXT = "Folder made by scripts/speed-check.py. Its --remove option deletes it.\n"

# setup|file in the setup's folder|repo|revision|file in the repo|bytes|sha256
# BEGIN PINNED FILES
FILES = """
glimmer|model/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf|meta-models/Muse-Glimmer-1.5-30B-GGUF|916bf4e6737f6e99751310a7d4c569f21da516aa|Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf|15686273440|ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91
glimmer|draft/config.json|meta-models/Muse-Glimmer-1.5-30B-INT4-assistant|1966a87abdb368b106ae19d1382667ecf6d0b928|config.json|1356|f513e471699003d152b5bebebe8c79eae13847deb014818500339fa0d6b6cf34
glimmer|draft/model.safetensors|meta-models/Muse-Glimmer-1.5-30B-INT4-assistant|1966a87abdb368b106ae19d1382667ecf6d0b928|model.safetensors|1750416504|65247c973f2469b9766c89d3792a57f58977aef0231b0509dab86810ba5d962e
glimmer|draft/model.safetensors.index.json|meta-models/Muse-Glimmer-1.5-30B-INT4-assistant|1966a87abdb368b106ae19d1382667ecf6d0b928|model.safetensors.index.json|10047|7878963f57d684a9d35d4f8685e4af302aa9bdbf9f814bc0b403348ee5af37a4
glimmer|draft/packed_quant_config.json|meta-models/Muse-Glimmer-1.5-30B-INT4-assistant|1966a87abdb368b106ae19d1382667ecf6d0b928|packed_quant_config.json|1503|825d068c2cc2506fb5ad0335a963bf6013ee655392c0dea5016e8aa65359714d
thinkingcap|model/ThinkingCap-Qwen4-35B-A3B-RCO-Q3_K-00001-of-00002.gguf|bottlecapai/ThinkingCap-Qwen4-35B-A3B-RCO-GGUF|65ab9906d93c321d3f552ce06bcb2e170d6d3e8a|ThinkingCap-Qwen4-35B-A3B-RCO-Q3_K-00001-of-00002.gguf|16614736256|2d66c072dd4f8daeda447beae4ef10630bdde92e57966866fcf79920466e3512
thinkingcap|model/ThinkingCap-Qwen4-35B-A3B-RCO-Q3_K-00002-of-00002.gguf|ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF|38e9fe264223145a2c0b52e77d569da0a1161e9f|ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf|21760487616|537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e
thinkingcap|draft/config.json|incoai/Qwen4-35B-A3B-DFlash2|c5a9152602aa9af9165e518f1df3aa09688217fe|config.json|2072|62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f
thinkingcap|draft/model.safetensors|incoai/Qwen4-35B-A3B-DFlash2|c5a9152602aa9af9165e518f1df3aa09688217fe|model.safetensors|790326328|9b707b7f542bedc150929ccaa303f1d9a86214d9ea8dabdb24f09189373881a1
"""
# END PINNED FILES

# Flags with a value first, then the ones without.
COMMON = [
    *("--host", "127.0.0.1"),
    *("--max-context", str(CONTEXT)),
    *("--max-memory", f"{MEMORY_CAP_GIB}G"),
    *("--verify-rows", "auto"),
    *("--decode-gap", "5000"),
    *("--shutdown-timeout", "0"),  # a stop ends a running read at once
    *("--no-webui", "--offline", "--language-only", "--persistent-cache"),
]
QWEN4 = [
    *("--kv-format", "int8"),
    *(TABLE_CACHE, "on"),
    *("--strict-thinking", "auto"),
    *("--expert-memory", "auto"),
    *("--expert-file-cache", "on"),
]
ONE_LANE = ["--activations", "bf16", "--max-concurrent-requests", "1"]
SETUPS = {
    "thinkingcap": {
        "id": "local/qwen4-35b-a3b",
        "model": "model/ThinkingCap-Qwen4-35B-A3B-RCO-Q3_K-00001-of-00002.gguf",
        "draft": "draft",
        "flags": [*QWEN4, *ONE_LANE, "--idle-release", "off"],
        "cache_gib": 4,
        "dense": False,
        "effort": "xhigh",
        "sampling": {"temperature": 1, "top_p": 0.95, "top_k": 20},
    },
    "glimmer": {
        "id": "local/glimmer-1.5-int4-q4k",
        "model": "model/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
        "draft": "draft",
        "flags": ["--kv-format", "q4_gs32_zpf16", *ONE_LANE, "--idle-release", "off"],
        "cache_gib": 4,
        "dense": True,  # the engine splits only dense FFN layers with the Neural Engine
        "effort": "xhigh",
        "sampling": {"temperature": 1, "top_p": 0.95, "top_k": 64},
    },
    # The model setup-qwen4-local.sh installs, with its 36gb-tight settings.
    # Read from where it is; nothing to download.
    "qwen4": {
        "id": "local/qwen4-35b-a3b",
        "model": "Qwen4-35B-A3B-oQ4e-mtp",
        "draft": "Qwen4-35B-A3B-DFlash2",
        "flags": [
            *QWEN4,
            "--activations",
            "auto",
            "--max-concurrent-requests",
            "4",
            "--idle-release",
            "10m",
        ],
        "cache_gib": 12,
        "dense": False,
        "effort": "high",
        "sampling": {"temperature": 1, "top_p": 0.95, "top_k": 20},
    },
}


class Refused(Exception):
    """Ends the whole run, with one line that says why."""


class Stopped(Exception):
    """Ends one model, with a short reason for the block and one of STOP_WORDS."""

    def __init__(self, text: str, word: str = "other") -> None:
        super().__init__(text)
        self.word = word


class Ended(Stopped):
    """The engine exited by itself. Only then may the same model be loaded again."""


class Interrupted(BaseException):
    """Ctrl-C, or the terminal closed."""


# --- signals ---
class Signals:
    """The first signal raises Interrupted, once. While held (a server starts or
    unloads) it waits until that is done; a second one makes unloading faster."""

    def __init__(self) -> None:
        self.count = 0
        self.held = 0
        self.raised = False

    def install(self) -> None:
        for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(number, self.on)

    def on(self, *_: object) -> None:
        self.count += 1
        if not self.held:
            self.fire()

    def fire(self) -> None:
        if self.count and not self.raised:
            self.raised = True
            raise Interrupted

    @contextmanager
    def hold(self):
        self.held += 1
        try:
            yield
        finally:
            self.held -= 1
        if not self.held:
            self.fire()


SIGNALS = Signals()


# --- small helpers ---
def say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def home() -> Path:
    return Path(os.environ.get("HOME") or Path.home())


def shown(path: Path) -> str:
    """The path with the home folder as ~, so no user name is printed."""
    for p in (path, path.parent.resolve() / path.name, path.resolve()):
        for top in (home(), home().resolve()):
            if p == top or top in p.parents:
                return str(Path("~") / p.relative_to(top))
    return str(path)


def find(name: str) -> str | None:
    folders = ":/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin"
    return shutil.which(name, path=os.environ.get("PATH", "") + folders)


def run(*cmd: str, timeout: float = 30) -> str:
    """stdout of a tool, or an empty string when it failed. The text is only parsed, never printed.
    In a session of its own, so that Ctrl-C in the terminal does not end the tool."""
    exe = find(cmd[0])
    if not exe:
        return ""
    env = {**os.environ, "LC_ALL": "C", "TZ": "UTC"}
    try:
        res = subprocess.run(
            [exe, *cmd[1:]],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            env=env,
            start_new_session=True,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return res.stdout


def port_answers(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


def dig(data: object, *keys: str) -> object:
    for key in keys:
        data = data.get(key) if isinstance(data, dict) else None
    return data


# --- memory, swap, processes ---
class _RUsage(ctypes.Structure):  # rusage_info_v4 of <sys/resource.h>
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [
        (n, ctypes.c_uint64)
        for n in (
            "user system pkg_wakeups int_wakeups pageins wired resident footprint start exit "
            "c_user c_system c_pkg c_int c_pageins c_elapsed disk_read disk_written "
            "q0 q1 q2 q3 q4 q5 q6 billed serviced logical_writes max_footprint "
            "instructions cycles billed_energy serviced_energy interval_max runnable"
        ).split()
    ]


def pid_info(pid: int) -> _RUsage | None:
    info = _RUsage()
    lib = ctypes.CDLL("/usr/lib/libproc.dylib")
    return info if lib.proc_pid_rusage(int(pid), 4, ctypes.byref(info)) == 0 else None


def rusage(pid: int) -> tuple[int, int, int] | None:
    """(footprint, wired, resident) of one process in bytes."""
    info = pid_info(pid)
    return (info.footprint, info.wired, info.resident) if info else None


def highest_footprint(pid: int) -> int:
    """The highest footprint of one process since it started, kept by macOS; 0 when unknown."""
    info = pid_info(pid)
    return info.max_footprint if info else 0


def vm_pages() -> dict[str, int]:
    """vm_stat in bytes, by its own labels."""
    out = run("vm_stat")
    size = re.search(r"page size of (\d+)", out)
    if not size:
        raise Stopped("cannot read the memory state")
    rows = re.findall(r'^"?([^":\n]+)"?:\s+(\d+)\.?$', out, re.M)
    return {k.strip(): int(v) * int(size[1]) for k, v in rows}


def free_memory(total: int) -> int:
    """What apps, the system and the compressor do not hold; file cache counts as free."""
    p = vm_pages()
    apps = p.get("Anonymous pages", 0) - p.get("Pages purgeable", 0)
    held = p.get("Pages wired down", 0) + p.get("Pages occupied by compressor", 0)
    return max(0, total - apps - held)


def swap_and_pressure() -> tuple[float, int]:
    """(swap used in MB, memory pressure level; 1 is normal)"""
    out = run("sysctl", "-n", "vm.swapusage", "kern.memorystatus_vm_pressure_level")
    used = re.search(r"used = ([\d.]+)([KMG])", out)
    level = re.search(r"^(\d+)\s*$", out, re.M)
    if not used or not level:
        raise Stopped("cannot read swap or memory pressure")
    return float(used[1]) * {"K": 1 / 1024, "M": 1, "G": 1024}[used[2]], int(level[1])


def swap_or_none() -> float | None:
    try:
        return swap_and_pressure()[0]
    except Stopped:
        return None


def on_power() -> bool:
    return "'AC Power'" in run("pmset", "-g", "batt")


def low_power_mode() -> bool:
    """pmset names the setting lowpowermode, or powermode on Macs that also have a high power mode."""
    return re.search(r"^\s*(low)?powermode\s+1\b", run("pmset", "-g"), re.M) is not None


@contextmanager
def awake():
    """The Mac does not go to sleep by itself meanwhile. Without the tool it goes on as before."""
    exe, p = find("caffeinate"), None
    try:
        if exe:
            try:
                with SIGNALS.hold():  # -w: it also ends when this script is killed
                    p = subprocess.Popen(
                        [exe, "-i", "-w", str(os.getpid())],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        start_new_session=True,
                    )
            except OSError:
                pass
        yield
    finally:
        if p:  # our own child: kill() sends nothing once it has ended
            p.kill()
            p.wait()


def processes() -> dict[int, tuple[int, str]]:
    """pid -> (parent, start time). Empty means that ps failed, never that nothing runs."""
    out = {}
    for line in run("ps", "-axo", "pid=,ppid=,lstart=", timeout=5).splitlines():
        f = line.split()
        if len(f) >= 7 and f[0].isdigit() and f[1].isdigit():
            out[int(f[0])] = (int(f[1]), " ".join(f[2:7]))
    return out


def exists(pid: int, group: bool = False) -> bool:
    """Asks the kernel, not ps. True when in doubt."""
    try:
        os.killpg(pid, 0) if group else os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        pass
    return True


def splash_running() -> bool:
    """Any other `splash serve`: the command, its launcher, its server or its engine."""
    pattern = (
        r"^\s*\d+\s+(\S*sh\s+)?(\S*/)?splash\s+serve(-native)?\b"
        r"|/launcher\.py\s+serve\b"
        r"|^\s*\d+\s+\S*python\S*\s.*-m server\.server\b"
    )
    out = run("ps", "-axww", "-o", "pid=,command=")
    if not out:
        raise Stopped("cannot list the running processes")
    return re.search(pattern, out, re.M | re.I) is not None


# --- the folder ---
# The cold reads of each model, for setup-qwen4-local.sh.
RESULTS = {name: f"speed-{name}.json" for name in SETUPS}
KNOWN = {MARKER, "lock", "files", "run", "engine.log", ".DS_Store"}
KNOWN |= {f"{name}{end}" for name in RESULTS.values() for end in ("", ".part")}


def is_ours(root: Path) -> bool:
    """Only a real folder of this user, with our marker and nothing we do not make."""
    try:
        st = root.lstat()
        if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
            return False
        if (root / MARKER).is_symlink() or (root / MARKER).read_text() != MARKER_TEXT:
            return False
        return {p.name for p in root.iterdir()} <= KNOWN
    except (OSError, UnicodeDecodeError):
        return False


def make_folder(root: Path) -> None:
    if not os.path.lexists(root):
        root.parent.mkdir(parents=True, exist_ok=True)
        with SIGNALS.hold():  # never a folder without its marker
            root.mkdir(mode=0o700)
            (root / MARKER).write_text(MARKER_TEXT)
    if not is_ours(root):
        raise Refused(
            f"{shown(root)} was not made by this script. Choose another folder with --dir."
        )


@contextmanager
def locked(root: Path):
    with open(root / "lock", "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise Refused(
                "another speed check is using this folder. Wait until it is done."
            ) from None
        yield


def in_use(root: Path) -> bool:
    """Another run holds the lock now. Only looks, writes nothing."""
    try:
        with open(root / "lock") as f:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return False
    except FileNotFoundError:
        return False
    except OSError:
        return True


def left_over(root: Path) -> int | None:
    """The pid of a server that a killed run of this script left behind."""
    try:
        d = json.loads((root / "run" / "server.json").read_text())
        pid, start = int(d["pid"]), d["start"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    table = processes()
    if (not table or not start) and exists(pid):
        raise Refused(
            f"cannot tell if the model server of an earlier run still runs. Look with: ps -p {pid}"
        )
    return pid if pid in table and table[pid][1] == start else None


def foreign_files(root: Path) -> int:
    """How many files under files/ no version of this script put there. A blob and a link to one
    count as ours by their form, so a changed pinned list does not block the removal."""
    base = root / "files"
    known = {place(root, r) for r in files_of(list(SETUPS))}
    known |= {part_of(p) for p in known}

    def ours(p: Path) -> bool:
        if p in known or p.name == ".DS_Store":
            return True
        if p.is_symlink():
            return bool(re.fullmatch(r"(\.\./)+blobs/[0-9a-f]{64}", os.readlink(p)))
        blob = re.fullmatch(r"[0-9a-f]{64}(\.part)?", p.name)
        return bool(blob) and p.parent.name == "blobs" and p.parents[2] == base

    here = [p for p in base.rglob("*") if p.is_symlink() or not p.is_dir()]
    return sum(not ours(p) for p in here)


def remove(root: Path) -> None:
    if not is_ours(root):
        raise Refused(
            f"{shown(root)} was not made by this script; nothing was deleted."
        )
    if installed()[1].resolve() == root.resolve():
        raise Refused(
            "the installed qwen4 setup loads its model from this folder; nothing was deleted. "
            "To delete it anyway, move ~/.local/bin/qwen4-splash-start away first."
        )
    with locked(root):
        if pid := left_over(root):
            raise Refused(
                f"a model server of an earlier run still uses it. Stop it with: kill {pid}"
            )
        if n := foreign_files(root):
            raise Refused(
                f"{n} files in it were not put there by this script; nothing was deleted. Move them out first."
            )
        files = [p for p in root.rglob("*") if p.is_file() and not p.is_symlink()]
        size = sum(p.stat().st_size for p in files) / GIB
        say(f"Deleting {shown(root)}: {len(files)} files, {size:.1f} GiB")
        for p in root.iterdir():
            if p.name in (MARKER, "lock"):
                continue
            if p.is_dir() and not p.is_symlink():
                shutil.rmtree(p)
            else:
                p.unlink()
        (root / "lock").unlink()
        with SIGNALS.hold():
            # The marker goes last, so a removal that was cut short can be repeated.
            (root / MARKER).unlink()
            root.rmdir()
    say("Deleted.")


# --- download ---
def files_of(setups: list[str]) -> list[dict]:
    keys = ("setup", "dest", "repo", "revision", "path", "size", "sha256")
    rows = [dict(zip(keys, line.split("|"))) for line in FILES.split()]
    return [{**r, "size": int(r["size"])} for r in rows if r["setup"] in setups]


def place(root: Path, row: dict) -> Path:
    """The name the engine reads: a link to the blob."""
    return root / "files" / row["setup"] / row["dest"]


def blob_of(root: Path, row: dict) -> Path:
    """The file itself. Splash takes the sha256 of a file in a folder named blobs from its name;
    any other file it reads in full before each load. This script checks the sha256 itself."""
    return root / "files" / row["setup"] / "blobs" / row["sha256"]


def link_text(root: Path, row: dict) -> str:
    return os.path.relpath(blob_of(root, row), place(root, row).parent)


def wrong_links(root: Path, rows: list[dict]) -> int:
    """Files where a link to a blob must be, and links that point to something else."""
    there = [(place(root, r), link_text(root, r)) for r in rows]
    return sum(
        os.path.lexists(p) and not (p.is_symlink() and os.readlink(p) == text)
        for p, text in there
    )


def part_of(path: Path) -> Path:
    return path.with_name(path.name + ".part")


def size_of(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def not_a_model(part: Path, row: dict) -> bool:
    """The start of a part is not that of its kind of file, such as the page of a web filter."""
    try:
        with open(part, "rb") as f:
            head = f.read(9)
    except OSError:
        return False
    if len(head) < 9:  # too short to tell; an empty part is only a download that has not begun
        return False
    if row["dest"].endswith(".gguf"):
        return head[:4] != b"GGUF"
    return row["dest"].endswith(".safetensors") and head[8:] != b"{"


def missing_bytes(root: Path, rows: list[dict]) -> int:
    left = 0
    for r in rows:
        path = blob_of(root, r)
        if size_of(path) != r["size"]:
            part = part_of(path)
            have = 0 if not_a_model(part, r) else size_of(part)
            left += max(0, r["size"] - have)
    return left


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb", buffering=0) as f:
        fcntl.fcntl(
            f, 48, 1
        )  # F_NOCACHE: hashing must not fill the file cache before a timed run
        while chunk := f.read(8 << 20):
            h.update(chunk)
    return h.hexdigest()


NO_RANGES = 33  # curl: the server or a proxy cannot send the rest of a file
TLS_ERRORS = {35, 51, 53, 54, 58, 59, 60, 64, 66, 77, 80, 82, 83, 90, 91, 98}


def fetch(row: dict, part: Path, again: bool = False) -> None:
    """One curl run, and one more from the start if the file cannot be continued.
    curl's own text is not shown; it can hold host names."""
    curl = find("curl")
    if not curl:
        raise Refused("curl was not found.")
    cmd = [
        curl,
        "-q",  # no ~/.curlrc, which could turn TLS checks off; proxy and CA settings of the shell stay
        *("--fail", "--silent", "--location"),
        *("--proto", "=https", "--proto-redir", "=https"),
        *("--connect-timeout", "30", "--speed-limit", "1024", "--speed-time", "120"),
        *("--continue-at", "-", "--output", str(part)),
        f"https://huggingface.co/{row['repo']}/resolve/{row['revision']}/{row['path']}",
    ]
    quiet = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
    show = sys.stderr.isatty()
    p = None
    try:
        with SIGNALS.hold():
            p = subprocess.Popen(cmd, start_new_session=True, **quiet)
        while p.poll() is None:
            if show:
                print(
                    f"\r  {size_of(part) / GIB:6.2f} of {row['size'] / GIB:.2f} GiB ",
                    end="",
                    file=sys.stderr,
                    flush=True,
                )
            try:
                p.wait(1)
            except subprocess.TimeoutExpired:
                pass
    finally:
        if p and p.poll() is None:
            p.kill()
            p.wait()
        if show:
            print(file=sys.stderr)
    if p.returncode == NO_RANGES and not again:
        part.unlink(missing_ok=True)
        say("This network cannot continue a download, so this file starts over.")
        return fetch(row, part, again=True)
    if p.returncode in TLS_ERRORS:
        raise Refused(
            f"the secure connection to huggingface.co failed (curl error {p.returncode}). "
            "It was not tried again with weaker settings. Ask the people who run your network."
        )
    if p.returncode:
        raise Refused(
            f"the download failed (curl error {p.returncode}). Run the same command again: it continues where it stopped."
        )


def download(root: Path, rows: list[dict]) -> None:
    for r in rows:
        path, name = blob_of(root, r), f"{r['setup']}/{r['dest']}"
        part, link = part_of(path), place(root, r)
        link.parent.mkdir(parents=True, exist_ok=True)
        if not os.path.lexists(link):  # preflight looked at the ones that are there
            link.symlink_to(link_text(root, r))
        if size_of(path) == r["size"]:
            say(f"Checking {name}")
            if sha256(path) == r["sha256"]:
                continue
            path.unlink()
            raise Refused(
                f"{name} has the wrong sha256 and was deleted. Run the same command again to download it."
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            path.unlink()
        if size_of(part) > r["size"]:
            part.unlink()
        if not_a_model(part, r):
            part.unlink()
            say(f"{name}: what was downloaded is not a model file, so it starts over.")
        if size_of(part) < r["size"]:
            say(f"Downloading {name} ({r['size'] / GIB:.2f} GiB)")
            fetch(r, part)
        if size_of(part) < r["size"]:
            raise Refused(
                f"{name} is not complete. Run the same command again: it continues where it stopped."
            )
        if size_of(part) != r["size"] or sha256(part) != r["sha256"]:
            part.unlink()
            raise Refused(
                f"{name} has the wrong size or sha256 and was deleted. It was not used."
            )
        os.replace(part, path)


# --- checks before anything is written ---
def installed() -> tuple[int, Path]:
    """Port and model folder of the installed qwen4 server, from its start script (read only)."""
    port, models = INSTALLED_PORT, home() / "local-llm-lab/models"
    try:
        text = (home() / ".local/bin/qwen4-splash-start").read_text(errors="replace")
    except OSError:
        return port, models
    if m := re.search(r'^PORT="\$\{QWEN4_SPLASH_PORT:-(\d+)\}"$', text, re.M):
        port = int(m[1])
    if m := re.search(r'^MODEL_DIR="\$\{QWEN4_MODEL_DIR:-([^"]+)\}"$', text, re.M):
        models = Path(m[1].replace("${HOME}", str(home())))
    return port, models


def installed_runs(port: int) -> bool:
    """The server that qwen4-splash-start started: its port answers, or its pid file (pid, port,
    start time) names a process that runs."""
    if port_answers(port):
        return True
    try:
        text = (home() / ".local/state/qwen4-splash/splash.pid").read_text()
        pid, _, start = text.splitlines()[:3]
        return processes()[int(pid)][1] == " ".join(start.split())
    except (OSError, ValueError, KeyError):
        return False


def chip_name() -> str:
    """Such as "Apple M3 Pro"; empty when unknown."""
    found = re.match(
        r"Apple M\d+( (Pro|Max|Ultra))?",
        run("sysctl", "-n", "machdep.cpu.brand_string"),
    )
    return found[0] if found else ""


def memory_bytes() -> int:
    memory = run("sysctl", "-n", "hw.memsize").strip()
    return int(memory) if memory.isdigit() else 0


def disk_free(folder: Path) -> int:
    """Free bytes on the disk of this folder, which may not be there yet."""
    while not folder.exists():
        folder = folder.parent
    df = re.search(r"\s\d+\s+\d+\s+(\d+)\s+\d+%", run("df", "-Pk", str(folder)))
    return int(df[1]) * 1024 if df else 0


def splash_version() -> str | None:
    """Of the Splash that is installed now; None when there is none or it cannot be read."""
    version = re.match(r"Splash (\d+\.\d+\.\d+)", run("splash", "--version"))
    return version[1] if version else None


def spare_gib(setups: list[str]) -> int:
    """The engine keeps 10 GiB of the disk free, then its cache, then 2 GiB."""
    return 12 + max(SETUPS[s]["cache_gib"] for s in setups)


def preflight(args: argparse.Namespace, root: Path, rows: list[dict]) -> dict:
    """Every check, one line per problem. Changes nothing."""
    bad: list[str] = []
    chip, total = chip_name(), memory_bytes()
    if not chip:
        raise Refused("this Mac has no Apple Silicon chip.")
    facts: dict = {"chip": chip, "total": total, "memory_gb": round(total / GIB)}
    if facts["memory_gb"] < MIN_MEMORY_GB:
        bad.append(
            f"this Mac has {facts['memory_gb']} GB of memory; {MIN_MEMORY_GB} GB or more is needed."
        )
    elif facts["memory_gb"] != 36:
        say(
            f"Note: {facts['memory_gb']} GB of memory, not 36 GB. Fine for a comparison."
        )
    macos = re.match(r"\d+(\.\d+)*", run("sw_vers", "-productVersion").strip())
    facts["macos"] = macos[0] if macos else "unknown"
    if not macos or int(macos[0].split(".")[0]) < MIN_MACOS:
        bad.append(
            f"macOS {facts['macos']} is too old; {MIN_MACOS} or later is needed."
        )

    spare = spare_gib(args.setups)
    facts["disk_free"] = disk_free(root)
    facts["to_download"] = missing_bytes(root, rows)
    need = facts["to_download"] / GIB + spare
    if facts["disk_free"] / GIB < need:
        hint = " To measure one model at a time: --only" if len(args.setups) > 1 else ""
        bad.append(
            f"free disk is {facts['disk_free'] / GIB:.1f} GiB; {need:.1f} GiB is needed "
            f"({facts['to_download'] / GIB:.1f} to download, {spare} spare).{hint}"
        )
    if os.path.lexists(root) and not is_ours(root):
        bad.append(
            f"{shown(root)} exists and was not made by this script. Choose another folder with --dir."
        )
    elif n := wrong_links(root, rows):
        bad.append(
            f"{n} files in {shown(root)} are from another version of this script or were changed. "
            "Delete the folder with --remove first."
        )

    facts["engine"] = splash_version() or "unknown"
    if not find("splash"):
        bad.append("Splash is not installed.")
    elif facts["engine"] != ENGINE_VERSION and not args.other_version:
        bad.append(
            f"Splash is version {facts['engine']}, not {ENGINE_VERSION}. To measure with it anyway: --other-version"
        )
    if not args.skip_power_check and not on_power():
        bad.append(
            "not on mains power. Plug the Mac in (on a desktop Mac: --skip-power-check)."
        )
    if not args.skip_power_check and low_power_mode():
        bad.append(
            "Low Power Mode is on. Turn it off in System Settings, Battery (or: --skip-power-check)."
        )

    port, facts["models"] = installed()
    if in_use(root):
        bad.append("another speed check is using this folder. Wait until it is done.")
    elif pid := left_over(root):
        bad.append(
            f"a model server of an earlier speed check still runs. Stop it with: kill {pid}"
        )
    elif installed_runs(port):
        bad.append(
            "the installed qwen4 server is running. Stop it first with qwen4-splash-stop"
        )
    elif splash_running():
        bad.append("another Splash server is running. Stop it where you started it.")
    elif port_answers(args.port):
        bad.append(f"port {args.port} is in use. Choose another one with --port.")
    if args.port == port:
        bad.append(
            f"port {port} belongs to the installed server. Choose another one with --port."
        )
    if "qwen4" in args.setups:
        folders = [facts["models"] / SETUPS["qwen4"][k] for k in ("model", "draft")]
        if not all((f / "config.json").is_file() for f in folders):
            bad.append(
                "the installed Qwen4 model was not found, so it cannot be measured."
            )
    if swap_and_pressure()[1] != 1:
        bad.append("memory pressure is not normal. Close some apps.")
    # Only when nothing else is wrong: a running server is the likely reason for little memory.
    if not bad and (free := free_memory(total) / GIB) < FREE_MEMORY_GIB:
        bad.append(
            f"free memory is {free:.1f} GiB; {FREE_MEMORY_GIB} GiB is needed. Close some apps."
        )
    for line in bad:
        say(f"STOP: {line}")
    if bad:
        raise SystemExit(1)
    return facts


# --- the engine ---
def command(
    name: str, root: Path, models: Path, port: int, extra: tuple[str, ...] = ()
) -> list[str]:
    """The arguments of one server. `extra` is one more flag, or a flag of the setup with another value."""
    s = SETUPS[name]
    base = models if name == "qwen4" else root / "files" / name
    argv = [
        "serve",
        "--model",
        s["id"],
        "--model-dir",
        str(base / s["model"]),
        "--draft-model",
        str(base / s["draft"]),
    ]
    argv += ["--port", str(port), *COMMON, *s["flags"]]
    argv += [
        "--max-cache-disk",
        f"{s['cache_gib']}G",
        "--cache-dir",
        str(root / "run" / "cache"),
    ]
    for key, value in s["sampling"].items():
        argv += ["--sampling-default", f"{key}={value}"]
    if len(extra) == 2 and extra[0] in argv:
        argv[argv.index(extra[0]) + 1] = extra[1]
        return argv
    return [*argv, *extra]


def flag_exists(flag: str) -> bool:
    return (
        re.search(rf"^\s+{re.escape(flag)}\b", run("splash", "serve", "--help"), re.M)
        is not None
    )


class Engine:
    """One server, started and stopped by this script. Only its own processes get a signal."""

    active: Engine | None = None
    stuck = False  # a server did not end; nothing more is loaded
    stuck_pids = ""  # of that server, for the kill command

    def __init__(
        self,
        name: str,
        root: Path,
        models: Path,
        args: argparse.Namespace,
        extra: tuple[str, ...],
    ) -> None:
        run_dir = root / "run"
        if run_dir.exists():
            shutil.rmtree(run_dir)  # an empty cache, so the first read is cold
        for d in ("home", "cache"):
            (run_dir / d).mkdir(parents=True, mode=0o700)
        env = {
            # Its own HOME: the engine's data and locks stay away from an existing install.
            "HOME": str(run_dir / "home"),
            "PATH": "/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin",
            "LANG": "en_US.UTF-8",
            "HF_HUB_OFFLINE": "1",
            "NO_PROXY": "127.0.0.1,localhost",
            "no_proxy": "127.0.0.1,localhost",
        }
        cmd = [str(find("splash")), *command(name, root, models, args.port, extra)]
        log = root / "engine.log" if args.keep_log else Path(os.devnull)
        self.launch(SETUPS[name], args.port, run_dir, cmd, env, log)

    def launch(
        self,
        setup: dict,
        port: int,
        run_dir: Path,
        cmd: list[str],
        env: dict[str, str],
        log: Path,
    ) -> None:
        """Starts cmd as a child, after a look at the memory state. stop() deletes run_dir."""
        self.setup, self.port, self.run_dir = setup, port, run_dir
        self.peak = {"footprint": 0, "wired": 0, "resident": 0, "wired_rise": 0}
        self.tree: dict[
            int, str
        ] = {}  # pid -> start time of every process of this server
        self.swap0, level = swap_and_pressure()
        if level != 1:
            raise Stopped(f"memory pressure is not normal (level {level})")
        pages = vm_pages()
        self.wired0 = pages.get("Pages wired down", 0)
        # [before the load, at the last look]
        self.swap = [self.swap0, self.swap0]
        self.compressed = [pages.get("Pages occupied by compressor", 0)] * 2
        self.file_pages = [pages.get("File-backed pages", 0)] * 2
        self.blind = 0  # looks in a row for which ps failed
        self.load_s: float | None = None  # from the launch to the first answer
        with SIGNALS.hold(), open(log, "ab") as out:
            self.t0 = time.monotonic()
            self.proc = subprocess.Popen(
                cmd,
                env=env,
                cwd=self.run_dir,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            Engine.active = self
            self.find_processes()
            record = {"pid": self.proc.pid, "start": self.tree.get(self.proc.pid)}
            (self.run_dir / "server.json").write_text(json.dumps(record))

    def find_processes(self) -> None:
        """Adds the server and its children. Our own child keeps its pid until we collect it, so the root is certain."""
        if self.proc.poll() is not None:
            return
        table, todo = processes(), [self.proc.pid]
        self.blind = 0 if table else self.blind + 1
        while todo:
            pid = todo.pop()
            if pid in table:
                self.tree.setdefault(pid, table[pid][1])
                todo += [p for p, (parent, _) in table.items() if parent == pid]

    def left(self) -> tuple[list[int], list[int]]:
        """(pids of this server that may still run, those of them that are surely ours).
        The kernel says what is gone; ps only says whose a pid is. So a ps that fails never
        looks like a server that ended."""
        root, table = self.proc.pid, processes()
        others = [
            p
            for p, start in self.tree.items()
            if p != root and exists(p) and (p not in table or table[p][1] == start)
        ]
        ours = [p for p in others if p in table]
        if self.proc.poll() is None or exists(root, group=True):
            others.append(root)
        return others, ours

    def check(self) -> None:
        """Raises Stopped when the engine, its memory, swap or memory pressure is not as it must be."""
        if self.proc.poll() is not None:
            raise Ended("the engine ended by itself")
        self.find_processes()
        pids = {self.proc.pid, *self.tree}
        used = [u for u in map(rusage, pids) if u]
        if not any(u[0] for u in used) or self.blind > 4:
            time.sleep(0.5)  # it may just be ending
            if self.proc.poll() is not None:
                raise Ended("the engine ended by itself")
            raise Stopped("cannot read the engine's memory")
        now = dict(zip(("footprint", "wired", "resident"), map(sum, zip(*used))))
        pages = vm_pages()
        now["wired_rise"] = pages.get("Pages wired down", 0) - self.wired0
        self.compressed[1] = pages.get("Pages occupied by compressor", 0)
        self.file_pages[1] = pages.get("File-backed pages", 0)
        for k, v in now.items():
            self.peak[k] = max(self.peak[k], v)
        # Also a short peak between two looks. The server had at least what one process had.
        self.peak["footprint"] = max(self.peak["footprint"], *map(highest_footprint, pids))
        self.swap[1], level = swap_and_pressure()
        if self.peak["footprint"] > MEMORY_LIMIT_GIB * GIB:
            raise Stopped(
                f"engine memory {self.peak['footprint'] / GIB:.1f} GiB is over {MEMORY_LIMIT_GIB} GiB",
                "memory",
            )
        if self.swap[1] - self.swap0 > SWAP_GROWTH_MB:
            raise Stopped(
                f"swap grew by {self.swap[1] - self.swap0:.0f} MB", "swap"
            )
        if level != 1:
            raise Stopped(
                f"memory pressure is not normal (level {level})", "pressure"
            )

    def watch(self, work, limit: float, keep=None):
        """work() in a thread, with check() every POLL_S seconds until it ends, and once after.
        keep() gets the result before that last check, so a stop does not lose it."""
        box: dict = {}

        def go() -> None:
            try:
                box["result"] = work()
            except Exception as e:  # noqa: BLE001  (looked at in the main thread)
                box["error"] = e

        t, end = threading.Thread(target=go, daemon=True), time.monotonic() + limit
        t.start()
        while True:
            t.join(POLL_S)
            done = not t.is_alive()
            if done and keep and "result" in box:
                keep(box["result"])
            self.check()
            if done:
                break
            if time.monotonic() > end:
                raise Stopped(f"no answer in {limit / 60:.0f} minutes")
        if isinstance(box.get("error"), Stopped):
            raise box["error"]
        if "error" in box:
            raise Stopped("the engine's answer broke off")
        return box["result"]

    def call(
        self, method: str, path: str, body: dict | None = None, timeout: float = 10
    ) -> http.client.HTTPResponse:
        c = http.client.HTTPConnection(
            "127.0.0.1", self.port, timeout=timeout
        )  # never through a proxy
        c.request(
            method,
            path,
            json.dumps(body) if body else None,
            {"Content-Type": "application/json"},
        )
        r = c.getresponse()
        if r.status != 200:
            raise Stopped(f"the engine answered with HTTP {r.status}")
        return r

    def wait_ready(self) -> None:
        while self.proc.poll() is None:  # an engine that ended is reported by check()
            try:
                self.call("GET", "/v1/models", timeout=2).read()
                self.load_s = time.monotonic() - self.t0
                return
            except (OSError, http.client.HTTPException, Stopped):
                time.sleep(0.5)

    def status(self) -> dict:
        try:
            d = json.loads(self.call("GET", "/status").read())
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError, http.client.HTTPException, Stopped):
            return {}

    def ask(self, messages: list[dict], limit: int, sampling: dict) -> dict:
        """One streamed request: time to the first token, token counts, write speed."""
        body = {
            "model": self.setup["id"],
            "messages": messages,
            "max_tokens": limit,
            "stream": True,
            "stream_options": {"include_usage": True},
            "reasoning_effort": self.setup["effort"],
            **sampling,
        }
        t0, first, usage, timings = time.monotonic(), None, {}, {}
        for line in self.call("POST", "/v1/chat/completions", body, REQUEST_LIMIT_S):
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            event = json.loads(line[5:])
            if event.get("error"):
                raise Stopped("the engine reported an error")
            usage = event.get("usage") or usage
            timings = event.get("timings") or timings
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                if first is None and any(
                    delta.get(k) for k in ("content", "reasoning_content", "reasoning")
                ):
                    first = time.monotonic()
        end = time.monotonic()
        read, written = usage.get("prompt_tokens"), usage.get("completion_tokens")
        if first is None or not read or not written:
            raise Stopped("the engine's answer broke off")
        drafted = timings.get("draft_n")
        # The engine's own rate leaves out its first emission, which can be many tokens.
        rate = timings.get("predicted_per_second")
        by_engine = isinstance(rate, (int, float)) and rate > 0
        return {
            "prompt": read,
            "output": written,
            "cached": dig(usage, "prompt_tokens_details", "cached_tokens") or 0,
            "read_s": first - t0,
            "write_tps": rate if by_engine else (written - 1) / max(end - first, 1e-3),
            "write_by": "engine" if by_engine else "client",
            "draft": timings.get("draft_n_accepted", 0) / drafted if drafted else None,
        }

    def stop(self) -> None:
        """TERM to the server, then KILL to what is left of it; a second Ctrl-C skips the wait."""
        if Engine.active is not self:
            return
        with SIGNALS.hold():
            self.find_processes()
            if self.proc.poll() is None:
                self.proc.send_signal(signal.SIGTERM)
            end = time.monotonic() + STOP_WAIT_S
            while self.left()[0] and time.monotonic() < end and SIGNALS.count < 2:
                time.sleep(0.2)
            end = time.monotonic() + KILL_WAIT_S
            while (left := self.left())[0] and time.monotonic() < end:
                try:
                    if self.proc.poll() is None:
                        # Not collected yet, so this pid and its group are surely ours.
                        os.killpg(self.proc.pid, signal.SIGKILL)
                except OSError:
                    self.proc.kill()
                for pid in left[1]:  # pid and start time were compared just now
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except OSError:
                        pass
                time.sleep(0.1)
            if left[0]:
                Engine.stuck = True
                pids = Engine.stuck_pids = " ".join(map(str, left[0]))
                say(
                    f"WARNING: the model server may still run (pid {pids}). Look with: ps -p {pids.replace(' ', ',')}"
                )
            else:
                shutil.rmtree(self.run_dir, ignore_errors=True)
            Engine.active = None


# --- measuring ---
def prompt(tokens: int, chars_per_token: float, tag: str) -> list[dict]:
    """Made-up records from a fixed seed: the same text on every machine."""
    x, length, i = 20261222 + tokens, 0, 0
    lines = [f"Log {tag}. Made-up service records follow.\n"]
    while length < tokens * chars_per_token:
        n = []
        for _ in range(5):
            x = (x * 1103515245 + 12345) % 2**31
            n.append(x >> 12)
        line = (
            f"Entry {i} ({tag}): worker {n[0] % 97} stored {n[1] % 9973} rows for queue q{n[2] % 61}, "
            f"delay {n[3] % 500} ms, retries {n[4] % 7}.\n"
        )
        lines.append(line)
        length += len(line)
        i += 1
    task = (
        "\nExplain step by step, in about 500 words, how you would design a cache for these records, "
        "then write a Python class for it."
    )
    return [
        {"role": "system", "content": "You are a coding assistant."},
        {"role": "user", "content": "".join(lines) + task},
    ]


def word(value: object) -> str:
    """A plain lower-case word of the engine's status, or 'unknown'."""
    return (
        value
        if isinstance(value, str) and re.fullmatch(r"[a-z_]{1,20}", value)
        else "unknown"
    )


def neural(status: dict) -> str:
    """on:<share> only when the engine reports a working Neural Engine split; else its own word, such as off."""
    state, share = dig(status, "ane_ffn", "state"), dig(status, "ane_ffn", "share")
    if state == "split" and isinstance(share, (int, float)) and share > 0:
        return f"on:{share:.2f}"
    if state == "unsupported":
        return "off:unsupported"
    return "off" if state is None and status else word(state)


# Without a split, for a reason that a new calibration may change.
NEURAL_RETRY = ("refused", "no_gain", "unavailable")
# Without a split. Every other word (pending, paused, stopped, unknown) is undecided.
NEURAL_OFF = ("off", "off:unsupported", *NEURAL_RETRY)


def table_rows(status: dict) -> int | None:
    """Rows the engine asked of the n-gram table on the disk; over 0 means the table is in use."""
    rows = [
        dig(status, "streamed_table", k, "requested_rows")
        for k in ("prefill", "decode")
    ]
    rows = [r for r in rows if isinstance(r, int)]
    return sum(rows) if rows else None


@contextmanager
def loaded(row: dict, args: argparse.Namespace, root: Path, facts: dict, *extra: str):
    """A freshly started server that answers; stopped at the end in every case.
    Its load time, memory and swap go into row."""
    name = row["name"]
    if Engine.stuck:
        raise Stopped("not loaded, the model server before it did not end")
    if not args.skip_power_check and not on_power():
        raise Stopped("not loaded, not on mains power")
    end = time.monotonic() + SETTLE_S  # the model before this one gives its memory back
    while (
        free := free_memory(facts["total"]) / GIB
    ) < FREE_MEMORY_GIB or swap_and_pressure()[1] != 1:
        if time.monotonic() > end:
            raise Stopped(
                f"not loaded, free memory {free:.1f} GiB or memory pressure not normal"
            )
        time.sleep(POLL_S)
    if splash_running() or port_answers(args.port):
        raise Stopped("not loaded, another Splash server was started")
    say(" ".join([f"{name}: loading", *extra]))
    engine = Engine(name, root, facts["models"], args, extra)
    try:
        engine.watch(engine.wait_ready, LOAD_LIMIT_S)
        row.setdefault("loads", []).append(engine.load_s)
        yield engine
    finally:
        old = row.get("peak", {})
        row["peak"] = {k: max(v, old.get(k, 0)) for k, v in engine.peak.items()}
        now = {
            "swap": engine.swap,
            "compressed": engine.compressed,
            "file": engine.file_pages,
        }
        first = row.get("last", now)  # [before the first load, at the last look]
        row["last"] = {k: [first[k][0], v[1]] for k, v in now.items()}
        engine.stop()


def look(engine: Engine, row: dict) -> dict:
    """The engine's status, with what the block shows of it put into row."""
    if status := engine.status():
        row["neural"] = neural(status)
        row["thermal"] = word(status.get("thermal_state"))
        row["table_rows"] = table_rows(status)
    return status


def warm_up(engine: Engine, row: dict, facts: dict) -> float:
    """Reads that are not timed, until the Neural Engine split is decided, so that its setup
    does not land in a timed read. Gives the characters per token."""
    row["neural"] = "-"  # not the word of a load before this one
    status = look(engine, row)
    served = dig(status, "capabilities", "max_context_tokens")
    row["context"] = served if isinstance(served, int) else None
    cores = dig(status, "memory_plan", "device", "gpu_core_count")
    if isinstance(cores, int):
        facts["gpu_cores"] = cores
    for i in range(WARM_UPS):
        sample = prompt(WARM_UP_TOKENS, 3.0, f"warm-up-{i + 1}")
        result = engine.watch(
            lambda s=sample: engine.ask(s, 100, engine.setup["sampling"]),
            REQUEST_LIMIT_S,
        )
        end = time.monotonic() + PENDING_S
        look(engine, row)
        while row["neural"] == "pending" and time.monotonic() < end:
            time.sleep(POLL_S)
            engine.check()
            look(engine, row)
        if row["neural"] != "pending":
            break
    return sum(len(m["content"]) for m in sample) / result["prompt"]


def not_cold(result: dict) -> bool:
    return result["cached"] > COLD_TOKENS


def from_cache(result: dict) -> bool:
    """Most of the prompt came from the cache, and more than any cold read may have."""
    return not_cold(result) and result["cached"] > CACHED_SHARE * result["prompt"]


def look_after_read(engine: Engine, row: dict, args: argparse.Namespace) -> None:
    look(engine, row)  # the split can also stop during a run
    if not args.skip_power_check and not on_power():
        raise Stopped("not on mains power any more")


def series(engine: Engine, row: dict, args: argparse.Namespace) -> None:
    """The three sizes, after warm_up. Every number goes into row as soon as it is there."""
    greedy = {**engine.setup["sampling"], "temperature": 0}
    sampled = {**engine.setup["sampling"], "seed": 1}
    for tokens, label in SIZES:
        if row["context"] and row["context"] < tokens + OUTPUT_TOKENS:
            raise Stopped(f"the engine serves only {row['context']} tokens")
        say(f"{row['name']}: reading {label} tokens")
        text = prompt(tokens, row["ratio"], label)
        size: dict = {"label": label}
        row["sizes"].append(size)
        engine.watch(
            lambda: engine.ask(text, OUTPUT_TOKENS, greedy),
            REQUEST_LIMIT_S,
            lambda r: size.update(cold=r),
        )
        look_after_read(engine, row, args)
        if not_cold(size["cold"]):
            say(f"{row['name']}: {label} was not a cold read, so it does not count")
            continue
        engine.watch(
            lambda: engine.ask(text, OUTPUT_TOKENS, sampled),
            REQUEST_LIMIT_S,
            lambda r: size.update(again=r),
        )
        look_after_read(engine, row, args)


def recalibrated(row: dict, args: argparse.Namespace, root: Path, facts: dict) -> bool:
    """One reload that calibrates the Neural Engine split again, then the series.
    False: the engine ended by itself before the series, so the model may be loaded once more."""
    row["recalibrated"], started = "undecided", False
    try:
        with loaded(row, args, root, facts, RECALIBRATE) as engine:
            row["ratio"] = warm_up(engine, row, facts)
            started = True
            series(engine, row, args)
            if row["neural"].startswith("on"):
                row["recalibrated"] = "helped"
            elif row["neural"] in NEURAL_OFF:
                row["recalibrated"] = "no_help"
    except Ended as e:  # after any other stop this model is not loaded again
        if started:
            raise
        row["recalibrated"] = "failed"
        say(f"{row['name']}: did not run with a new calibration, {e}")
        return False
    return True


def measure(row: dict, args: argparse.Namespace, root: Path, facts: dict) -> None:
    """All numbers of one model, into row; what was measured before a stop is kept."""
    name = row["name"]
    row["swap"] = [swap_or_none()]
    try:
        try_again = False
        with loaded(row, args, root, facts) as engine:
            row["ratio"] = warm_up(engine, row, facts)
            if SETUPS[name]["dense"] and row["neural"] in NEURAL_RETRY:
                try_again = flag_exists(RECALIBRATE)
                row["recalibrated"] = "no" if try_again else "no_flag"
            if not try_again:
                series(engine, row, args)
        if try_again and not recalibrated(row, args, root, facts):
            with loaded(row, args, root, facts) as engine:
                row["ratio"] = warm_up(engine, row, facts)
                series(engine, row, args)
    except Stopped as e:
        row["stop"], row["stop_word"] = str(e), e.word
        say(f"{name}: stopped, {e}")
    except Interrupted:
        row["stop"] = row["stop_word"] = "interrupted"
    row["swap"].append(swap_or_none())


def table_cache(
    row: dict, ratio: float, args: argparse.Namespace, root: Path, facts: dict
) -> bool:
    """The 55K prompt once on a fresh load, with one value of --ple-file-cache: how the engine reads the
    n-gram table that stays on the disk. False: do not load this model again."""
    try:
        with loaded(row, args, root, facts, TABLE_CACHE, row["value"]) as engine:
            warm_up(engine, row, facts)
            tokens, label = SIZES[1]
            say(f"thinkingcap: reading {label} tokens")
            text = prompt(tokens, ratio, "table")
            greedy = {**engine.setup["sampling"], "temperature": 0}
            engine.watch(
                lambda: engine.ask(text, OUTPUT_TOKENS, greedy),
                REQUEST_LIMIT_S,
                lambda r: row.update(cold=r),
            )
            look_after_read(engine, row, args)
    except Stopped as e:
        row["stop"], row["stop_word"] = str(e), e.word
        say(f"thinkingcap: stopped, {e}")
        return isinstance(e, Ended)
    except Interrupted:
        row["stop"] = "interrupted"
    return True


def new_row(name: str, **more: object) -> dict:
    row = {"name": name, "neural": "-", "recalibrated": "no", "stop": "none"}
    return {**row, "stop_word": "none", "sizes": [], "tables": [], **more}


def save_result(root: Path, facts: dict, row: dict) -> None:
    """The cold reads of one model as a small file, from which setup-qwen4-local.sh works out its
    limits. Like the block it holds numbers and fixed words only. That the model does not fit is always
    written. Any other run without all sizes replaces no older result, and Ctrl-C writes nothing."""
    colds = [(s["label"], s.get("cold")) for s in row["sizes"]]
    reads = [
        {"size": label, "read_tps": round(c["prompt"] / max(c["read_s"], 1e-3), 1)}
        for label, c in colds
        if c and not not_cold(c)
    ]
    path, word = root / RESULTS[row["name"]], row["stop_word"]
    if word not in NO_FIT:
        whole = word == "none" and any(r["size"] == SIZES[-1][1] for r in reads)
        if not reads or word == "interrupted" or (path.exists() and not whole):
            return
    data = {
        "schema": 1,
        "model": row["name"],
        "chip": facts["chip"],
        "memory_gb": facts["memory_gb"],
        "splash": facts["engine"],
        "peak_gib": round(row["peak"]["footprint"] / GIB, 3),
        "stop": word,
        "cold_reads": reads,
    }
    try:
        part_of(path).write_text(json.dumps(data, indent=1) + "\n")
        os.replace(part_of(path), path)
    except OSError:
        say(f"{row['name']}: the result file could not be written")


def measure_all(
    args: argparse.Namespace, root: Path, facts: dict, results: list[dict]
) -> None:
    """One model after the other, each with its own block as soon as it is done."""
    for name in args.setups:
        row = new_row(name)
        results.append(row)
        measure(row, args, root, facts)
        save_result(root, facts, row)
        if SIGNALS.raised:
            raise Interrupted
        # Extra, after the model's own numbers, so a failure here costs none of them.
        if name == "thinkingcap" and row["stop"] == "none" and flag_exists(TABLE_CACHE):
            for value in ("off", "on"):  # off first: it leaves less in the file cache
                row["tables"].append(new_row(name, value=value))
                table = row["tables"][-1]
                again = table_cache(table, row["ratio"], args, root, facts)
                # The setup runs with "on": that it does not fit then must reach the installer.
                if value == "on" and table["stop_word"] in NO_FIT:
                    old, new = row["peak"], table.get("peak", {})
                    peak = {k: max(v, new.get(k, 0)) for k, v in old.items()}
                    word = table["stop_word"]
                    save_result(root, facts, {**row, "stop_word": word, "peak": peak})
                if SIGNALS.raised:
                    raise Interrupted
                if not again:
                    break
        show(facts, row)


# --- the block ---
def num(value: object, digits: int = 1) -> str:
    return f"{value:.{digits}f}" if isinstance(value, (int, float)) else "-"


def pair(values: list | None, digits: int, unit: float = 1) -> str:
    a, b = [*(values or []), None, None][:2]
    return "/".join("-" if v is None else num(v / unit, digits) for v in (a, b))


def line(**values: object) -> str:
    return " ".join(f"{k}={str(v).replace(' ', '_')}" for k, v in values.items())


def show(facts: dict, row: dict) -> None:
    """Prints the block of one model, once."""
    with SIGNALS.hold():
        if not row.get("shown"):
            row["shown"] = True
            say("Copy the lines from here:")
            print(block(facts, row), flush=True)


def loads(row: dict) -> str:
    """Seconds of every load of this row, in order."""
    return "/".join(num(s) for s in row.get("loads", [])) or "-"


def read_part(cold: dict) -> dict:
    """The first read; no speed when a part of it came from the cache."""
    cached, seconds = cold.get("cached"), cold.get("read_s")
    if cached is None or not_cold(cold):
        seconds = None
    speed = cold["prompt"] / max(seconds, 1e-3) if seconds is not None else None
    return {
        "prompt": cold.get("prompt", "-"),
        "cached": "-" if cached is None else cached,
        "read_s": num(seconds, 2),
        "read_tps": num(speed),
    }


def block(facts: dict, r: dict) -> str:
    """The numbers of one model to copy. Every line is key=value; a test keeps this format as it is."""
    head = line(
        chip=facts["chip"].replace(" ", "-"),
        gpu_cores=facts.get("gpu_cores", "-"),
        memory_gb=facts["memory_gb"],
        macos=facts["macos"],
        splash=facts["engine"],
    )
    peak = r.get("peak", {})
    gib = {
        k: num(peak[k] / GIB, 2) if k in peak else "-"
        for k in ("footprint", "wired", "resident", "wired_rise")
    }
    rows = r.get("table_rows")
    out = [
        "----- qwen4 speed check v1 -----",
        head,
        line(
            model=r["name"],
            load_s=loads(r),
            context=r.get("context") or "-",
            neural=r["neural"],
            recalibrated=r["recalibrated"],
            thermal=r.get("thermal", "-"),
            table_rows="-" if rows is None else rows,
            peak_gib=gib["footprint"],
            wired_gib=gib["wired"],
            resident_gib=gib["resident"],
            wired_rise_gib=gib["wired_rise"],
            file_gib=pair(r.get("last", {}).get("file"), 2, GIB),
            swap_mb=pair(r.get("swap"), 0),
            stop=r["stop"],
        ),
    ]
    for s in r["sizes"]:
        c, a = s.get("cold"), s.get("again") or {}
        if not c:
            continue
        out.append(
            line(
                size=s["label"],
                **read_part(c),
                write_tps=num(c["write_tps"]),
                write_by=c["write_by"],
                out=f"{c['output']}/{a.get('output', '-')}",
                again_cached=a.get("cached", "-"),
                again_read_s=num(a.get("read_s"), 2),
                again_write_tps=num(a.get("write_tps")),
                draft=pair([c["draft"], a.get("draft")], 2),
            )
        )
    for t in r["tables"]:
        last, rows = t.get("last", {}), t.get("table_rows")
        out.append(
            line(
                table_cache=t["value"],
                load_s=loads(t),
                **read_part(t.get("cold") or {}),
                table_rows="-" if rows is None else rows,
                file_gib=pair(last.get("file"), 2, GIB),
                compressed_gib=pair(last.get("compressed"), 2, GIB),
                swap_mb=pair(last.get("swap"), 0),
                stop=t["stop"],
            )
        )
    return "\n".join([*out, "----- end -----"])


# --- main ---
def options() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Measure reading and writing speed of two candidate models on a 36 GB Mac."
    )
    ap.add_argument("--yes", action="store_true", help="download without asking")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="do every check and show the plan; write nothing, start nothing",
    )
    ap.add_argument(
        "--remove",
        action="store_true",
        help="delete the download folder this script made",
    )
    ap.add_argument(
        "--only",
        choices=list(SETUPS),
        help="measure one model; qwen4 is the installed one, without a download",
    )
    ap.add_argument(
        "--baseline",
        action="store_true",
        help="also measure the installed Qwen4 model (36gb-tight settings, no download)",
    )
    ap.add_argument("--dir", type=Path, help=f"download folder (default: ~/{FOLDER})")
    ap.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"port on 127.0.0.1 (default: {DEFAULT_PORT})",
    )
    ap.add_argument("--skip-power-check", action="store_true", help="for a desktop Mac")
    ap.add_argument(
        "--other-version",
        action="store_true",
        help=f"measure with a Splash version other than {ENGINE_VERSION}",
    )
    ap.add_argument(
        "--keep-log",
        action="store_true",
        help="keep the engine's log in the download folder; it holds local paths, do not share it",
    )
    args = ap.parse_args()
    if not 1024 <= args.port <= 65535:
        ap.error("--port must be from 1024 to 65535")
    args.setups = [args.only] if args.only else ["glimmer", "thinkingcap"]
    if args.baseline and "qwen4" not in args.setups:
        args.setups.append("qwen4")
    return args


def show_plan(
    args: argparse.Namespace, root: Path, rows: list[dict], facts: dict
) -> None:
    print(f"Folder: {shown(root)}")
    for r in rows:
        state = "there" if size_of(place(root, r)) == r["size"] else "to download"
        print(
            f"  {r['size'] / GIB:6.2f} GiB  {state}  {r['repo']}@{r['revision'][:12]}  {r['path']}"
        )
    print(
        f"To download: {facts['to_download'] / GIB:.1f} GiB. Free disk: {facts['disk_free'] / GIB:.1f} GiB."
    )
    for name in args.setups:
        argv = command(name, root, facts["models"], args.port)
        print(
            f"Run {name}: splash "
            + " ".join(shown(Path(a)) if a.startswith("/") else a for a in argv)
        )
    print("Dry run: nothing was written or started.")


def confirm(args: argparse.Namespace, facts: dict) -> None:
    if not facts["to_download"]:
        return
    say(
        f"Download: {facts['to_download'] / GIB:.1f} GiB from huggingface.co. Free disk now: {facts['disk_free'] / GIB:.1f} GiB."
    )
    if args.yes:
        return
    if not sys.stdin or not sys.stdin.isatty():
        raise Refused(
            "nothing was downloaded. Add --yes to download without a question."
        )
    print("Type yes to download: ", end="", file=sys.stderr, flush=True)
    if sys.stdin.readline().strip().lower() != "yes":
        raise Refused("nothing was downloaded.")


def main() -> int:
    args = options()
    root = Path(os.path.abspath((args.dir or home() / FOLDER).expanduser()))
    SIGNALS.install()
    results: list[dict] = []
    facts: dict = {}
    try:
        if args.remove:
            remove(root)
            return 0
        rows = files_of(args.setups)
        facts = preflight(args, root, rows)
        if args.dry_run:
            show_plan(args, root, rows, facts)
            return 0
        confirm(args, facts)
        make_folder(root)
        with locked(root), awake():
            download(root, rows)
            say(
                "Measuring. On a laptop this can take 30 minutes or more. Leave the Mac alone and the lid open. Ctrl-C stops it."
            )
            measure_all(args, root, facts, results)
    except (Refused, Stopped) as e:
        say(f"STOP: {e}")
        return 1
    except Interrupted:
        say("Interrupted.")
        return 130
    except Exception as e:  # noqa: BLE001  (a traceback would print local paths)
        tb = e.__traceback__
        while tb and tb.tb_next:
            tb = tb.tb_next
        say(
            f"STOP: unexpected {type(e).__name__} at line {tb.tb_lineno if tb else '?'}."
        )
        return 1
    finally:
        SIGNALS.held += 1  # from here a signal no longer cuts anything short
        if Engine.active:
            Engine.active.stop()
        for r in results:
            show(facts, r)
    if Engine.stuck:
        say(
            f"STOP: the model server of this speed check still runs. Stop it with: kill {Engine.stuck_pids}"
        )
        return 1
    # The setup runs with the table cache "on". The extra read with "off" is only for comparison.
    rows = [x for r in results for x in (r, *r["tables"]) if x.get("value") != "off"]
    return 1 if any(x["stop"] != "none" for x in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
