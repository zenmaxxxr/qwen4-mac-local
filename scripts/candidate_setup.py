#!/usr/bin/env python3
"""Files, engine flags and limits of the two candidate setups, for setup-qwen4-local.sh.

speed-check.py holds the pinned files and the engine flags. This script reads them
from there, so there is no second copy that can drift. Python 3.9+, standard library.

  candidate_setup.py default                 the name that is installed when none is given
  candidate_setup.py settings NAME --dir DIR [--read-speed N] [--speed-file FILE]   NAME|VALUE lines for the installer
  candidate_setup.py plan NAME --dir DIR [--no-download]   looks only, checks no sha256; fails when the install would
  candidate_setup.py fetch NAME --dir DIR    download what is missing, check every sha256
  candidate_setup.py verify NAME --dir DIR   check every sha256, download nothing
  candidate_setup.py fit NAME [--dir DIR]    prints nothing; fails when the speed check's result says "did not fit"

DIR is the speed check's own folder, so a model that was measured is not downloaded again.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import shlex
import sys
from contextlib import suppress
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent


def load_speed_check():
    spec = importlib.util.spec_from_file_location(
        "speed_check", HERE / "speed-check.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["speed_check"] = module
    spec.loader.exec_module(module)
    return module


sc = load_speed_check()

# --- the limits: every number of the formula ---
FIRST_TIMEOUT_S = 600  # omp's wait for the first token starts here,
TIMEOUT_STEP_S = 300  # goes up in these steps,
LAST_TIMEOUT_S = 1200  # and not further
TIMEOUT_SHARE = Fraction("0.8")  # a cold read may use this part of the wait
ROOM_TOKENS = 22_000  # a request can be this much longer than the shrink point,
ROOM_FACTOR = Fraction("1.22")  # or this many times as long
LOWEST_POINT = 60_000  # below this the setup is of no use
DEFAULT_LEAST_POINT = 75_000  # below this a measured default is not installed unasked
HIGHEST_POINT = 180_000  # the aim: the wait is made longer until the point is this high
POINT_STEP = 1_000
ASSUMED_POINT_STEP = 10_000  # coarser because the speed is only assumed

MAX_TOKENS = 65_536  # per answer; thinking level xhigh needs that much
KEEP_TASK = HERE.parent / "addons" / "keep-task.ts"
KEEP_TASK_SHA256 = "08fe8d03aab13c122ce541e0cd180de6fce385e4327b903dcf0390cb6f3513ed"


class Candidate(NamedTuple):
    title: str
    draft: str
    assumed_speed: int  # tokens/s of a long cold read, for this class of Mac


CANDIDATES = {
    "glimmer": Candidate("Muse Glimmer 1.5 30B", "INT4 assistant", 170),
    "thinkingcap": Candidate("ThinkingCap-Qwen4-35B-A3B", "DFlash2", 700),
}
DEFAULT_PROFILE = "glimmer"  # set when the default is chosen

# Engine flag -> variable of the installer.
FLAG_NAMES = {
    "--kv-format": "KV_FORMAT",
    "--activations": "ACTIVATIONS",
    "--max-context": "MAX_CONTEXT",
    "--max-memory": "MAX_MEMORY",
    "--max-concurrent-requests": "MAX_IN_FLIGHT",
    "--verify-rows": "VERIFY_ROWS",
    "--decode-gap": "DECODE_GAP",
    "--idle-release": "IDLE_RELEASE",
    "--ple-file-cache": "PLE_FILE_CACHE",
    "--strict-thinking": "STRICT_THINKING",
    "--expert-memory": "EXPERT_MEMORY",
    "--expert-file-cache": "EXPERT_FILE_CACHE",
}
# The generated start script always has these.
ALWAYS = {"--no-webui", "--offline", "--language-only", "--persistent-cache"}
# The start script sets the address itself; the shutdown timeout is for measuring only.
NOT_TAKEN = {"--host", "--shutdown-timeout"}


def say(level: str, text: str) -> None:
    print(f"[{level}] {text}", file=sys.stderr, flush=True)


# --- settings ---
def engine_flags(name: str) -> dict[str, str]:
    """The flags of the speed check as installer variables. A flag this script does not know stops it."""
    words = [*sc.COMMON, *sc.SETUPS[name]["flags"]]
    found, always = dict.fromkeys(FLAG_NAMES.values(), ""), set()
    while words:
        flag = words.pop(0)
        if flag in ALWAYS:
            always.add(flag)
        elif flag in FLAG_NAMES:
            found[FLAG_NAMES[flag]] = words.pop(0)
        elif flag in NOT_TAKEN:
            words.pop(0)
        else:
            raise sc.Refused(
                f"the installer does not know the engine flag {flag} of speed-check.py."
            )
    if always != ALWAYS:
        raise sc.Refused(
            f"speed-check.py no longer sets {' '.join(sorted(ALWAYS - always))}."
        )
    return found


def shrink_point(timeout: int, speed: Fraction, step: int = POINT_STEP) -> int:
    """The largest context, in full steps, whose request can still be read cold in time."""
    cold = TIMEOUT_SHARE * timeout * speed
    point = min(cold - ROOM_TOKENS, cold / ROOM_FACTOR)
    return min(HIGHEST_POINT, int(point // step) * step)


def limits(speed: Fraction, step: int = POINT_STEP) -> tuple[int, int]:
    """(shrink point in tokens, first-token timeout in seconds): the shortest wait that allows the
    highest point, else the longest wait and the point it allows."""
    timeout = FIRST_TIMEOUT_S
    while (
        point := shrink_point(timeout, speed, step)
    ) < HIGHEST_POINT and timeout < LAST_TIMEOUT_S:
        timeout += TIMEOUT_STEP_S
    return point, timeout


class Speed(NamedTuple):
    tps: Fraction
    source: str  # measured, given or assumed
    note: str

    @property
    def step(self) -> int:
        return ASSUMED_POINT_STEP if self.source == "assumed" else POINT_STEP


def number(value: object) -> Fraction | None:
    """A plain speed in tokens/s, or None."""
    text = str(value)
    if isinstance(value, bool) or not re.fullmatch(r"\d{1,6}(\.\d{1,6})?", text):
        return None
    speed = Fraction(text)
    return speed if 0 < speed <= 100_000 else None


def shown(speed: Fraction) -> str:
    return f"{float(speed):.1f}".replace(".0", "") + " tokens/s"


def usual_folder(root: Path) -> bool:
    return root.resolve() == (sc.home() / sc.FOLDER).resolve()


def measure_command(name: str, root: Path) -> str:
    """The command that measures this model; it reuses the files in root."""
    text = f"python3 {sc.shown(HERE / 'speed-check.py')} --only {name}"
    return text if usual_folder(root) else f"{text} --dir {shlex.quote(str(root))}"


def install_command(name: str, root: Path, speed_file: Path | None = None) -> str:
    """The command that installs this model by its name."""
    if usual_folder(root):
        text = f"bash {sc.shown(HERE / 'laptop-setup.sh')} {name}"
    else:
        text = f"bash {sc.shown(HERE / 'setup-qwen4-local.sh')} --profile {name} --model-dir {shlex.quote(str(root))}"
    return f"{text} --speed-file {shlex.quote(str(speed_file))}" if speed_file else text


def assumed(name: str) -> Speed:
    speed = Fraction(CANDIDATES[name].assumed_speed)
    return Speed(
        speed, "assumed", f"{shown(speed)}, assumption, not measured on this Mac"
    )


class Unusable(Exception):
    """Why a result file does not count."""


def engine_version() -> str:
    """The Splash version that a result must be from: the one that is installed now."""
    return sc.splash_version() or sc.ENGINE_VERSION


def measured(name: str, root: Path, path: Path, how: str = "") -> Speed:
    """The slowest cold read of the largest size in a result file of the speed check.
    A result of this Mac and this Splash version that says the model does not fit refuses the install."""
    unusable = Unusable(f"cannot be read as a result for {name}")
    try:
        if not path.is_file():
            raise unusable
        data = json.loads(path.read_text())
        mac = (data["chip"], data["memory_gb"])
        peak, stop, engine = data["peak_gib"], data["stop"], data["splash"]
        if data["schema"] != 1 or data["model"] != name or stop not in sc.STOP_WORDS:
            raise unusable
        if type(peak) not in (int, float) or not math.isfinite(peak) or peak <= 0:
            raise unusable
        reads = []
        for r in data["cold_reads"]:
            size, tps = re.fullmatch(r"([0-9]+)K", r["size"]), r["read_tps"]
            speed = number(tps) if type(tps) in (int, float) else None
            if not size or not speed:
                raise unusable
            reads.append((int(size[1]), speed))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
        raise unusable from None
    if mac != (sc.chip_name(), round(sc.memory_bytes() / sc.GIB)):
        raise Unusable("is from another Mac")
    if engine != engine_version():
        raise Unusable("is from another Splash version")
    if stop in sc.NO_FIT or peak > sc.MEMORY_LIMIT_GIB:
        other = next(n for n in CANDIDATES if n != name)
        raise sc.Refused(
            f"{name} did not fit on this Mac beside what was open when the speed check measured it: "
            f"{sc.NO_FIT.get(stop, sc.NO_FIT['memory'])}. The engine's highest memory was {peak:.1f} GiB. "
            f"A speed given by hand does not change that. Nothing was changed."
            f"\n  Close apps and measure it again: {measure_command(name, root)}"
            f"\n  Or install the other one: {install_command(other, root)}"
        )
    if stop != "none":
        raise Unusable("is from a speed check that stopped early")
    # The speed of a smaller read would be too good for a long conversation.
    largest, planned = max((size for size, _ in reads), default=0), sc.SIZES[-1][1]
    if f"{largest}K" != planned:
        raise Unusable(f"has no cold read of {planned} tokens")
    slowest = min(speed for size, speed in reads if size == largest)
    return Speed(
        slowest,
        "measured",
        f"{shown(slowest)}, measured on this Mac by the speed check ({planned} cold read{how})",
    )


def result_of(
    name: str, root: Path, path: Path, how: str = ""
) -> tuple[Speed | None, str]:
    """(the speed in a result file, "") or (None, why the file is of no use)"""
    try:
        return measured(name, root, path, how), ""
    except Unusable as e:
        return None, str(e)


def fits(name: str, root: Path) -> bool:
    """False when the result in the speed check's folder would refuse an install."""
    try:
        result_of(name, root, root / sc.RESULTS[name])
    except sc.Refused:
        return False
    return True


def remembered(line: str | None) -> Speed | None:
    """The speed of the installed setup, if it was given with an option. For --update-profile."""
    kinds = r"given with --read-speed|measured .*, --speed-file\)"
    m = re.fullmatch(rf"([0-9.]+) tokens/s, ({kinds})", line or "")
    speed = number(m[1]) if m else None
    return Speed(speed, m[2].split()[0], line) if speed else None


def read_speed(
    name: str,
    root: Path,
    given: str | None = None,
    speed_file: Path | None = None,
    earlier: str | None = None,
    ignore_result: bool = False,
) -> Speed:
    """The first of: the number given now, the file named now, the found file, what the installed
    setup was given, the assumption. A named file that is of no use stops; a found one is left out.
    Fit is another question than speed: every result is read, and one that says "did not fit" stops.
    With ignore_result the found file is not read: it is about to be measured again."""
    path = root / sc.RESULTS[name]
    found, found_fault = None, ""
    if os.path.lexists(path) and not ignore_result:
        found, found_fault = result_of(name, root, path)
    named, named_fault = None, ""
    if speed_file is not None:
        named, named_fault = result_of(name, root, speed_file, ", --speed-file")
    if given is not None:
        speed = number(given)
        if speed is None:
            raise sc.Refused("--read-speed must be a number of tokens per second.")
        return Speed(speed, "given", f"{shown(speed)}, given with --read-speed")
    if named_fault:
        raise sc.Refused(
            f"the file given with --speed-file ({sc.shown(speed_file)}) {named_fault}. Nothing was changed."
        )
    if named:
        return named
    if found_fault:
        say(
            "WARN",
            f"The speed check's result ({sc.shown(path)}) {found_fault}, so it is not used.",
        )
    return found or remembered(earlier) or assumed(name)


def silent_minutes(speed: Fraction, point: int) -> int:
    """How long the longest request at this shrink point takes to read cold, rounded up."""
    longest = max(point + ROOM_TOKENS, point * ROOM_FACTOR)
    return math.ceil(longest / speed / 60)


def why(read: Speed, point: int, timeout: int) -> str:
    """One plain sentence, and one more when the wait had to be made longer."""
    cold = int(TIMEOUT_SHARE * timeout * read.tps)
    text = (
        f"at {shown(read.tps)} this Mac reads about {cold:,} tokens in 80% of the first-token timeout of {timeout} s, "
        f"so with a shrink point of {point:,} tokens even a full cold read ends in time."
    )
    if timeout > FIRST_TIMEOUT_S:
        first = shrink_point(FIRST_TIMEOUT_S, read.tps, read.step)
        text += f" With {FIRST_TIMEOUT_S} s the point would be only {first:,}."
    return text


def check_point(
    name: str,
    root: Path,
    speed: Speed,
    speed_file: Path | None = None,
    by_default: bool = False,
) -> tuple[int, int]:
    """The limits, or a stop when they are too low. A default that nobody asked for by name stops
    earlier, but only on a measured speed."""
    point, timeout = limits(speed.tps, speed.step)
    unasked = by_default and speed.source == "measured"
    other = next(n for n in CANDIDATES if n != name)
    switch = f"\n  To install the other one: {install_command(other, root)}"
    if point < LOWEST_POINT:
        raise sc.Refused(
            f"{name} is too slow on this Mac for this setup: at {shown(speed.tps)} even a first-token timeout of "
            f"{timeout} s allows a shrink point of only {max(point, 0):,} tokens, and {LOWEST_POINT:,} is the least. "
            "Nothing was changed." + (switch if unasked else "")
        )
    if unasked and point < DEFAULT_LEAST_POINT:
        raise sc.Refused(
            f"this Mac reads {shown(speed.tps)} with {name}, the default (measured). That gives a shrink point of "
            f"{point:,} tokens, and without a name the default is installed only from {DEFAULT_LEAST_POINT:,} up. "
            f"Nothing was changed.{switch}\n  To install {name} anyway: {install_command(name, root, speed_file)}"
        )
    return point, timeout


def settings(
    name: str,
    root: Path,
    given: str | None = None,
    speed_file: Path | None = None,
    earlier: str | None = None,
    by_default: bool = False,
    self_test: bool = False,
    ignore_result: bool = False,
) -> dict[str, object]:
    data = KEEP_TASK.read_bytes() if KEEP_TASK.is_file() else b""
    if hashlib.sha256(data).hexdigest() != KEEP_TASK_SHA256:
        raise sc.Refused(
            "addons/keep-task.ts is missing or changed. Get a clean copy of this repo."
        )
    if self_test:  # only asks the installed server; the limits play no part
        speed = Speed(Fraction(1000), "given", "self-test")
    else:
        speed = read_speed(name, root, given, speed_file, earlier, ignore_result)
    point, timeout = check_point(name, root, speed, speed_file, by_default)
    setup, text = sc.SETUPS[name], CANDIDATES[name]
    sampling = setup["sampling"]
    return {
        **engine_flags(name),
        "MAX_CACHE_DISK": f"{setup['cache_gib']}G",
        "SERVED_MODEL_ID": setup["id"],
        "MODEL_TITLE": text.title,
        "DRAFT_TITLE": text.draft,
        "BASE_SUBPATH": f"files/{name}/{setup['model']}",
        "DRAFT_SUBPATH": f"files/{name}/{setup['draft']}",
        "TEMPERATURE": sampling["temperature"],
        "TOP_P": sampling["top_p"],
        "TOP_K": sampling["top_k"],
        "DEFAULT_THINKING_LEVEL": setup["effort"],
        "MAX_TOKENS": MAX_TOKENS,
        "COMPACTION_THRESHOLD_TOKENS": point,
        "FIRST_EVENT_TIMEOUT_S": timeout,
        "READ_SPEED_SOURCE": speed.source,
        "READ_SPEED_NOTE": speed.note,
        "LIMITS_WHY": why(speed, point, timeout),
        "SILENT_MINUTES": silent_minutes(speed.tps, point),
        "MEASURE_COMMAND": measure_command(name, root),
        "KEEP_TASK_SRC": KEEP_TASK,
    }


# --- files ---
def strangers(root: Path, name: str, rows: list[dict]) -> list[str]:
    """Files beside the pinned ones, where the engine would read them."""
    base = root / "files" / name
    known = {sc.place(root, r) for r in rows}
    return sorted(
        str(p.relative_to(base)).encode("ascii", "replace").decode()
        for p in base.rglob("*")
        if p.name != ".DS_Store"
        and (p.is_symlink() or not p.is_dir())
        and p not in known
        and (base / "blobs") not in p.parents
    )


def problems(
    root: Path, name: str, rows: list[dict], download: bool, hashes: bool
) -> list[str]:
    """Why the install would stop at the model files. Looks only; deletes nothing."""
    where = sc.shown(root)
    if os.path.lexists(root) and not sc.is_ours(root):
        return [
            f"{where} was not made by the speed check or this installer. Choose another folder with --model-dir."
        ]
    if n := sc.wrong_links(root, rows):
        return [
            f"{n} files in {where} are from another version or were changed. "
            f"Move {where} away, then run this again."
        ]
    bad = [
        f"{name}/{p} is not in the pinned list, and the engine reads that folder. Move it out."
        for p in strangers(root, name, rows)
    ]
    if sc.in_use(root):
        bad.append("a speed check or another install is using the model folder now.")
    for r in rows:
        there = sc.size_of(sc.blob_of(root, r)) == r["size"]
        label = f"{name}/{r['dest']}"
        if not download and sc.size_of(sc.place(root, r)) != r["size"]:
            bad.append(
                f"{label} is missing or has the wrong size, and this run downloads nothing."
            )
        elif hashes and there:
            say("INFO", f"Checking the sha256 of {label}")
            if sc.sha256(sc.blob_of(root, r)) != r["sha256"]:
                bad.append(f"{label} has the wrong sha256.")
    todo = sc.missing_bytes(root, rows) if download else 0
    need, free = todo / sc.GIB + sc.spare_gib([name]), sc.disk_free(root) / sc.GIB
    if todo and free < need:
        bad.append(
            f"free disk is {free:.1f} GiB; {need:.1f} GiB is needed ({todo / sc.GIB:.1f} to download, {sc.spare_gib([name])} spare)."
        )
    return bad


def plan(root: Path, name: str, rows: list[dict], download: bool) -> int:
    for r in rows:
        there = sc.size_of(sc.blob_of(root, r)) == r["size"]
        state = "there" if there else "to download" if download else "MISSING"
        print(
            f"  {r['size'] / sc.GIB:6.2f} GiB  {state}  {r['repo']}@{r['revision'][:12]}  {r['path']}"
        )
    todo = sc.missing_bytes(root, rows)
    print(
        f"  To download: {todo / sc.GIB:.1f} GiB" + ("" if download else " (not now)")
    )
    bad = problems(root, name, rows, download, False)
    for line in bad:
        say("ERROR", line)
    return 1 if bad else 0


def fetch(root: Path, name: str, rows: list[dict]) -> None:
    """Download and check. When not one file arrived, the folders it made go again."""
    if bad := problems(root, name, rows, True, False):
        raise sc.Refused(" ".join(bad))
    fresh = not os.path.lexists(root)
    made = [p for p in root.parents if not p.exists()]  # the nearest first
    try:
        sc.make_folder(root)
        with sc.locked(root), sc.awake():
            sc.download(root, rows)
    except BaseException:
        kept = (p for p in (root / "files").rglob("*") if not p.is_symlink())
        if fresh and sc.is_ours(root) and not any(p.is_file() for p in kept):
            with suppress(sc.Refused, OSError):  # the first error is the one to show
                sc.remove(root)
                for p in made:
                    p.rmdir()
        raise


def options() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Part of setup-qwen4-local.sh: files, flags and limits of the candidate setups."
    )
    ap.add_argument(
        "action", choices=["default", "settings", "plan", "fetch", "verify", "fit"]
    )
    ap.add_argument("name", choices=list(CANDIDATES), nargs="?")
    ap.add_argument("--dir", type=Path)
    ap.add_argument("--read-speed")
    ap.add_argument("--speed-file")
    ap.add_argument("--earlier", help="the read speed line of the installed setup")
    ap.add_argument(
        "--by-default", action="store_true", help="the user gave no setup name"
    )
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument(
        "--ignore-result",
        action="store_true",
        help="do not read the result in the speed check's folder",
    )
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args()
    if args.action == "fit" and not args.dir:
        args.dir = sc.home() / sc.FOLDER
    if args.action != "default" and not (args.name and args.dir):
        ap.error("a setup name and --dir are needed")
    return args


def main() -> int:
    args = options()
    if args.action == "default":
        print(DEFAULT_PROFILE)
        return 0
    root = Path(os.path.abspath(args.dir))
    if args.action == "fit":
        return 0 if fits(args.name, root) else 1
    rows = sc.files_of([args.name])
    sc.SIGNALS.install()
    try:
        if args.action == "settings":
            file = args.speed_file and Path(
                os.path.abspath(os.path.expanduser(args.speed_file))
            )
            found = settings(
                *(args.name, root, args.read_speed, file),
                *(args.earlier, args.by_default, args.self_test, args.ignore_result),
            )
            for key, value in found.items():
                print(f"{key}|{value}")
        elif args.action == "plan":
            return plan(root, args.name, rows, not args.no_download)
        elif args.action == "fetch":
            fetch(root, args.name, rows)
        elif bad := problems(root, args.name, rows, False, True):
            raise sc.Refused(" ".join(bad))
        if args.action in ("fetch", "verify"):
            say("INFO", f"sha256 OK: {len(rows)} files of {args.name}")
    except (sc.Refused, sc.Stopped) as e:
        say("ERROR", str(e))
        return 1
    except sc.Interrupted:
        say("ERROR", "Interrupted.")
        return 130
    except OSError as e:
        say("ERROR", f"the model folder cannot be used: {e.strerror}.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
