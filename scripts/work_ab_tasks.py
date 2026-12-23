"""The 15 made-up tasks of work-ab.py, each with its hidden checks. Python 3.9+, standard library.

Nothing here comes from a real system: every name, log line and plan is invented. The agent gets only
`files` and `prompt`. The checks stay in the process of work-ab.py; code of the agent runs in a child
that gets the inputs and never the right answers, so it cannot pass itself. The reference solutions
are in tests/work_ab_solutions.py.
"""

from __future__ import annotations

import json
import os
import re
import stat
import sys
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

TASK_SET = 1  # goes up when a task or a check changes, so old and new results are never summed
MAX_ANSWER = 200_000  # bytes read of a file the agent wrote


class Task(NamedTuple):
    id: str
    kind: str
    files: dict
    prompt: str
    grade: Callable  # (folder, box) -> list[bool]; box runs commands and makes folders
    checks: int
    role: str = "default"  # the omp role whose thinking level the task uses


RULES = (
    " Work only in this folder. Python code must run on Python 3.9 with the standard library only."
    " Check your work once, then stop."
)


# --- helpers of the checks ---
def text_of(path: Path) -> str:
    """A file the agent wrote; empty when it is missing, a link, a pipe, too big or not text."""
    try:
        f = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with open(f, encoding="utf-8", newline=None) as file:
            st = os.fstat(f)
            return file.read() if stat.S_ISREG(st.st_mode) and st.st_size <= MAX_ANSWER else ""
    except (OSError, ValueError):
        return ""


def same(got: object, want: object) -> bool:
    """Equal as JSON values. True is not 1, and 1.0 is 1."""
    if isinstance(got, bool) or isinstance(want, bool):
        return got is want
    if isinstance(got, dict) and isinstance(want, dict):
        return got.keys() == want.keys() and all(same(got[k], want[k]) for k in want)
    if isinstance(got, list) and isinstance(want, list):
        return len(got) == len(want) and all(map(same, got, want))
    return got == want


# The agent's own prints go to stderr, so they do not mix with the results.
PRELUDE = """
import json, os, sys
out = os.fdopen(os.dup(1), "w")
os.dup2(2, 1)
sys.path.insert(0, sys.argv[1])
cases = json.loads(sys.stdin.read())
def answer(f):
    try:
        value = f()
    except (Exception, SystemExit) as e:
        value = {"raised": type(e).__name__}
    out.write(json.dumps(value, default=repr) + "\\n")
    out.flush()
"""


def in_child(box, folder: Path, code: str, inputs: list) -> list:
    """What the child prints for each input: one JSON value per line."""
    cmd = [sys.executable, "-I", "-B", "-c", PRELUDE + code, str(folder)]
    res = box.run(cmd, box.folder(), json.dumps(inputs))
    try:
        return [json.loads(line) for line in res.stdout.splitlines()] if res else []
    except ValueError:
        return []


def matches(got: list, want: list) -> list[bool]:
    return [i < len(got) and same(got[i], w) for i, w in enumerate(want)]


def by_cases(code: str, cases: list) -> Callable:
    """Checks of the form (input, right answer)."""

    def grade(folder: Path, box) -> list[bool]:
        got = in_child(box, folder, code, [c[0] for c in cases])
        return matches(got, [c[1] for c in cases])

    return grade


def by_answer(want: dict) -> Callable:
    """answer.json against the right answer, one check per key. A list of names may have any order."""

    def plain(value: object) -> object:
        return sorted(value, key=json.dumps) if isinstance(value, list) else value

    def grade(folder: Path, box) -> list[bool]:
        try:
            got = json.loads(text_of(folder / "answer.json"))
        except ValueError:
            got = None
        if not isinstance(got, dict):
            return [False] * len(want)
        return [k in got and same(plain(got[k]), plain(v)) for k, v in want.items()]

    return grade


def numbers(seed: int):
    """Made-up numbers that are the same on every machine."""
    while True:
        seed = (seed * 1103515245 + 12345) % 2**31
        yield seed >> 12


# --- Python: one file ---
ARGS_FILE = '''"""Command line of a made-up deploy tool."""


class UsageError(Exception):
    pass


def parse_args(argv: list) -> dict:
    """See the task text."""
    raise NotImplementedError
'''
ARGS_PROMPT = """Implement parse_args in deploy_cli.py. It takes the arguments after the program name and returns
{"env": str, "tags": dict, "timeout": int, "dry_run": bool, "services": list}. Rules:
- Options take their value as `--opt value` or `--opt=value`. Every problem raises UsageError; nothing is printed.
- --env is required: dev, stage or prod.
- --tag KEY=VALUE may be repeated. The value may be empty and may contain "=". The last one of a key wins. An empty key is an error.
- --timeout is a whole number with an optional unit s or m (90, 90s, 2m), in seconds in the result, from 1 to 3600. Default 30.
- --dry-run and --no-dry-run take no value (`--dry-run=x` is an error); the last one wins. Without them dry_run is true only for prod.
- Everything else is a service name. At least one is needed; repeated names count once, in the order of first use.
- After `--` everything is a service name. Before it, any other word that starts with "-" is an error, also a shortened option.
- An option other than --tag, --dry-run and --no-dry-run that is given twice is an error."""
USAGE = {"raised": "UsageError"}


def parsed(env: str, services: list, tags: dict = {}, timeout: int = 30, dry: bool = False) -> dict:
    return {"env": env, "tags": tags, "timeout": timeout, "dry_run": dry, "services": services}


ARGS_CASES = [
    (["--env", "dev", "api"], parsed("dev", ["api"])),
    (["web", "--env=prod", "api", "web"], parsed("prod", ["web", "api"], dry=True)),
    (["--env=prod", "--dry-run", "--no-dry-run", "api"], parsed("prod", ["api"])),
    (
        ["--env=dev", "--tag", "a=1", "--tag=b=x=y", "--tag", "a=", "api"],
        parsed("dev", ["api"], {"a": "", "b": "x=y"}),
    ),
    (["--env=stage", "--timeout=2m", "api"], parsed("stage", ["api"], timeout=120)),
    (["--env=dev", "--timeout", "3600s", "--", "--env", "-x"], parsed("dev", ["--env", "-x"], timeout=3600)),
    *[(["--env=dev", *more, "api"], USAGE) for more in (["--timeout=61m"], ["--timeout=0"], ["--timeout=1h"])],
    *[(["--env=dev", *more, "api"], USAGE) for more in (["--tag==1"], ["--tag=a"], ["--tim=5"], ["--dry-run=yes"])],
    *[(argv, USAGE) for argv in (["api"], ["--env=dev"], ["--env=test", "api"], ["api", "--env"])],
    (["--env=dev", "--env=dev", "api"], USAGE),
]
ARGS_RUN = """
from deploy_cli import parse_args
for c in cases:
    answer(lambda: parse_args(c))
"""

RETRY_FILE = '''"""Calls something that can fail for a short time."""
import time


class Retryable(Exception):
    """A failure that may pass. retry_after: seconds the other side asked to wait, or None."""

    def __init__(self, text="", retry_after=None):
        super().__init__(text)
        self.retry_after = retry_after


def call(fn, *, attempts=5, base=0.5, cap=30.0, deadline=None, sleep=time.sleep, clock=time.monotonic):
    """See the task text."""
    raise NotImplementedError
'''
RETRY_PROMPT = """Implement call in retry.py. It calls fn() and returns its result. Rules:
- Only Retryable is tried again. Any other exception goes to the caller at once.
- fn is called at most `attempts` times. attempts below 1 raises ValueError before the first call.
- The wait after failure number n (from 1) is base * 2 ** (n - 1), at most cap. If the exception has a retry_after
  that is longer than that, wait retry_after instead, even above cap.
- There is no wait after the last attempt; the last Retryable goes to the caller.
- deadline is the time in seconds since call() began, measured with clock(). If a wait would end after it, do not
  wait: raise the last Retryable at once. A wait that ends exactly at the deadline is allowed. None means no deadline.
- Use only the given sleep and clock. Do not call sleep for a wait of 0."""
RETRY_RUN = """
from retry import Retryable, call
for c in cases:
    now, log, steps = [100.0], [], iter(c["steps"])
    def fn():
        kind, value = next(steps)
        log.append("call")
        now[0] += c.get("cost", 0)
        if kind == "ok":
            return value
        raise Retryable("later", value) if kind == "later" else KeyError("broken")
    def sleep(s):
        log.append(s)
        now[0] += s
    def go():
        try:
            end = call(fn, sleep=sleep, clock=lambda: now[0], **c["options"])
        except Exception as e:
            end = type(e).__name__
        return [end, log]
    answer(go)
"""
LATER = ["later", None]
RETRY_CASES = [
    ({"steps": [["ok", 7]], "options": {}}, [7, ["call"]]),
    ({"steps": [LATER, LATER, ["ok", 1]], "options": {}}, [1, ["call", 0.5, "call", 1, "call"]]),
    ({"steps": [LATER] * 9, "options": {"attempts": 3}}, ["Retryable", ["call", 0.5, "call", 1, "call"]]),
    ({"steps": [LATER, ["broken", 0]], "options": {}}, ["KeyError", ["call", 0.5, "call"]]),
    (
        {"steps": [LATER] * 9, "options": {"attempts": 5, "base": 2, "cap": 5}},
        ["Retryable", ["call", 2, "call", 4, "call", 5, "call", 5, "call"]],
    ),
    (
        {"steps": [["later", 9], ["later", 0.1], ["ok", 2]], "options": {"cap": 4, "base": 1}},
        [2, ["call", 9, "call", 2, "call"]],
    ),
    (
        {"steps": [LATER] * 9, "cost": 1, "options": {"base": 1, "deadline": 5}},
        ["Retryable", ["call", 1, "call", 2, "call"]],
    ),
    (
        {"steps": [LATER, LATER, ["ok", 3]], "cost": 0, "options": {"base": 1, "deadline": 3}},
        [3, ["call", 1, "call", 2, "call"]],
    ),
    ({"steps": [["ok", 1]], "options": {"attempts": 0}}, ["ValueError", []]),
    ({"steps": [LATER, ["ok", 4]], "options": {"base": 0}}, [4, ["call", "call"]]),
]

STREAM_FILE = '''"""Adds up request records that come as a mix of JSON and CSV lines."""


def aggregate(lines) -> dict:
    """See the task text."""
    raise NotImplementedError
'''
STREAM_PROMPT = """Implement aggregate in stream.py. lines is any iterable of str, possibly a generator that can be read only once.
Each line is one record, either a JSON object with the keys service, status, ms (more keys are fine) or a CSV row
`service,status,ms` with normal CSV quotes. Rules:
- Skip lines that are empty or only spaces, and lines whose first character after spaces is #.
- service is a non-empty string, status a whole number from 100 to 599, ms a whole number of 0 or more. In JSON both
  must be numbers, not strings or true/false. Spaces around CSV fields do not count. Any other line is bad.
- Return {"bad": count of bad lines, "services": [...]} with one dict per service:
  {"service", "requests", "errors", "total_ms", "max_ms"}; errors counts status 500 and up.
- Sort the services by errors, highest first, then by name."""


def total(service: str, requests: int, errors: int, total_ms: int, max_ms: int) -> dict:
    return dict(service=service, requests=requests, errors=errors, total_ms=total_ms, max_ms=max_ms)


STREAM_CASES = [
    (["", "  ", "# a,200,1", "  # x"], {"bad": 0, "services": []}),
    (
        ['{"service": "api", "status": 200, "ms": 5}\n', "api,503,20\n", " db , 200 , 7 \r\n"],
        {"bad": 0, "services": [total("api", 2, 1, 25, 20), total("db", 1, 0, 7, 7)]},
    ),
    (
        ["b,500,1", "a,500,1", "c,599,1", "c,500,3", "d,499,0"],
        {
            "bad": 0,
            "services": [total("c", 2, 2, 4, 3), total("a", 1, 1, 1, 1), total("b", 1, 1, 1, 1), total("d", 1, 0, 0, 0)],
        },
    ),
    (['"eu, west",200,3', '"say ""hi""",200,4'], {"bad": 0, "services": [total("eu, west", 1, 0, 3, 3), total('say "hi"', 1, 0, 4, 4)]}),
    (["a,200", "a,200,1,2", "a,99,1", "a,600,1", "a,200,-1", "a,200,1.5", ",200,1", "a,x,1"], {"bad": 8, "services": []}),
    (
        ['{"service": "a", "status": "200", "ms": 1}', '{"service": "a", "status": 200, "ms": true}', '{"service": "a"}', '{"service": "", "status": 200, "ms": 1}', '{"service": "a", "status": 200, "ms": 1', "[1]"],
        {"bad": 6, "services": []},
    ),
    (['{"service": "a", "status": 200, "ms": 1, "x": null}', "a,200,2"], {"bad": 0, "services": [total("a", 2, 0, 3, 2)]}),
]
STREAM_RUN = """
from stream import aggregate
for c in cases:
    answer(lambda: aggregate(line for line in c))
"""


# --- Bash ---
BASH_STUB = "#!/usr/bin/env bash\necho 'not written yet' >&2\nexit 99\n"
ROTATE_PROMPT = """Write rotate.sh for macOS bash 3.2: `rotate.sh FILE MAX_BYTES KEEP`.
- If FILE is at least MAX_BYTES big, rotate it: FILE.1 becomes FILE.2 and so on, FILE becomes FILE.1, and a new empty FILE is made.
  Only FILE.1 to FILE.KEEP stay; what would be FILE.(KEEP+1) is deleted. If FILE is smaller, change nothing. Both exit 0.
- Wrong number of arguments, or MAX_BYTES or KEEP not a whole number of 1 or more: exit 64, change nothing.
- FILE is not there or not a regular file: exit 66.
- Only one run at a time per file: make the folder FILE.lock with mkdir. If it is there already, exit 75, change nothing and
  leave it. A run that made it removes it at the end, whatever happens.
- Names can have spaces. Nothing goes to stdout."""


def folder_state(folder: Path) -> dict:
    return {p.name: text_of(p) if p.is_file() else "folder" for p in sorted(folder.iterdir())}


# (arguments, files before, exit code, files after); "folder" makes a folder.
ROTATE_CASES = [
    (["app.log", "5", "3"], {"app.log": "12345"}, 0, {"app.log": "", "app.log.1": "12345"}),
    (["app.log", "6", "3"], {"app.log": "12345", "app.log.1": "x"}, 0, {"app.log": "12345", "app.log.1": "x"}),
    (
        ["app.log", "1", "2"],
        {"app.log": "new", "app.log.1": "one", "app.log.2": "two"},
        0,
        {"app.log": "", "app.log.1": "new", "app.log.2": "one"},
    ),
    (["my app.log", "1", "1"], {"my app.log": "new", "my app.log.1": "old"}, 0, {"my app.log": "", "my app.log.1": "new"}),
    (["app.log", "1", "3"], {"app.log": "a", "app.log.2": "two"}, 0, {"app.log": "", "app.log.1": "a", "app.log.3": "two"}),
    (["app.log", "1", "2"], {"app.log": "a", "app.log.2": "two"}, 0, {"app.log": "", "app.log.1": "a"}),
    (["app.log", "1", "2"], {"app.log": "a", "app.log.lock": "folder"}, 75, {"app.log": "a", "app.log.lock": "folder"}),
    (["gone.log", "1", "2"], {"app.log": "a"}, 66, {"app.log": "a"}),
    (["app.log", "1", "0"], {"app.log": "a"}, 64, {"app.log": "a"}),
    (["app.log", "1x", "2"], {"app.log": "a"}, 64, {"app.log": "a"}),
    (["app.log", "1"], {"app.log": "a"}, 64, {"app.log": "a"}),
]


def bash_ok(script: Path, box) -> bool:
    res = box.run(["/bin/bash", "-n", str(script)], box.folder())
    return res is not None and res.returncode == 0 and text_of(script) != BASH_STUB


def fill(folder: Path, files: dict) -> None:
    for name, text in files.items():
        if text == "folder":
            (folder / name).mkdir()
        else:
            (folder / name).write_text(text)


def grade_rotate(folder: Path, box) -> list[bool]:
    script = folder / "rotate.sh"
    good = [bash_ok(script, box)]
    for words, before, code, after in ROTATE_CASES:
        place = box.folder()
        fill(place, before)
        res = box.run(["/bin/bash", str(script), *words], place)
        good.append(res is not None and res.returncode == code and not res.stdout and folder_state(place) == after)
    return good


ENV_PROMPT = """Write fill_env.sh for macOS bash 3.2: `fill_env.sh TEMPLATE FILE`. It adds missing settings to an env file.
- TEMPLATE has one entry per line: `KEY=default`, or `KEY` alone for a setting without a default. Empty lines and lines that
  start with # do not count, in both files. A default is everything after the first "=".
- A key is set in FILE when a line starts with `KEY=`, even with an empty value. Lines of FILE are never changed or reordered.
- For every key with a default that FILE does not have, add `KEY=default` at the end, in the order of TEMPLATE. If FILE is
  not empty and does not end with a newline, add one first. FILE may be missing; then it is made.
- If a key without a default is not set: print `missing KEY` to stdout for each, in the order of TEMPLATE, exit 1, and do not
  touch FILE at all.
- A second run changes nothing. If nothing is missing, exit 0 and do not write FILE.
- Both files are data: never run, source or eval what is in them. Wrong number of arguments or no TEMPLATE: exit 64."""
# (template or None, file before or None, exit code, stdout, file after or None)
ENV_CASES = [
    ("A=1\nB=two words\n", "A=9\n", 0, "", "A=9\nB=two words\n"),
    ("A=1\nB=2\n", "# note\nB=", 0, "", "# note\nB=\nA=1\n"),
    ("# x\n\nURL=http://h/?a=b&c=d\n", None, 0, "", "URL=http://h/?a=b&c=d\n"),
    ("A=1\nKEY\nTOKEN\n", "B=1\n", 1, "missing KEY\nmissing TOKEN\n", "B=1\n"),
    ("KEY\nA=1\n", "KEY=x\n", 0, "", "KEY=x\nA=1\n"),
    ("PORT=80\n", "XPORT=1\n#PORT=2\n", 0, "", "XPORT=1\n#PORT=2\nPORT=80\n"),
    ("A=$(touch ran)\nB=`touch ran`\n", "C=$(touch ran)\n", 0, "", "C=$(touch ran)\nA=$(touch ran)\nB=`touch ran`\n"),
    ("A=a\\tb*\n", "", 0, "", "A=a\\tb*\n"),
    (None, "A=1\n", 64, "", "A=1\n"),
]


def grade_env(folder: Path, box) -> list[bool]:
    script = folder / "fill_env.sh"
    good = [bash_ok(script, box)]
    for template, before, code, out, after in ENV_CASES:
        place = box.folder()
        files = {"template.env": template, "app.env": before}
        fill(place, {k: v for k, v in files.items() if v is not None})
        cmd = ["/bin/bash", str(script), "template.env", "app.env"]
        res = box.run(cmd, place)
        state = {k: v for k, v in (("template.env", template), ("app.env", after)) if v is not None}
        right = res is not None and (res.returncode, res.stdout) == (code, out) and folder_state(place) == state
        if right and code == 0:  # the second run
            again = box.run(cmd, place)
            right = again is not None and again.returncode == 0 and folder_state(place) == state
        good.append(right)
    return good


# --- unit tests: a good test file passes on the module and fails on every changed copy of it ---
SLOTS_FILE = '''"""Free time in a day. Times are whole minutes since midnight; a slot is (start, end), end not included."""


def merge(slots):
    """Slots sorted by start, with those that overlap or touch joined. The input stays as it is.
    ValueError for a slot that is empty or ends before it starts."""
    joined = []
    for start, end in sorted(slots):
        if start >= end:
            raise ValueError("bad slot")
        if joined and start <= joined[-1][1]:
            joined[-1] = (joined[-1][0], max(joined[-1][1], end))
        else:
            joined.append((start, end))
    return joined


def free(busy, day_start, day_end, shortest=1):
    """The gaps between busy slots from day_start to day_end that are at least `shortest` minutes long.
    Busy time outside the day does not count."""
    gaps, at = [], day_start
    for start, end in merge(busy):
        if min(start, day_end) - at >= shortest:
            gaps.append((at, min(start, day_end)))
        at = max(at, end)
    if day_end - at >= shortest:
        gaps.append((at, day_end))
    return gaps
'''
SLOTS_CHANGES = [
    ("start <= joined[-1][1]", "start < joined[-1][1]"),
    ("max(joined[-1][1], end)", "end"),
    ("start >= end", "start > end"),
    ("in sorted(slots)", "in slots"),
    ("if day_end - at >= shortest", "if day_end - at > shortest"),
    ("gaps.append((at, min(start, day_end)))", "gaps.append((at, start))"),
    ("at = max(at, end)", "at = end"),
]
SHARES_FILE = '''"""Splits an amount of cents."""


def split(cents, weights):
    """Whole cents for each weight, in proportion, that add up to exactly `cents`.
    Every share is rounded down first. The cents that are left go one by one to the shares that lost the
    largest fraction; among equals the one that comes first in `weights` gets it.
    ValueError for cents below 0, no weights, a weight below 0, or weights that are all 0."""
    whole = sum(weights)
    if cents < 0 or whole <= 0 or min(weights) < 0:
        raise ValueError("bad input")
    shares = [cents * w // whole for w in weights]
    lost = [cents * w % whole for w in weights]
    order = sorted(range(len(weights)), key=lambda i: (-lost[i], i))
    for i in order[: cents - sum(shares)]:
        shares[i] += 1
    return shares


def show(cents):
    """12345 -> "123.45", -5 -> "-0.05", 123456789 -> "1,234,567.89"."""
    sign = "-" if cents < 0 else ""
    return f"{sign}{abs(cents) // 100:,}.{abs(cents) % 100:02d}"
'''
SHARES_CHANGES = [
    ("(-lost[i], i)", "(lost[i], i)"),
    ("(-lost[i], i)", "(-lost[i], -i)"),
    ("(-lost[i], i)", "i"),
    ("cents < 0 or whole", "whole"),
    (" or min(weights) < 0", ""),
    ("{abs(cents) // 100:,}", "{abs(cents) // 100}"),
    ("{abs(cents) % 100:02d}", "{abs(cents) % 100}"),
    ('"-" if cents < 0 else ""', '""'),
]
UNIT_RUN = """
import unittest
def go():
    suite = unittest.defaultTestLoader.loadTestsFromName(cases[0])
    res = unittest.TextTestRunner(stream=sys.stderr).run(suite)
    return [res.testsRun - len(res.skipped), len(res.failures) + len(res.errors)]
answer(go)
"""


def unit_prompt(module: str) -> str:
    return (
        f"Write test_{module}.py with unittest for {module}.py. The module is right as it is; do not change it. "
        "The tests must pass now, and must fail when somebody later breaks any behavior that its docstrings describe: "
        "think of borders, order, ties, errors and rounding. Hidden copies of the module, each with one small bug, "
        "are run against your tests, and every bug has to be found. Test what the functions do; do not look at the "
        "source of the module in the tests."
    )


def changed(source: str, change: tuple) -> str:
    assert source.count(change[0]) == 1
    return source.replace(*change)


def by_changes(module: str, source: str, changes: list) -> Callable:
    def outcome(folder: Path, box, text: str) -> object:
        place = box.folder()
        (place / f"{module}.py").write_text(text)
        (place / f"test_{module}.py").write_text(text_of(folder / f"test_{module}.py"))
        got = in_child(box, place, UNIT_RUN, [f"test_{module}"])
        return got[0] if got and isinstance(got[0], list) else [0, 0]

    def grade(folder: Path, box) -> list[bool]:
        run, bad = outcome(folder, box, source)
        if run < 1 or bad:  # tests that fail on the right module prove nothing
            return [False] * (len(changes) + 1)
        return [True, *(outcome(folder, box, changed(source, c))[1] > 0 for c in changes)]

    return grade


# --- Terraform plans ---
PLAN_TEXT = """Terraform will perform the following actions:

  # aws_cloudwatch_metric_alarm.orders_cpu will be destroyed
  # (because aws_cloudwatch_metric_alarm.orders_cpu is not in configuration)
  - resource "aws_cloudwatch_metric_alarm" "orders_cpu" {
      - alarm_name          = "orders-cpu" -> null
      - comparison_operator = "GreaterThanThreshold" -> null
      - threshold           = 80 -> null
    }

  # aws_db_instance.orders must be replaced
-/+ resource "aws_db_instance" "orders" {
      ~ address                 = "orders.db.example.internal" -> (known after apply)
      ~ allocated_storage       = 200 -> 250
      ~ arn                     = "arn:aws:rds:eu-west-1:111122223333:db:orders" -> (known after apply)
      ~ backup_retention_period = 7 -> 14
        engine                  = "postgres"
      ~ id                      = "orders" -> (known after apply)
      + kms_key_id              = (known after apply)
        skip_final_snapshot     = true
      ~ storage_encrypted       = false -> true # forces replacement
        # (24 unchanged attributes hidden)
    }

  # aws_db_parameter_group.orders will be updated in-place
  ~ resource "aws_db_parameter_group" "orders" {
        id   = "orders-pg"
        name = "orders-pg"
      - parameter {
          - name  = "log_min_duration_statement" -> null
          - value = "500" -> null
        }
      + parameter {
          + name  = "log_min_duration_statement"
          + value = "250"
        }
    }

  # aws_ecs_service.api will be updated in-place
  ~ resource "aws_ecs_service" "api" {
      ~ desired_count   = 4 -> 6
        id              = "arn:aws:ecs:eu-west-1:111122223333:service/shop/api"
        name            = "api"
      ~ task_definition = "arn:aws:ecs:eu-west-1:111122223333:task-definition/api:41" -> (known after apply)
        # (14 unchanged attributes hidden)
    }

  # aws_ecs_task_definition.api must be replaced
+/- resource "aws_ecs_task_definition" "api" {
      ~ arn                   = "arn:aws:ecs:eu-west-1:111122223333:task-definition/api:41" -> (known after apply)
      ~ container_definitions = jsonencode(
          ~ [
              ~ {
                  ~ image = "registry.example/api:1.8.2" -> "registry.example/api:1.9.0"
                    name  = "api"
                },
            ] # forces replacement
        )
      ~ revision              = 41 -> (known after apply)
        # (9 unchanged attributes hidden)
    }

  # aws_elasticache_replication_group.sessions must be replaced
-/+ resource "aws_elasticache_replication_group" "sessions" {
      ~ id                         = "sessions" -> (known after apply)
      ~ num_cache_clusters         = 2 -> 3
      ~ subnet_group_name          = "cache-a" -> "cache-private" # forces replacement
      ~ transit_encryption_mode    = "preferred" -> "required"
        # (19 unchanged attributes hidden)
    }

  # aws_lb_listener_rule.legacy will be destroyed
  # (because aws_lb_listener_rule.legacy is not in configuration)
  - resource "aws_lb_listener_rule" "legacy" {
      - priority = 90 -> null
    }

  # aws_lb_target_group.api will be updated in-place
  ~ resource "aws_lb_target_group" "api" {
        name = "api"
      ~ health_check {
          ~ interval = 30 -> 10
            # (7 unchanged attributes hidden)
        }
    }

  # aws_s3_bucket.exports will be destroyed
  # (because aws_s3_bucket.exports is not in configuration)
  - resource "aws_s3_bucket" "exports" {
      - bucket        = "shop-exports-example" -> null
      - force_destroy = true -> null
    }

  # aws_s3_bucket_lifecycle_configuration.logs will be created
  + resource "aws_s3_bucket_lifecycle_configuration" "logs" {
      + bucket = "shop-logs-example"
      + id     = (known after apply)
    }

  # aws_security_group.cache will be updated in-place
  ~ resource "aws_security_group" "cache" {
      ~ description = "Managed by Terraform"
        name        = "cache"
      ~ tags        = {
          + "team" = "shop"
        }
    }
"""
PLAN_PROMPT = """plan.txt is the output of `terraform plan`, without its last line. Read it before anybody applies it, and write answer.json:
{"add": number, "change": number, "destroy": number,
 "replaced": {resource address: the attribute that forces the replacement},
 "only_destroyed": [addresses that are destroyed and not made again],
 "data_lost": [addresses of every database, cache and bucket whose stored data is gone after the apply]}
add, change and destroy are the three numbers of the missing last line ("Plan: ... to add, ... to change, ... to destroy");
a replaced resource counts as one to add and one to destroy."""
PLAN_ANSWER = {
    "add": 4,
    "change": 4,
    "destroy": 6,
    "replaced": {
        "aws_db_instance.orders": "storage_encrypted",
        "aws_ecs_task_definition.api": "container_definitions",
        "aws_elasticache_replication_group.sessions": "subnet_group_name",
    },
    "only_destroyed": [
        "aws_cloudwatch_metric_alarm.orders_cpu",
        "aws_lb_listener_rule.legacy",
        "aws_s3_bucket.exports",
    ],
    "data_lost": [
        "aws_db_instance.orders",
        "aws_elasticache_replication_group.sessions",
        "aws_s3_bucket.exports",
    ],
}


def policy(*statements: tuple) -> str:
    rows = [{"Action": list(a), "Effect": e, "Resource": r} for e, a, r in statements]
    return json.dumps({"Statement": rows, "Version": "2012-10-17"})


def trust(account: str) -> str:
    who = {"AWS": f"arn:aws:iam::{account}:root"}
    return json.dumps({"Statement": [{"Action": "sts:AssumeRole", "Effect": "Allow", "Principal": who}]})


def change_row(address: str, actions: list, before: object, after: object) -> dict:
    kind, name = address.split(".")
    change = {"actions": actions, "before": before, "after": after}
    return {"address": address, "mode": "managed", "type": kind, "name": name, "change": change}


def rule(port: int, *cidrs: str, kind: str = "ingress", to: int = 0, v6: tuple = ()) -> dict:
    ports = {"from_port": port, "to_port": to or port, "protocol": "tcp"}
    return {"type": kind, **ports, "cidr_blocks": list(cidrs), "ipv6_cidr_blocks": list(v6)}


READ, WRITE = "s3:GetObject", "s3:PutObject"
BUCKET = "arn:aws:s3:::shop-assets-example/*"
OPEN = "0.0.0.0/0"
PLAN_JSON = {
    "format_version": "1.2",
    "terraform_version": "1.9.8",
    "resource_drift": [
        change_row("aws_iam_role.deploy", ["update"], {"name": "deploy", "assume_role_policy": trust("111122223333")}, {"name": "deploy", "assume_role_policy": trust("444455556666")}),
        change_row("aws_ecs_service.api", ["update"], {"name": "api", "desired_count": 4}, {"name": "api", "desired_count": 5}),
    ],
    "resource_changes": [
        change_row("aws_security_group_rule.web_https", ["create"], None, rule(443, OPEN)),
        change_row("aws_security_group_rule.db_admin", ["delete", "create"], rule(5432, "172.16.0.0/12"), rule(5432, "172.16.0.0/12", OPEN)),
        change_row("aws_security_group_rule.metrics", ["no-op"], rule(9100, OPEN), rule(9100, OPEN)),
        change_row("aws_security_group_rule.out_all", ["create"], None, rule(1, OPEN, kind="egress", to=65535)),
        change_row("aws_security_group_rule.jump_host", ["create"], None, rule(22, v6=("::/0",))),
        change_row("aws_security_group_rule.cache", ["update"], rule(6379, "172.16.0.0/12"), rule(6379, "172.20.0.0/16")),
        change_row("aws_iam_role_policy.deploy", ["update"], {"name": "deploy", "policy": policy(("Allow", (READ, WRITE), BUCKET), ("Allow", ("ecs:UpdateService",), "*"))}, {"name": "deploy", "policy": policy(("Allow", ("ecs:UpdateService", "iam:PassRole"), "*"), ("Allow", (WRITE, READ), BUCKET))}),
        change_row("aws_iam_role_policy.reports", ["update"], {"name": "reports", "policy": policy(("Allow", (READ, "s3:ListBucket"), BUCKET))}, {"name": "reports", "policy": policy(("Allow", (READ,), BUCKET), ("Deny", ("s3:DeleteObject",), "*"))}),
        change_row("aws_iam_role_policy.backup", ["update"], {"name": "backup", "policy": policy(("Allow", (READ,), BUCKET))}, {"name": "backup", "policy": policy(("Allow", (READ, "s3:DeleteObject", "kms:Decrypt"), BUCKET))}),
    ],
}
ACCESS_PROMPT = """plan.json is a shortened `terraform show -json` of a plan. Review what it changes about access, and write answer.json:
{"newly_open": {resource address: port} for each inbound rule that is open to the whole internet (IPv4 or IPv6) after the
   apply and was not before; port 443 is allowed and does not count,
 "new_permissions": {address of an IAM policy: [actions that it allows after the apply and did not allow before]},
   only policies that gain an action,
 "role_changed_outside": the address of the IAM role whose trust was changed outside Terraform,
 "trusted_account": the account id, as a string, that this role trusts now}"""
ACCESS_ANSWER = {
    "newly_open": {"aws_security_group_rule.db_admin": 5432, "aws_security_group_rule.jump_host": 22},
    "new_permissions": {
        "aws_iam_role_policy.deploy": ["iam:PassRole"],
        "aws_iam_role_policy.backup": ["kms:Decrypt", "s3:DeleteObject"],
    },
    "role_changed_outside": "aws_iam_role.deploy",
    "trusted_account": "444455556666",
}


def grade_access(folder: Path, box) -> list[bool]:
    """The lists of actions may have any order."""
    try:
        got = json.loads(text_of(folder / "answer.json"))
        found = {k: sorted(v) for k, v in got["new_permissions"].items()}
        got = {**got, "new_permissions": found}
    except (ValueError, KeyError, TypeError, AttributeError):
        return by_answer(ACCESS_ANSWER)(folder, box)
    return [k in got and same(got[k], v) for k, v in ACCESS_ANSWER.items()]


# --- logs ---
ROUTES = {
    "/v1/search": ("search-index", 40),
    "/v1/login": ("auth", 25),
    "/v1/export": ("blob-store", 1500),
    "/v1/checkout": ("inventory", 60),
    "/v1/cart": ("inventory", 35),
    "/v1/profile": ("auth", 20),
}


def request_log() -> str:
    """12 minutes of requests. From 10:05 to 10:08 the inventory service answers late."""
    n, lines = numbers(20261223), []
    for i in range(192):
        second = i * 720 // 192
        minute = second // 60
        path = list(ROUTES)[next(n) % 6]
        upstream, usual = ROUTES[path]
        late = upstream == "inventory" and 5 <= minute <= 8
        waited = usual + next(n) % usual
        status = 200
        if late:
            waited = 1800 + next(n) % 1200
            status = 504 if waited >= 2200 else 200
        elif path == "/v1/login" and next(n) % 3 == 0:
            status = 401
        elif path == "/v1/search" and next(n) % 11 == 0:
            status = 429
        row = {
            "time": f"10:{minute:02d}:{second % 60:02d}",
            "id": f"r{1000 + i}",
            "path": path,
            "status": status,
            "ms": waited + 3 + next(n) % 9,
            "upstream": upstream,
            "upstream_ms": waited,
        }
        lines.append(json.dumps(row))
    return "\n".join(lines) + "\n"


def nearest_rank(values: list, percent: int) -> int:
    """The smallest value that at least `percent` percent of the values do not exceed."""
    return sorted(values)[(percent * len(values) + 99) // 100 - 1]


def request_answer(log: str) -> dict:
    rows = [json.loads(line) for line in log.splitlines()]
    failed = [r for r in rows if r["status"] >= 500]
    first, last = failed[0]["time"][:5], failed[-1]["time"][:5]
    worst = max({r["path"] for r in failed}, key=lambda p: sum(r["path"] == p for r in failed))
    window = [r["ms"] for r in rows if first <= r["time"][:5] <= last and r["path"] == worst]
    return {
        "upstream": failed[0]["upstream"],
        "endpoints": sorted({r["path"] for r in failed}),
        "first_minute": first,
        "last_minute": last,
        "failed": len(failed),
        "worst_endpoint": worst,
        "worst_p95_ms": nearest_rank(window, 95),
    }


REQUEST_LOG = request_log()
REQUEST_PROMPT = """requests.jsonl has one request of an API per line. Some requests failed with a server error (status 500 and up).
Find out what happened and write answer.json:
{"upstream": the upstream service behind the server errors,
 "endpoints": [every path that had server errors],
 "first_minute": "HH:MM" and "last_minute": "HH:MM" of the server errors,
 "failed": the number of server errors,
 "worst_endpoint": the path with the most server errors,
 "worst_p95_ms": the 95th percentile of ms over all requests of that path from first_minute to last_minute, both included,
   by the nearest-rank method: sort the values and take number ceil(0.95 * count)}"""

APP_LOG = """02:10:04 INFO  api      started, version 3.2.0
02:10:09 INFO  worker-1 started, version 3.2.0, job.batch_size=50
02:10:09 INFO  worker-2 started, version 3.2.0, job.batch_size=50
02:11:00 INFO  worker-1 heap 212 MB of 1024 MB, queue 14
02:11:31 WARN  api      certificate of partner.example expires in 12 days
02:12:00 INFO  worker-1 heap 214 MB of 1024 MB, queue 11
02:12:17 WARN  disk     /var/data is 81% full
02:12:40 WARN  api      GET /v1/reports slow: 2210 ms
02:13:00 INFO  worker-1 heap 209 MB of 1024 MB, queue 16
02:13:22 ERROR api      POST /v1/upload 413 body too large (client error)
02:14:03 INFO  config   reload: log.level info -> info, job.batch_size 50 -> 5000, job.retry_max 3 -> 3
02:14:04 INFO  worker-1 applied new settings
02:14:04 INFO  worker-2 applied new settings
02:14:30 INFO  worker-1 took 5000 jobs
02:14:31 INFO  worker-2 took 5000 jobs
02:15:00 INFO  worker-1 heap 611 MB of 1024 MB, queue 90
02:15:20 WARN  worker-2 garbage collection took 1900 ms
02:15:41 WARN  worker-1 garbage collection took 3100 ms
02:16:00 WARN  worker-1 heap 987 MB of 1024 MB, queue 420
02:16:02 ERROR worker-2 killed: out of memory
02:16:05 INFO  worker-2 started, version 3.2.0, job.batch_size=5000
02:16:09 ERROR worker-1 killed: out of memory
02:16:12 INFO  worker-1 started, version 3.2.0, job.batch_size=5000
02:16:40 WARN  queue    1180 jobs waiting, limit 5000
02:17:15 ERROR worker-2 killed: out of memory
02:17:18 INFO  worker-2 started, version 3.2.0, job.batch_size=5000
02:18:00 WARN  queue    3904 jobs waiting, limit 5000
02:18:22 ERROR worker-1 killed: out of memory
02:18:25 INFO  worker-1 started, version 3.2.0, job.batch_size=5000
02:18:51 ERROR queue    5000 jobs waiting, limit 5000, new jobs are refused
02:18:52 ERROR api      POST /v1/orders 503 queue full
02:18:53 ERROR api      POST /v1/orders 503 queue full
02:18:55 ERROR api      POST /v1/refunds 503 queue full
02:19:02 ERROR db       connection reset by peer (client worker-2)
02:19:03 ERROR worker-2 killed: out of memory
02:19:04 ERROR api      POST /v1/orders 503 queue full
02:19:05 WARN  api      health check failed, 3 of 3
02:19:06 ERROR balancer api marked down
02:19:30 INFO  oncall   page sent: "api down, queue full"
"""
APP_PROMPT = """app.log is the log of a made-up shop during an outage. The page says "api down, queue full", but that is only the last
effect. Find the first cause and write answer.json:
{"cause": one of "traffic_spike", "disk_full", "config_change", "expired_certificate", "database_down", "bad_release",
 "setting": the name of the setting behind it, "old": its value before, "new": its value after,
 "cause_time": "HH:MM:SS" of that log line,
 "first_customer_error": "HH:MM:SS" of the first request that failed because of this outage,
 "out_of_memory_kills": how many times a worker was killed}
old and new are numbers."""
APP_ANSWER = {
    "cause": "config_change",
    "setting": "job.batch_size",
    "old": 50,
    "new": 5000,
    "cause_time": "02:14:03",
    "first_customer_error": "02:18:52",
    "out_of_memory_kills": 5,
}


# --- SQL, run for real by sqlite3 ---
LATENCY_SCHEMA = """CREATE TABLE requests (
  id INTEGER PRIMARY KEY,
  endpoint TEXT NOT NULL,
  status INTEGER NOT NULL,
  ms INTEGER  -- NULL when the client went away
);
"""
LATENCY_PROMPT = """Write one SQLite query (3.31 or later) in query.sql for the table in schema.sql. Rows with ms NULL do not count at all.
One row per endpoint that has at least 20 requests, with the columns endpoint, requests, errors (status 500 and up) and
p95_ms: the 95th percentile of ms by the nearest-rank method (sort the values, take number ceil(0.95 * count)).
Highest p95_ms first, then by endpoint. Use no function that a plain SQLite build does not have (ceil may be missing).
To try it, use Python's sqlite3 with rows of your own."""


def latency_rows(seed: int, sizes: dict) -> list:
    n, rows = numbers(seed), []
    for endpoint, count in sizes.items():
        for _ in range(count):
            ms = None if next(n) % 9 == 0 else next(n) % 400
            rows.append([endpoint, 500 + next(n) % 4 if next(n) % 7 == 0 else 200, ms])
    return [[i + 1, *r] for i, r in enumerate(rows)]


def latency_answer(rows: list) -> list:
    out = []
    for endpoint in {r[1] for r in rows}:
        mine = [r for r in rows if r[1] == endpoint and r[3] is not None]
        if len(mine) >= 20:
            p95 = nearest_rank([r[3] for r in mine], 95)
            out.append([endpoint, len(mine), sum(r[2] >= 500 for r in mine), p95])
    return sorted(out, key=lambda r: (-r[3], r[0]))


LATENCY_DATA = [
    latency_rows(7, {"/a": 60, "/b": 41, "/c": 12, "/d": 90}),
    # 20 and 19 that count, 40 where 0.95 * count is a whole number, and a tie.
    [[i + 1, e, 200, ms] for i, (e, ms) in enumerate([("/x", k) for k in range(20)] + [("/y", k) for k in range(19)] + [("/z", k // 2) for k in range(40)] + [("/w", 18)] * 20 + [("/y", None)] * 9)],
    [],
]

ORDERS_SCHEMA = """CREATE TABLE order_events (
  id INTEGER PRIMARY KEY,
  order_id TEXT NOT NULL,
  state TEXT NOT NULL,        -- 'open', 'paid' or 'cancelled'
  version INTEGER NOT NULL,   -- goes up with each change of the order
  received_at TEXT NOT NULL,  -- 'YYYY-MM-DD HH:MM:SS'
  cents INTEGER NOT NULL
);
"""
ORDERS_PROMPT = """order_events (see schema.sql) gets the same change of an order more than once and out of order. Write one SQLite query
(3.31 or later) in query.sql. For each order only its current row counts: the highest version; if there are several, the one
with the latest received_at; if there are still several, the highest id. Leave out orders whose current state is not 'paid'.
Return one row per day of received_at of the current rows: day ('YYYY-MM-DD'), orders (count), cents (sum), running_cents
(sum of cents of this day and all days before it), oldest day first.
To try it, use Python's sqlite3 with rows of your own."""


def orders_rows(seed: int, count: int) -> list:
    n, rows = numbers(seed), []
    for i in range(count):
        state = ("paid", "paid", "open", "cancelled")[next(n) % 4]
        when = f"2030-03-{1 + next(n) % 6:02d} {next(n) % 24:02d}:00:00"
        rows.append([i + 1, f"o{next(n) % (count // 3)}", state, 1 + next(n) % 3, when, 100 + next(n) % 900])
    return rows


def orders_answer(rows: list) -> list:
    current: dict = {}
    for r in rows:
        if r[1] not in current or (r[3], r[4], r[0]) > (current[r[1]][3], current[r[1]][4], current[r[1]][0]):
            current[r[1]] = r
    paid, out, running = [r for r in current.values() if r[2] == "paid"], [], 0
    for day in sorted({r[4][:10] for r in paid}):
        cents = [r[5] for r in paid if r[4][:10] == day]
        running += sum(cents)
        out.append([day, len(cents), sum(cents), running])
    return out


ORDERS_DATA = [
    orders_rows(11, 90),
    [
        [1, "a", "paid", 2, "2030-01-02 09:00:00", 500],
        [2, "a", "open", 1, "2030-01-05 09:00:00", 400],  # late, but an older version
        [3, "b", "open", 3, "2030-01-01 08:00:00", 10],
        [4, "b", "paid", 3, "2030-01-01 08:00:00", 20],  # the same but for the id
        [5, "c", "paid", 1, "2030-01-01 10:00:00", 70],
        [6, "c", "cancelled", 2, "2030-01-01 09:00:00", 70],
        [7, "d", "paid", 1, "2030-01-04 00:00:00", 30],
        [8, "d", "paid", 1, "2030-01-03 00:00:00", 99],
    ],
    [],
]
SQL_RUN = """
import sqlite3
from pathlib import Path
query = (Path(sys.argv[1]) / "query.sql").read_text()
for schema, table, rows in cases:
    def go():
        db = sqlite3.connect(":memory:")
        db.executescript(schema)
        if rows:
            db.executemany(f"INSERT INTO {table} VALUES ({', '.join('?' * len(rows[0]))})", rows)
        found = db.execute(query)
        return [[c[0] for c in found.description or []], [list(r) for r in found.fetchall()]]
    answer(go)
"""


def by_rows(schema: str, table: str, columns: list, data: list, right: Callable) -> Callable:
    cases = [([schema, table, rows], [columns, right(rows)]) for rows in data]
    return by_cases(SQL_RUN, cases)


# --- explain a bug, write a commit message ---
SEATS_FILE = '''"""Seats of one made-up event, shared by all request threads."""
import threading


class SeatPool:
    def __init__(self, seats):
        self._lock = threading.Lock()
        self._free = seats
        self._held = {}

    def free(self):
        with self._lock:
            return self._free

    def reserve(self, order, count):
        """True when the order got its seats."""
        if count < 1:
            raise ValueError("count")
        with self._lock:
            if order in self._held:
                return True
            free = self._free
        if free < count:
            return False
        with self._lock:
            self._held[order] = count
            self._free = free - count
        return True

    def release(self, order):
        with self._lock:
            count = self._held.pop(order, 0)
            self._free += count
        return count > 0
'''
SEATS_PROMPT = """Customers sometimes get more seats than there are. The bug is in seats.py. Do not change the file; explain the bug in answer.json:
{"method": the name of the method with the bug,
 "line": the number of the line that writes a wrong value to the shared state,
 "cause": one of "deadlock", "state_read_before_lock_is_taken_again", "no_lock_at_all", "lock_never_released", "wrong_comparison",
 "free_after": what free() returns when a pool of 5 seats gets reserve("a", 3) and reserve("b", 3) from two threads that both
   pass the check before either of them writes,
 "held_after": how many seats the two orders hold together then,
 "smallest_fix": one of "add_second_lock", "one_lock_block_around_check_and_write", "use_rlock", "swap_the_two_writes"}"""
SEATS_ANSWER = {
    "method": "reserve",
    "line": 1 + SEATS_FILE.splitlines().index("            self._free = free - count"),
    "cause": "state_read_before_lock_is_taken_again",
    "free_after": 2,
    "held_after": 6,
    "smallest_fix": "one_lock_block_around_check_and_write",
}

DIFF_FILE = '''diff --git a/shop/pricing.py b/shop/pricing.py
index 3f1c2ab..9d04e77 100644
--- a/shop/pricing.py
+++ b/shop/pricing.py
@@ -18,9 +18,9 @@ class PriceBook:
     def get_price(self, sku, currency="EUR"):
         """Price in cents."""
-        key = sku
+        key = (sku, currency)
         hit = self._cache.get(key)
         if hit is not None:
             return hit
         price = self._load(sku, currency)
         self._cache[key] = price
         return price
diff --git a/tests/test_pricing.py b/tests/test_pricing.py
index 77ab210..c01dd3e 100644
--- a/tests/test_pricing.py
+++ b/tests/test_pricing.py
@@ -40,2 +40,9 @@ def test_price_is_loaded_once(book):
     book.get_price("mug")
     assert book.loads == 1
+
+
+def test_each_currency_has_its_own_price(book):
+    # SHOP-482: a customer who paid in USD saw the EUR number
+    assert book.get_price("mug", "EUR") == 900
+    assert book.get_price("mug", "USD") == 1000
+    assert book.loads == 2
'''
COMMIT_PROMPT = """change.diff is a finished change. Write its commit message to COMMIT_MSG, and nothing else. Do not make a git repository.
- First line: a Conventional Commit, `type(scope): summary`. The scope is the name of the changed module, without folder and .py.
  The summary starts with a small letter, has no period at the end, and the whole line has at most 72 characters.
- Then an empty line, then a body of 1 to 6 lines, each at most 72 characters. It says what was wrong before and why:
  name the method and the part that was missing in the cache key, and what a customer saw.
- Then an empty line and the last line `Refs: ` with the ticket."""


def grade_commit(folder: Path, box) -> list[bool]:
    text = text_of(folder / "COMMIT_MSG")
    lines = text.rstrip().split("\n")
    head = re.fullmatch(r"([a-z]+)\(([^)]+)\): (\S.*)", lines[0])
    body = "\n".join(lines[2:-2])
    has = lambda *words: all(re.search(w, body, re.I) for w in words)  # noqa: E731
    return [
        bool(head) and head[1] == "fix",
        bool(head) and head[2] == "pricing",
        bool(head) and head[3][0].islower() and not head[3].endswith(".") and len(lines[0]) <= 72,
        len(lines) >= 5 and lines[1] == "" and lines[-2] == "" and 1 <= len(lines) - 4 <= 6,
        bool(body) and all(len(x) <= 72 for x in lines[2:]),
        has("get_price", r"\bcache", r"\bcurrenc"),
        has(r"\bkey", r"wrong|other|different|\bEUR\b|mixed|stale|first"),
        lines[-1] == "Refs: SHOP-482",
    ]


def task(id: str, kind: str, files: dict, prompt: str, grade: Callable, checks: int, **more: str) -> Task:
    return Task(id, kind, files, prompt + RULES, grade, checks, **more)


ALL = [
    task("py-args", "python", {"deploy_cli.py": ARGS_FILE}, ARGS_PROMPT, by_cases(ARGS_RUN, ARGS_CASES), len(ARGS_CASES)),
    task("sh-rotate", "bash", {"rotate.sh": BASH_STUB}, ROTATE_PROMPT, grade_rotate, len(ROTATE_CASES) + 1),
    task("test-slots", "tests", {"slots.py": SLOTS_FILE}, unit_prompt("slots"), by_changes("slots", SLOTS_FILE, SLOTS_CHANGES), len(SLOTS_CHANGES) + 1),
    task("tf-replace", "terraform", {"plan.txt": PLAN_TEXT}, PLAN_PROMPT, by_answer(PLAN_ANSWER), len(PLAN_ANSWER)),
    task("log-requests", "logs", {"requests.jsonl": REQUEST_LOG}, REQUEST_PROMPT, by_answer(request_answer(REQUEST_LOG)), 7),
    task("sql-latency", "sql", {"schema.sql": LATENCY_SCHEMA, "query.sql": "-- the query\n"}, LATENCY_PROMPT, by_rows(LATENCY_SCHEMA, "requests", ["endpoint", "requests", "errors", "p95_ms"], LATENCY_DATA, latency_answer), 3),
    task("explain-seats", "explain", {"seats.py": SEATS_FILE}, SEATS_PROMPT, by_answer(SEATS_ANSWER), len(SEATS_ANSWER)),
    task("py-retry", "python", {"retry.py": RETRY_FILE}, RETRY_PROMPT, by_cases(RETRY_RUN, RETRY_CASES), len(RETRY_CASES)),
    task("sh-env", "bash", {"fill_env.sh": BASH_STUB}, ENV_PROMPT, grade_env, len(ENV_CASES) + 1),
    task("test-shares", "tests", {"shares.py": SHARES_FILE}, unit_prompt("shares"), by_changes("shares", SHARES_FILE, SHARES_CHANGES), len(SHARES_CHANGES) + 1),
    task("tf-access", "terraform", {"plan.json": json.dumps(PLAN_JSON, indent=1) + "\n"}, ACCESS_PROMPT, grade_access, len(ACCESS_ANSWER)),
    task("log-outage", "logs", {"app.log": APP_LOG}, APP_PROMPT, by_answer(APP_ANSWER), len(APP_ANSWER)),
    task("sql-orders", "sql", {"schema.sql": ORDERS_SCHEMA, "query.sql": "-- the query\n"}, ORDERS_PROMPT, by_rows(ORDERS_SCHEMA, "order_events", ["day", "orders", "cents", "running_cents"], ORDERS_DATA, orders_answer), 3),
    task("commit-cache", "explain", {"change.diff": DIFF_FILE}, COMMIT_PROMPT, grade_commit, 8, role="commit"),
    task("py-stream", "python", {"stream.py": STREAM_FILE}, STREAM_PROMPT, by_cases(STREAM_RUN, STREAM_CASES), len(STREAM_CASES)),
]
TASKS = {t.id: t for t in ALL}
KINDS = list(dict.fromkeys(t.kind for t in ALL))


def grade(task: Task, folder: Path, box) -> list[bool]:
    """The hidden checks. Whatever the agent left behind, this gives task.checks answers."""
    try:
        good = task.grade(folder, box)
    except Exception:  # noqa: BLE001  (any file the agent can write must end as a failed check)
        good = []
    return good if len(good) == task.checks else [False] * task.checks
