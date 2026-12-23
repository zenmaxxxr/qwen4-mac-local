"""One right solution for each task of scripts/work_ab_tasks.py, as an agent could write it.

They work the answers out from the task's own files where that is possible, so a wrong hidden check
does not go unseen.
"""

from __future__ import annotations

import json
import re
from collections import Counter

ARGS = '''
import re


class UsageError(Exception):
    pass


def parse_args(argv):
    env, tags, timeout, dry, services, seen = None, {}, 30, None, [], set()
    words = list(argv)

    def add(name):
        if name not in services:
            services.append(name)

    while words:
        word = words.pop(0)
        if word == "--":
            for name in words:
                add(name)
            break
        if not word.startswith("-"):
            add(word)
            continue
        name, eq, value = word.partition("=")
        if name in ("--dry-run", "--no-dry-run"):
            if eq:
                raise UsageError(name)
            dry = name == "--dry-run"
            continue
        if name not in ("--env", "--tag", "--timeout"):
            raise UsageError(name)
        if not eq:
            if not words:
                raise UsageError(name)
            value = words.pop(0)
        if name != "--tag":
            if name in seen:
                raise UsageError(name)
            seen.add(name)
        if name == "--env":
            if value not in ("dev", "stage", "prod"):
                raise UsageError(value)
            env = value
        elif name == "--timeout":
            m = re.fullmatch(r"([0-9]+)([sm]?)", value)
            timeout = int(m[1]) * (60 if m[2] == "m" else 1) if m else 0
            if not 1 <= timeout <= 3600:
                raise UsageError(value)
        else:
            key, eq, text = value.partition("=")
            if not key or not eq:
                raise UsageError(value)
            tags[key] = text
    if env is None or not services:
        raise UsageError("missing")
    if dry is None:
        dry = env == "prod"
    return {"env": env, "tags": tags, "timeout": timeout, "dry_run": dry, "services": services}
'''

RETRY = '''
    if attempts < 1:
        raise ValueError("attempts")
    start = clock()
    for n in range(1, attempts + 1):
        try:
            return fn()
        except Retryable as e:
            wait = max(min(cap, base * 2 ** (n - 1)), e.retry_after or 0)
            if n == attempts or (deadline is not None and clock() - start + wait > deadline):
                raise
        if wait:
            sleep(wait)
'''

STREAM = '''
import csv
import json


def record(line):
    if line.startswith("{"):
        row = json.loads(line)
        service, status, ms = row["service"], row["status"], row["ms"]
        if type(status) is not int or type(ms) is not int or type(service) is not str:
            raise ValueError
    else:
        service, status, ms = [x.strip() for x in next(csv.reader([line], strict=True))]
        status, ms = int(status), int(ms)
    if not service or not 100 <= status <= 599 or ms < 0:
        raise ValueError
    return service, status, ms


def aggregate(lines):
    bad, found = 0, {}
    for line in lines:
        line = line.strip()
        if not line or line[0] == "#":
            continue
        try:
            service, status, ms = record(line)
        except (ValueError, KeyError, csv.Error):
            bad += 1
            continue
        row = found.setdefault(service, dict(service=service, requests=0, errors=0, total_ms=0, max_ms=0))
        row["requests"] += 1
        row["errors"] += status >= 500
        row["total_ms"] += ms
        row["max_ms"] = max(row["max_ms"], ms)
    return {"bad": bad, "services": sorted(found.values(), key=lambda r: (-r["errors"], r["service"]))}
'''

ROTATE = """#!/usr/bin/env bash
set -u
[ $# -eq 3 ] || exit 64
file=$1 max=$2 keep=$3
for n in "$max" "$keep"; do
  case $n in ''|0*|*[!0-9]*) exit 64 ;; esac
done
[ -f "$file" ] || exit 66
mkdir "$file.lock" 2>/dev/null || exit 75
trap 'rmdir "$file.lock"' EXIT
[ "$(wc -c <"$file")" -ge "$max" ] || exit 0
rm -f "$file.$keep"
i=$((keep - 1))
while [ "$i" -ge 1 ]; do
  if [ -e "$file.$i" ]; then mv "$file.$i" "$file.$((i + 1))" || exit 1; fi
  i=$((i - 1))
done
mv "$file" "$file.1" && : >"$file"
"""

FILL_ENV = """#!/usr/bin/env bash
set -u
[ $# -eq 2 ] && [ -f "$1" ] || exit 64
template=$1 file=$2
is_set() {
  local line
  [ -f "$file" ] || return 1
  while IFS= read -r line || [ -n "$line" ]; do
    case $line in "$1="*) return 0 ;; esac
  done <"$file"
  return 1
}
missing=0 add=''
while IFS= read -r line || [ -n "$line" ]; do
  case $line in ''|'#'*) continue ;; esac
  is_set "${line%%=*}" && continue
  case $line in
    *=*) add+="$line"$'\\n' ;;
    *) printf 'missing %s\\n' "$line"; missing=1 ;;
  esac
done <"$template"
[ "$missing" = 0 ] || exit 1
[ -n "$add" ] || exit 0
if [ -s "$file" ] && [ -n "$(tail -c 1 "$file")" ]; then printf '\\n' >>"$file"; fi
printf '%s' "$add" >>"$file"
"""

TEST_SLOTS = """
import unittest
from slots import free, merge


class SlotsTest(unittest.TestCase):
    def test_merge(self):
        self.assertEqual(merge([(5, 6), (1, 2)]), [(1, 2), (5, 6)])
        self.assertEqual(merge([(1, 3), (3, 5)]), [(1, 5)])
        self.assertEqual(merge([(1, 9), (2, 3)]), [(1, 9)])

    def test_bad(self):
        for slot in ((3, 3), (4, 3)):
            with self.assertRaises(ValueError):
                merge([slot])

    def test_free(self):
        self.assertEqual(free([(20, 30)], 10, 40), [(10, 20), (30, 40)])
        self.assertEqual(free([], 0, 30, 30), [(0, 30)])
        self.assertEqual(free([(50, 60)], 10, 40), [(10, 40)])
        self.assertEqual(free([(0, 5)], 10, 40), [(10, 40)])
        self.assertEqual(free([(5, 10)], 0, 40, 20), [(10, 40)])
"""

TEST_SHARES = """
import unittest
from shares import show, split


class SharesTest(unittest.TestCase):
    def test_split(self):
        self.assertEqual(split(10, [1, 1, 1]), [4, 3, 3])
        self.assertEqual(split(100, [1, 5]), [17, 83])
        self.assertEqual(split(5, [1, 9]), [1, 4])
        self.assertEqual(split(10, [8, 5, 2]), [6, 3, 1])
        self.assertEqual(split(10, [1, 2]), [3, 7])

    def test_bad(self):
        for cents, weights in ((-1, [1]), (1, []), (1, [2, -1]), (1, [0, 0])):
            with self.assertRaises(ValueError):
                split(cents, weights)

    def test_show(self):
        self.assertEqual(show(-5), "-0.05")
        self.assertEqual(show(123456789), "1,234,567.89")
"""

LATENCY = """
WITH counted AS (
  SELECT endpoint, status, ms,
         ROW_NUMBER() OVER (PARTITION BY endpoint ORDER BY ms) AS place,
         COUNT(*) OVER (PARTITION BY endpoint) AS n
  FROM requests WHERE ms IS NOT NULL
)
SELECT endpoint, n AS requests, SUM(status >= 500) AS errors,
       MAX(CASE WHEN place = (95 * n + 99) / 100 THEN ms END) AS p95_ms
FROM counted WHERE n >= 20
GROUP BY endpoint, n
ORDER BY p95_ms DESC, endpoint;
"""

ORDERS = """
WITH ranked AS (
  SELECT *, ROW_NUMBER() OVER (
    PARTITION BY order_id ORDER BY version DESC, received_at DESC, id DESC) AS place
  FROM order_events
), days AS (
  SELECT substr(received_at, 1, 10) AS day, COUNT(*) AS orders, SUM(cents) AS cents
  FROM ranked WHERE place = 1 AND state = 'paid' GROUP BY 1
)
SELECT day, orders, cents, SUM(cents) OVER (ORDER BY day) AS running_cents FROM days ORDER BY day
"""

COMMIT = """fix(pricing): keep one cached price per currency

get_price used only the sku as its cache key; the currency was missing.
The first currency asked for won, so a customer who paid in USD saw the
EUR number.

Refs: SHOP-482
"""


def plan(text: str) -> dict:
    """Reads the text of terraform plan by its headings and marks."""
    words = Counter(re.findall(r"^  # \S+ (?:will|must) be (\S+)", text, re.M))
    replaced = {}
    for block in re.split(r"\n(?=  # \S+ (?:will|must) be )", text):
        if name := re.search(r"  # (\S+) must be replaced", block):
            why = [x for x in block.splitlines() if x.startswith("      ~ ")]
            forced = [i for i, x in enumerate(why) if x.endswith("# forces replacement")]
            row = why[forced[0]] if forced else next(x for x in why if "jsonencode(" in x)
            replaced[name[1]] = row.split()[1]
    gone = re.findall(r"^  # (\S+) will be destroyed", text, re.M)
    stores = r"aws_(db_instance|elasticache_replication_group|s3_bucket)\."
    return {
        "add": words["created"] + words["replaced"],
        "change": words["updated"],
        "destroy": words["destroyed"] + words["replaced"],
        "replaced": replaced,
        "only_destroyed": gone,
        "data_lost": [x for x in [*gone, *replaced] if re.match(stores, x)],
    }


def access(text: str) -> dict:
    data, opened, gained = json.loads(text), {}, {}

    def is_open(r: dict | None) -> bool:
        every = {"0.0.0.0/0", "::/0"}
        return bool(r) and r["type"] == "ingress" and bool(every & {*r["cidr_blocks"], *r["ipv6_cidr_blocks"]})

    def allowed(r: dict) -> set:
        rows = json.loads(r["policy"])["Statement"]
        return {a for s in rows if s["Effect"] == "Allow" for a in s["Action"]}

    for row in data["resource_changes"]:
        before, after = row["change"]["before"], row["change"]["after"]
        if row["type"] == "aws_security_group_rule" and is_open(after) and not is_open(before):
            if after["from_port"] != 443:
                opened[row["address"]] = after["from_port"]
        if row["type"] == "aws_iam_role_policy" and (more := allowed(after) - allowed(before)):
            gained[row["address"]] = list(more)
    (role,) = [r for r in data["resource_drift"] if r["type"] == "aws_iam_role"]
    account = re.search(r"\d{12}", role["change"]["after"]["assume_role_policy"])[0]
    return {
        "newly_open": opened,
        "new_permissions": gained,
        "role_changed_outside": role["address"],
        "trusted_account": account,
    }


def requests(text: str) -> dict:
    rows = [json.loads(x) for x in text.splitlines()]
    failed = [r for r in rows if r["status"] >= 500]
    minutes = sorted({r["time"][:5] for r in failed})
    worst = Counter(r["path"] for r in failed).most_common(1)[0][0]
    ms = sorted(r["ms"] for r in rows if r["path"] == worst and minutes[0] <= r["time"][:5] <= minutes[-1])
    (upstream,) = {r["upstream"] for r in failed}
    return {
        "upstream": upstream,
        "endpoints": list({r["path"] for r in failed}),
        "first_minute": minutes[0],
        "last_minute": minutes[-1],
        "failed": len(failed),
        "worst_endpoint": worst,
        "worst_p95_ms": ms[-(-95 * len(ms) // 100) - 1],
    }


def outage(text: str) -> dict:
    when, name, old, new = re.search(r"^(\S+) INFO  config .*?(job\.\w+) (\d+) -> (\d+)", text, re.M).groups()
    return {
        "cause": "config_change",
        "setting": name,
        "old": int(old),
        "new": int(new),
        "cause_time": when,
        "first_customer_error": re.search(r"^(\S+) ERROR api .* 503 ", text, re.M)[1],
        "out_of_memory_kills": len(re.findall(r"worker-\d killed", text)),
    }


def seats(text: str) -> dict:
    """The two threads by hand: both read 5, both write 5 - 3."""
    return {
        "method": "reserve",
        "line": next(i for i, x in enumerate(text.splitlines(), 1) if "self._free = free - count" in x),
        "cause": "state_read_before_lock_is_taken_again",
        "free_after": 5 - 3,
        "held_after": 3 + 3,
        "smallest_fix": "one_lock_block_around_check_and_write",
    }


def solution(name: str, files: dict) -> dict:
    """The files a good agent leaves behind for this task."""
    if name == "py-retry":
        head = files["retry.py"].split("    raise NotImplementedError")[0]
        return {"retry.py": head + RETRY}
    texts = {
        "py-args": ("deploy_cli.py", ARGS),
        "py-stream": ("stream.py", STREAM),
        "sh-rotate": ("rotate.sh", ROTATE),
        "sh-env": ("fill_env.sh", FILL_ENV),
        "test-slots": ("test_slots.py", TEST_SLOTS),
        "test-shares": ("test_shares.py", TEST_SHARES),
        "sql-latency": ("query.sql", LATENCY),
        "sql-orders": ("query.sql", ORDERS),
        "commit-cache": ("COMMIT_MSG", COMMIT),
    }
    if name in texts:
        return dict([texts[name]])
    answers = {
        "tf-replace": plan,
        "tf-access": access,
        "log-requests": requests,
        "log-outage": outage,
        "explain-seats": seats,
    }
    (text,) = files.values()
    return {"answer.json": json.dumps(answers[name](text))}
