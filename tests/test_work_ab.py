"""scripts/work-ab.py: the tasks and their hidden checks, the block, the summary with its rule, and
whole runs as a user runs them, with a fake engine, a fake omp and a temporary HOME. No model, no GPU,
no network.
"""

from __future__ import annotations

import ast
import contextlib
import datetime
import fcntl
import importlib.util
import json
import os
import pty
import re
import select
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_candidate_setup import Laptop  # noqa: E402
from test_setup_qwen4_work_laptop import (  # noqa: E402
    INTERNAL_IDENTIFIER_PATTERNS,
    _leak_hits,
)
from test_speed_check import HOST, PRODUCT, REPO, USER, alive, snapshot  # noqa: E402
from work_ab_solutions import solution  # noqa: E402

SCRIPT = REPO / "scripts" / "work-ab.py"
DAY = REPO / "scripts" / "work-ab-day.sh"
DOC = REPO / "docs" / "work-ab-tuning.md"
CONFIG = REPO / "profiles" / "work-ab-variants.json"
NEW_FILES = [SCRIPT, DAY, DOC, CONFIG, REPO / "scripts" / "work_ab_tasks.py"]


def load():
    spec = importlib.util.spec_from_file_location("work_ab", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["work_ab"] = module
    spec.loader.exec_module(module)
    return module


ab = load()
wt, sc = ab.wt, ab.sc
TASKS = list(wt.TASKS)


# --- the tasks ---
def graded(name: str, files: dict, tmp: Path) -> list[bool]:
    folder = Path(tempfile.mkdtemp(dir=tmp))
    for file, text in {**wt.TASKS[name].files, **files}.items():
        (folder / file).write_text(text)
    return wt.grade(wt.TASKS[name], folder, ab.Box(tmp))


def test_there_are_15_tasks_of_every_kind() -> None:
    count = {k: sum(t.kind == k for t in wt.ALL) for k in wt.KINDS}
    assert count == {"python": 3, "bash": 2, "tests": 2, "terraform": 2, "logs": 2, "sql": 2, "explain": 2}
    assert len(TASKS) == 15
    for t in wt.ALL:
        assert len(t.prompt) < 2500 and sum(map(len, t.files.values())) < 30_000, t.id


@pytest.mark.parametrize("name", TASKS)
def test_the_reference_solution_passes_every_check(name: str, tmp_path: Path) -> None:
    good = graded(name, solution(name, wt.TASKS[name].files), tmp_path)
    assert good == [True] * wt.TASKS[name].checks


@pytest.mark.parametrize("name", TASKS)
def test_the_untouched_files_pass_no_check(name: str, tmp_path: Path) -> None:
    assert graded(name, {}, tmp_path) == [False] * wt.TASKS[name].checks


# One plausible mistake in each solution: (what is there, what a hasty agent writes).
MISTAKES = {
    "py-args": ("dry = env == \"prod\"", "dry = False"),
    "py-retry": ("+ wait > deadline", "+ wait >= deadline"),
    "py-stream": ("type(ms) is not int", "not isinstance(ms, int)"),
    "sh-rotate": ('rm -f "$file.$keep"', ":"),
    "sh-env": ("printf '\\n' >>\"$file\"", ":"),
    "test-slots": ("[(1, 5)]", "merge([(1, 3), (3, 5)])"),
    "test-shares": ('"1,234,567.89"', "show(123456789)"),
    "tf-replace": ('"destroy": 6', '"destroy": 3'),
    "tf-access": ('"aws_security_group_rule.jump_host": 22', '"aws_security_group_rule.metrics": 9100'),
    "log-requests": ('"/v1/cart", ', ""),
    "log-outage": ('"config_change"', '"traffic_spike"'),
    "sql-latency": ("(95 * n + 99) / 100", "95 * n / 100"),
    "sql-orders": (", received_at DESC, id DESC", ""),
    "explain-seats": ('"free_after": 2', '"free_after": -1'),
    "commit-cache": ("\n\nRefs: SHOP-482", ""),
}


@pytest.mark.parametrize("name", TASKS)
def test_a_plausible_mistake_fails(name: str, tmp_path: Path) -> None:
    ((file, text),) = solution(name, wt.TASKS[name].files).items()
    old, new = MISTAKES[name]
    if name == "log-requests":
        data = json.loads(text)
        text = json.dumps({**data, "endpoints": sorted(data["endpoints"])})
    assert text.count(old) == 1, text
    good = graded(name, {file: text.replace(old, new)}, tmp_path)
    assert any(good) and not all(good)


HOSTILE = {
    "ends at once": "import os\nos._exit(0)\n",
    "prints answers": "print('true')\nprint('{}')\n",
    "hangs": "while True: pass\n",
    "not python": "def (\n",
    "writes outside": "open({outside!r}, 'w').write('x')\n",
}


@pytest.mark.parametrize("how", HOSTILE)
def test_code_that_does_not_solve_the_task_cannot_pass(how: str, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(ab, "CHECK_LIMIT_S", 1)
    outside = tmp_path / "outside"
    box = tmp_path / "box"
    box.mkdir()
    text = HOSTILE[how].replace("{outside!r}", repr(str(outside)))
    for name, file in (("py-args", "deploy_cli.py"), ("test-slots", "test_slots.py")):
        assert not any(graded(name, {file: text}, box))
    assert not outside.exists()


def test_a_file_that_is_no_file_is_a_failed_check(tmp_path: Path) -> None:
    for name, file in (("tf-replace", "answer.json"), ("commit-cache", "COMMIT_MSG")):
        folder = Path(tempfile.mkdtemp(dir=tmp_path))
        (folder / file).symlink_to("/dev/zero")
        assert not any(wt.grade(wt.TASKS[name], folder, ab.Box(tmp_path)))
        for text in ("[]", "null", "{", '{"new_permissions": 3}', "\0"):
            assert not all(graded(name, {file: text}, tmp_path))


def test_a_pipe_or_a_link_as_an_answer_does_not_hang_or_lead_out(tmp_path: Path) -> None:
    (tmp_path / "real").write_text("secret")
    (tmp_path / "link").symlink_to(tmp_path / "real")
    os.mkfifo(tmp_path / "pipe")
    assert [wt.text_of(tmp_path / n) for n in ("real", "link", "pipe", "gone", ".")] == ["secret", "", "", "", ""]


def test_the_agent_gets_no_hidden_answer() -> None:
    for t in wt.ALL:
        shown = t.prompt + "".join(t.files.values())
        assert "hidden check" not in shown.lower()
        ((_, answer),) = solution(t.id, t.files).items()
        assert answer.strip() not in shown


# --- the plan of a run ---
def test_order_and_first_side_change_with_every_run() -> None:
    runs = range(30)
    assert [ab.first_side(n) for n in runs] == ["a", "b"] * 15
    orders = [ab.task_order(n, "full") for n in runs]
    assert all(sorted(o) == sorted(TASKS) for o in orders)
    assert len({o[0] for o in orders[:15]}) == 15
    # Each task comes in the first half for both sides that go first.
    early = {(ab.first_side(d), n) for d, o in zip(runs, orders) for n in o[:8]}
    assert len(early) == 30


def test_runs_are_counted_for_each_comparison(tmp_path: Path, monkeypatch) -> None:
    """Also four runs on one day, or a run on every second day, take turns."""
    monkeypatch.setattr(sc, "home", lambda: tmp_path)
    assert ab.earlier_runs("glimmer", "36gb-tight") == 0
    for n in range(3):
        ab.save({"day": 800_000}, ab.block(fake_run(800_000, {"py-args": (1, 1, 9, 3)})))
        assert ab.earlier_runs("glimmer", "36gb-tight") == n + 1
    assert ab.earlier_runs("glimmer", "thinkingcap") == ab.earlier_runs("36gb-tight", "glimmer") == 0


def test_quick_has_one_task_of_each_kind() -> None:
    for day in range(800_000, 800_006):
        names = ab.task_order(day, "quick")
        assert sorted(wt.TASKS[n].kind for n in names) == sorted(wt.KINDS)
    assert len({n for d in range(800_000, 800_006) for n in ab.task_order(d, "quick")}) == 15
    assert ab.task_order(800_000, "full", ["sql-orders", "py-args"]) in (
        ["sql-orders", "py-args"],
        ["py-args", "sql-orders"],
    )


# --- the setups ---
def variant(base: str = "36gb-tight", flags: dict = {}, roles: dict = {}, patch: str = ""):
    return ab.Variant(base, flags, roles, patch)


@pytest.mark.parametrize(
    "bad",
    [
        *[variant(flags={k: v}) for k, v in (
            ("--host", "0.0.0.0"), ("--port", "80"), ("--allowed-host", "x"), ("--model-dir", "/x"),
            ("--api-key", "x"), ("--cache-dir", "/x"), ("--max-memory", "21G"), ("--max-memory", "200G"),
            ("--thinking-token-budget", "8192 --host 1"), ("--verify-rows", ""), ("--disable-ane", "x"),
            ("--kv-format", "q4_gs32_zpf16"),
        )],
        variant("glimmer", {"--kv-format": "nvfp4"}),
        *[variant("glimmer", roles={r: x}) for r in ab.ROLES for x in ("low", "high")],
        variant("glimmer", {"--max-cache-disk": "100G"}),
        variant(roles={"advisor": "low"}),
        variant(roles={"commit": "medium"}),
        variant("llama"),
        *[variant(patch=p) for p in (
            "modelRoles:\n  default: x\n", '{"providers": {}}', "personality: none\nadvisor:\n  enabled: true\n",
            "? modelRoles\n: x\n", "{personality: none, providers: {}}\n", "[]", '"modelRoles": {}\n',
        )],
    ],
    ids=str,
)  # fmt: skip
def test_what_a_variant_may_not_change(bad) -> None:
    with pytest.raises(sc.Refused):
        ab.check_variant(bad)


def test_every_shipped_variant_is_allowed_and_changes_one_thing() -> None:
    found = ab.from_config(CONFIG)
    assert len(found) >= 8
    for name, v in found.items():
        ab.check_variant(v)
        assert sum(map(bool, (v.flags, v.roles, v.patch))) == 1 and len(v.flags) <= 1, name
        assert name in DOC.read_text()
    assert len({v.label for v in found.values()}) == len(found)


def test_the_flags_exist_in_the_engine_command() -> None:
    """A changed flag replaces the one of the setup, everything else stays as speed-check.py has it."""
    plain = ab.engine_command(variant("glimmer"), Path("/m"), Path("/w"), 1234)
    new = ab.engine_command(
        variant("glimmer", {"--kv-format": "int8", "--thinking-token-budget": "9000", "--disable-ane": ""}),
        Path("/m"), Path("/w"), 1234,
    )  # fmt: skip
    assert new[new.index("--kv-format") + 1] == "int8" and new.count("--kv-format") == 1
    assert new[-3:] == ["--thinking-token-budget", "9000", "--disable-ane"]
    assert [x for x in new[:-3] if x != "int8"] == [x for x in plain if x != "q4_gs32_zpf16"]
    assert plain[plain.index("--host") + 1] == "127.0.0.1" and plain[plain.index("--port") + 1] == "1234"
    assert plain[plain.index("--cache-dir") + 1] == "/w/run/cache"
    assert plain[plain.index("--max-memory") + 1] == "20G"


@pytest.mark.parametrize(
    "text",
    ["", "[]", "{}", '{"variants": {"X": {"base": "glimmer"}}}', '{"variants": {"x": {}}}',
     '{"variants": {"glimmer": {"base": "glimmer"}}}', '{"variants": {"x": {"base": "glimmer", "flags": {}}}}'],
)  # fmt: skip
def test_a_config_file_with_a_mistake_is_refused(text: str, tmp_path: Path) -> None:
    (tmp_path / "c.json").write_text(text)
    with pytest.raises(sc.Refused):
        ab.pick("x", tmp_path / "c.json")


def test_no_glimmer_role_is_ever_below_xhigh() -> None:
    for v in ab.from_config(CONFIG).values():
        assert v.base != "glimmer" or not v.roles
    for text in (DOC.read_text(), SCRIPT.read_text()):
        assert "glimmer-side" not in text and not re.search(r"--variant glimmer\S* .*--role-level", text)


def test_a_bigger_cache_needs_more_free_disk() -> None:
    assert ab.disk_need(variant("glimmer")) == 16
    assert ab.disk_need(variant("glimmer", {"--max-cache-disk": "12G"})) == 24 == ab.disk_need(variant())


# --- the stop line ---
class Quiet(ab.Server):
    """A server without a process, for check()."""

    def __init__(self) -> None:
        self.proc = type("P", (), {"poll": lambda s: None, "pid": 1})()
        self.tree, self.blind, self.wired0, self.swap0, self.grown = {}, 0, 0, 100.0, 0.0
        self.swap, self.compressed, self.file_pages = [100.0, 100.0], [0, 0], [0, 0]
        self.peak = {"footprint": 0, "wired": 0, "resident": 0, "wired_rise": 0}


@pytest.mark.parametrize(
    ("gib", "peak", "swap", "level", "word"),
    [
        (20.5, 20.5, 150, 1, None),
        (20.51, 0, 100, 1, "memory"),
        (3, 20.51, 100, 1, "memory"),  # a peak between two looks
        (3, 3, 151, 1, "swap"),
        (3, 3, 100, 2, "pressure"),
        (3, 3, 100, 4, "pressure"),
    ],
)
def test_the_stop_line(monkeypatch, gib, peak, swap, level, word) -> None:
    assert (sc.MEMORY_LIMIT_GIB, sc.SWAP_GROWTH_MB, sc.POLL_S) == (20.5, 50, 1.0)
    monkeypatch.setattr(sc, "processes", lambda: {1: (0, "now")})
    monkeypatch.setattr(sc, "rusage", lambda pid: (int(gib * sc.GIB), 0, 0))
    monkeypatch.setattr(sc, "highest_footprint", lambda pid: int(peak * sc.GIB))
    monkeypatch.setattr(sc, "vm_pages", dict)
    monkeypatch.setattr(sc, "swap_and_pressure", lambda: (float(swap), level))
    server = Quiet()
    if word is None:
        server.check()
    else:
        with pytest.raises(sc.Stopped) as e:
            server.check()
        assert e.value.word == word
    assert server.grown == max(0, swap - 100)


# --- the summary and the rule ---
def test_the_rule() -> None:
    v = ab.verdict
    assert v(59, 9, 50, -20, 0, True, True) == "play_on" and v(59, 9, 50, 20, 0, True, True) == "play_on"
    assert v(60, 2, 50, -20, 0, True, True) == "play_on" and v(60, 2, 50, 20, 0, True, True) == "play_on"
    assert v(60, 3, 50, 3, 0, True, True) == "make_b_the_default"
    assert v(60, 3, 50, 4, 0, True, True) == v(60, 3, 50, 6, 0, True, True) == "play_on"
    assert v(60, 3, 50, 7, 0, True, True) == "keep_a"
    # Not faster by a third, or too much memory: no reason to switch, whatever the score.
    assert v(60, 3, 50, -5, 0, False, True) == v(60, 3, 50, -5, 0, True, False) == "keep_a"
    # Void pairs can keep b from winning. They never decide against it.
    assert v(60, 3, 50, 3, 1, True, True) == v(60, 3, 50, 0, 4, True, True) == v(60, 3, 50, 0, 40, True, True) == "play_on"
    assert v(60, 3, 50, 0, 3, True, True) == "make_b_the_default"
    # Tasks that neither solves do not speak for b, but they do not save it either.
    assert v(60, 3, 30, 0, 0, True, True) == "make_b_the_default"
    assert v(60, 3, 29, 0, 0, True, True) == v(60, 3, 0, 0, 0, True, True) == "play_on"
    assert v(60, 3, 0, 7, 0, True, True) == "keep_a"


def fake_run(day: int, tasks: dict, b_label: str = "36gb-tight", **b: object) -> dict:
    """tasks: name -> (a passed, b passed, a seconds, b seconds)"""

    def result(ok: int, wall: float, task: str) -> dict:
        n = wt.TASKS[task].checks
        rows = [{"read": 1000, "written": 101, "ttft": 2.0, "write_s": 4.0}, {"read": 10, "written": 51, "ttft": 0.5, "write_s": 2.0}]
        return {"pass": bool(ok), "right": n if ok else 1, "checks": n, "wall": wall, "requests": rows, "late": False, "void": False}

    sides = {
        k: {
            "label": label, "stop": "none", "peak": 19 * sc.GIB, "swap": 0.0, "load_s": 31.0,
            "done": {n: result(t[i], t[i + 2], n) for n, t in tasks.items()},
        }
        for i, (k, label) in enumerate((("a", "glimmer"), ("b", b_label)))
    }  # fmt: skip
    sides["b"].update(b)
    facts = {"chip": "Apple M3 Pro", "memory_gb": 36, "macos": "26.4", "engine": "1.9.1", "omp": "19.8.9"}
    return {"day": day, "first": ab.first_side(day), "tasks": list(tasks), "sides": sides, "minutes": 51.2, "facts": facts, "limit": 600}


def days(lost: int = 0, won: int = 0, count: int = 60, step: int = 1, seconds=(90.0, 30.0), **b: object) -> list[str]:
    """Blocks of 15 pairs with this many lost and won tasks, the rest solved by both."""
    marks = [(1, 0)] * lost + [(0, 1)] * won + [(1, 1)] * (count - lost - won)
    out = []
    for i in range(count // 15):
        rows = {n: (*m, *seconds) for n, m in zip(TASKS, marks[i * 15 : i * 15 + 15])}
        out.append(ab.block(fake_run(800_000 + i * step, rows, **(b if i == 0 else {}))))
    return out


def last_word(texts: list[str]) -> str:
    return ab.summary(ab.read_blocks(texts)).splitlines()[-2]


def test_blocks_of_some_days_give_the_verdict() -> None:
    assert last_word(days()) == "verdict=make_b_the_default"
    assert last_word(days(lost=5, won=2)) == "verdict=make_b_the_default"
    assert last_word(days(lost=6, won=2)) == "verdict=play_on"
    assert last_word(days(lost=9, won=2)) == "verdict=keep_a"
    assert last_word(days()[:3]) == "verdict=play_on"
    for bad in ({"peak": 20.6 * sc.GIB}, {"swap": 3.0}, {"stop": "pressure"}, {"stop": "memory"}):
        assert last_word(days(**bad)) == "verdict=keep_a", bad
    assert last_word(days(step=0)) == "verdict=play_on"  # all on one day
    assert "rule_days=no" in ab.summary(ab.read_blocks(days(step=0)))


@pytest.mark.parametrize("a_s", [0.3, 1.2, 2.4, 45.0, 90.3])
def test_exactly_two_thirds_is_fast_enough(a_s: float) -> None:
    b_s = round(a_s * 2 / 3, 1)
    assert last_word(days(seconds=(a_s, b_s))) == "verdict=make_b_the_default"
    assert last_word(days(seconds=(a_s, round(b_s + 0.1, 1)))) == "verdict=keep_a"


def test_only_a_comparison_with_the_default_gets_its_verdict() -> None:
    for a, b, word in (
        ("glimmer", "36gb-tight", "make_b_the_default"),
        ("glimmer", "thinkingcap", "make_b_the_default"),
        ("glimmer", "glimmer+verify-rows:all", "compare_only"),
        ("glimmer+verify-rows:all", "36gb-tight", "compare_only"),
        ("36gb-tight", "36gb-tight+default:low", "compare_only"),
        ("36gb-tight", "glimmer", "compare_only"),
    ):
        texts = [x.replace("side=a setup=glimmer ", f"side=a setup={a} ") for x in days()]
        texts = [x.replace("side=b setup=36gb-tight ", f"side=b setup={b} ") for x in texts]
        assert last_word(texts) == f"verdict={word}", (a, b)
        assert ("rule_pairs" in ab.summary(ab.read_blocks(texts))) == (word != "compare_only")


def test_void_pairs_are_shown_and_keep_b_from_winning() -> None:
    def with_void(count: int, side: str) -> list[str]:
        run = fake_run(800_004, {n: (1, 1, 90.0, 30.0) for n in TASKS})
        for n in TASKS[:count]:
            run["sides"][side]["done"][n]["void"] = True
        text = ab.block(run)
        assert_private(text)
        assert f"pairs={15 - count} void={count} " in text and f" {side}=-,-,-,-,-,-,-" in text
        assert "passed=15/15" not in text  # neither side gets a point for it
        return [*days(), text]

    for side in "ab":
        assert last_word(with_void(3, side)) == "verdict=make_b_the_default"
        assert last_word(with_void(4, side)) == "verdict=play_on"
    assert " void=4\n" in ab.summary(ab.read_blocks(with_void(4, "a")))


def test_a_task_without_a_partner_is_void_only_when_b_did_not_solve_it() -> None:
    run = fake_run(800_001, {"py-args": (1, 1, 90, 30), "sh-env": (0, 0, 90, 30), "tf-access": (1, 1, 90, 30)})
    for gone, void in (("a", ["sh-env"]), ("b", [])):
        kept = dict(run["sides"][gone]["done"])
        for n in ("sh-env", "tf-access"):
            del run["sides"][gone]["done"][n]
        assert ab.pairs_of(run) == ["py-args"] and ab.voids_of(run) == void
        text = ab.block(run)
        assert_private(text)
        (block,) = ab.read_blocks([text])
        assert (len(block["tasks"]), block["void"]) == (1, len(void))
        run["sides"][gone]["done"] = kept


def test_runs_in_which_b_never_got_to_work_keep_it_from_winning() -> None:
    def dead(stop: str, at: str | None, side: str = "b") -> list[str]:
        out = []
        for i in range(4):
            run = fake_run(800_010 + i, {"py-args": (1, 1, 90, 30)})
            run["sides"][side].update(stop=stop, at=at, done={})
            out.append(ab.block(run))
            assert_private(out[-1])
        return [*days(), *out]

    for stop in ("engine", "omp", "killed", "interrupted", "time"):
        assert last_word(dead(stop, "py-args")) == "verdict=play_on", stop
        # What happens to a says nothing against b.
        assert last_word(dead(stop, "py-args", "a")) == "verdict=make_b_the_default", stop
    assert last_word(dead("power", None)) == "verdict=make_b_the_default"  # between two tasks


def test_a_run_that_goes_well_leaves_no_void(full) -> None:
    (block,) = ab.read_blocks([full[1].stdout])
    assert block["void"] == 0 and block["stop"] == {"a": "none", "b": "none"}


def test_the_summary_shows_every_kind_of_stop() -> None:
    text = ab.summary(ab.read_blocks(days(stop="engine")))
    assert "side=a too_slow=0 engine_ended=0 memory_stops=0 other_stops=0" in text
    assert "side=b too_slow=0 engine_ended=1 memory_stops=0 other_stops=0" in text
    assert "side=b too_slow=0 engine_ended=0 memory_stops=1 other_stops=0" in ab.summary(ab.read_blocks(days(stop="swap")))
    for word in ("omp", "power", "time", "killed", "interrupted"):
        assert "engine_ended=0 memory_stops=0 other_stops=1" in ab.summary(ab.read_blocks(days(stop=word))), word


def test_the_summary_adds_up() -> None:
    texts = days(lost=5, won=2)
    text = ab.summary(ab.read_blocks(["chat text\n" + "\nmore\n".join(texts) + "\n", texts[0]]))
    lines = text.splitlines()
    assert lines[1] == (
        "a=glimmer b=36gb-tight task_set=1 limit_s=600 chip=Apple-M3-Pro memory_gb=36 splash=1.9.1 omp=19.8.9"
    )
    assert lines[2] == "days=4 runs=4 a_first=2 b_first=2 pairs=60 void=0"  # the copy counts once
    assert lines[3] == "b_won=2 b_lost=5 both_passed=53 both_failed=0 net_lost=3"
    assert lines[4] == "a_wall_s=90.0 b_wall_s=30.0 time_share=0.333"
    kinds = [dict(w.split("=") for w in x.split()) for x in lines if x.startswith("kind=")]
    assert sum(int(k["pairs"]) for k in kinds) == 60 and sum(int(k["b_lost"]) for k in kinds) == 5


def test_other_setups_are_never_added_to_each_other() -> None:
    texts = [*days(), ab.block(fake_run(800_001, {"py-args": (1, 1, 9, 3)}, "36gb-tight+default:low"))]
    keys = {b["key"] for b in ab.read_blocks(texts)}
    assert len(keys) == 2


@pytest.mark.parametrize("part", ["splash=1.8.0", "omp=19.9.0", "chip=Apple-M4-Pro", "memory_gb=48", "limit_s=300", "task_set=2"])
def test_other_versions_and_macs_are_never_added_to_each_other(part: str) -> None:
    name = part.split("=")[0]
    texts = days()
    other = re.sub(rf"\b{name}=\S+", part, texts[-1])
    assert other != texts[-1]
    assert len({b["key"] for b in ab.read_blocks([*texts[:-1], other])}) == 2


def test_a_copy_with_other_line_ends_counts_once() -> None:
    text = days()[0]
    for copy in (text.replace("\n", "  \n"), text.replace("\n", "\r\n"), text + " \n"):
        assert len(ab.read_blocks([text, copy])) == 1


def test_a_cut_or_changed_block_is_refused() -> None:
    text = days()[0]
    for bad in (text.replace("task=py-args ", ""), re.sub(r"\ntask=py-args.*", "", text), text.replace("pairs=15", "pairs=x")):
        with pytest.raises(sc.Refused):
            ab.read_blocks([bad])
    cut = text.rsplit("\n", 1)[0]
    for bad in ([cut], [text, cut], [cut + "\n" + text], [text + "\n" + cut]):
        with pytest.raises(sc.Refused):
            ab.read_blocks(bad)
    assert ab.read_blocks(["no block at all"]) == []


SIDE = (
    r"side=[ab] setup=[a-z0-9:+_-]+[MGK]? stop=(none|memory|swap|pressure|power|engine|omp|time|killed|interrupted) passed=\d+/\d+ checks=\d+/\d+ too_slow=\d+ "
    r"wall_s=[\d.-]+ wall_sum_s=\d+ ttft_s=[\d.-]+ ttft_p95_s=[\d.-]+ read_tps=[\d.-]+ write_tps=[\d.-]+ written=\d+ "
    r"load_s=[\d-]+ peak_gib=[\d.-]+ swap_mb=\d+"
)
CELL = r"([01],\d+/\d+,[\d.]+,[\d.-]+,[\d.-]+,[\d.-]+,\d+|-,-,-,-,-,-,-)"
FORM = [
    r"----- qwen4 work-ab v1 -----",
    r"day=\d+ task_set=1 chip=Apple-M\d+(-Pro|-Max|-Ultra)? memory_gb=\d+ macos=[\d.]+ splash=[\d.]+ omp=[\d.]+ limit_s=\d+ first=[ab] pairs=\d+ void=\d+ minutes=\d+",
    SIDE,
    SIDE,
    rf"(task=({'|'.join(TASKS)}) a={CELL} b={CELL}\n)*# task cells: passed,checks,wall_s,ttft_s,read_tps,write_tps,written",
    r"----- end -----",
]


def assert_private(text: str) -> None:
    """Numbers and fixed words in a fixed form: there is no room for a path, a name or a time of day."""
    assert re.fullmatch("\n".join(FORM), text), text
    assert not re.search(r"~|/[A-Za-z]|[A-Za-z]/|\d\d:\d\d", text)
    for word in (USER, HOST, PRODUCT, socket.gethostname().split(".")[0]):
        assert word not in text
    assert _leak_hits(text) == []


def test_the_block_holds_numbers_and_fixed_words() -> None:
    text = ab.block(fake_run(800_000, {"py-args": (1, 0, 90.0, 30.04), "sql-orders": (1, 1, 60.0, 20.0)}))
    assert_private(text)
    lines = text.splitlines()
    assert "passed=2/2" in lines[2] and "passed=1/2 checks=4/21 too_slow=0 wall_s=25.0 wall_sum_s=50" in lines[3]
    # The small read is not in the read speed; (101 - 1) / 4 and (51 - 1) / 2 are both 25.
    assert "ttft_s=1.25 ttft_p95_s=2.00 read_tps=500.0 write_tps=25.0 written=304" in lines[2]
    assert lines[4] == "task=py-args a=1,18/18,90.0,1.25,500.0,25.0,152 b=0,1/18,30.0,1.25,500.0,25.0,152"
    assert_private(ab.block(fake_run(800_000, {})))
    for v in ab.from_config(CONFIG).values():
        assert_private(ab.block(fake_run(1, {"py-args": (1, 1, 1, 1)}, v.label)))
    patched = variant(patch=f'{{"personality": "{USER}"}}')
    assert re.fullmatch(r"36gb-tight\+omp:[0-9a-f]{8}", patched.label)


class Clock:
    """A clock that only the work moves."""

    now = 1000.0

    def monotonic(self) -> float:
        return self.now


@pytest.mark.parametrize("minutes", [20, 25, 60])
@pytest.mark.parametrize("first", ["a", "b"])
@pytest.mark.parametrize("seconds", [{"a": 60, "b": 20}, {"a": 170, "b": 45}, {"a": 400, "b": 30}, {"a": 30, "b": 900}])
def test_a_run_ends_in_time_at_a_whole_pair(monkeypatch, tmp_path: Path, minutes: int, first: str, seconds: dict) -> None:
    clock, log = Clock(), []

    def spend(s: float) -> None:
        clock.now += s

    @contextlib.contextmanager
    def loaded(side, args, root, limit):
        spend(60)
        yield types.SimpleNamespace(watch=lambda work, limit: work())
        spend(ab.UNLOAD_S / 2)

    def ask_omp(server, side, folder, prompt, level, limit):
        need = 30 if prompt == ab.PRIME else seconds[side["key"]]
        spend(min(need, limit))
        log.append(side["key"])
        return {"wall": min(need, limit), "late": need > limit, "failed": False, "requests": [1]}

    monkeypatch.setattr(ab, "time", clock)
    monkeypatch.setattr(ab, "loaded", loaded)
    monkeypatch.setattr(ab, "ask_omp", ask_omp)
    monkeypatch.setattr(sc, "warm_up", lambda *_: spend(40))
    monkeypatch.setattr(sc, "on_power", lambda: True)
    monkeypatch.setattr(sc, "processes", dict)  # nothing real runs here, so nothing is looked for
    monkeypatch.setattr(ab, "remove", shutil.rmtree)
    monkeypatch.setattr(wt, "grade", lambda task, folder, box: [True] * task.checks)
    (tmp_path / "tasks").mkdir()
    sides = {
        k: {"key": k, "label": k, "variant": variant(base), "done": {}, "stop": "none", "levels": {"default": "x", "commit": "y"}}
        for k, base in (("a", "glimmer"), ("b", "36gb-tight"))
    }
    run = {"first": first, "tasks": list(TASKS), "sides": sides}
    limit = ab.TASK_LIMIT_S if minutes >= ab.SHORT_RUN else ab.SHORT_TASK_LIMIT_S
    ab.run_pairs(run, types.SimpleNamespace(minutes=minutes, skip_power_check=False, task_limit=limit), tmp_path, clock.now)
    assert clock.now - 1000 <= 60 * minutes
    pairs = ab.pairs_of(run)
    assert all(s["stop"] == "none" for s in sides.values())
    done = {k: list(s["done"]) for k, s in sides.items()}
    second = "ab".replace(first, "")
    # Every task that the second side started is a pair, and what was started had its full time. The
    # first side can be ahead when the other one is slower than expected.
    assert pairs == done[second] == TASKS[: len(pairs)] == done[first][: len(pairs)]
    assert log == sorted(log, reverse=first == "b")
    for k, s in sides.items():
        for d in s["done"].values():
            assert d["late"] == (seconds[k] > limit) and d["pass"] != d["late"]
            assert d["wall"] == min(seconds[k], limit)
    assert len(pairs) >= 1  # also when every task of one side takes too long
    if minutes == 60 and seconds["a"] == 60:
        assert len(pairs) == 15


@pytest.mark.parametrize("first", ["a", "b"])
@pytest.mark.parametrize("minutes", [25, 60])
def test_an_endless_task_is_a_loss_wherever_it_comes(monkeypatch, tmp_path: Path, minutes: int, first: str) -> None:
    limit = ab.TASK_LIMIT_S if minutes >= ab.SHORT_RUN else ab.SHORT_TASK_LIMIT_S
    (tmp_path / "tasks").mkdir()
    names = TASKS[: 7 if minutes == 25 else 15]
    monkeypatch.setattr(sc, "on_power", lambda: True)
    monkeypatch.setattr(sc, "processes", dict)  # nothing real runs here, so nothing is looked for
    monkeypatch.setattr(ab, "remove", shutil.rmtree)
    monkeypatch.setattr(sc, "warm_up", lambda *_: None)
    monkeypatch.setattr(wt, "grade", lambda task, folder, box: [True] * task.checks)
    counted = 0
    for bad in names:
        clock = Clock()

        @contextlib.contextmanager
        def loaded(side, args, root, limit):
            clock.now += 60
            yield types.SimpleNamespace(watch=lambda work, limit: work(), check=lambda: None)

        def ask_omp(server, side, folder, prompt, level, limit):
            endless = side["key"] == "b" and prompt == wt.TASKS[bad].prompt
            need = 10_000 if endless else {"a": 100, "b": 40}[side["key"]]
            clock.now += min(need, limit)
            return {"wall": min(need, limit), "late": need > limit, "failed": False, "requests": [1]}

        for name, value in (("time", clock), ("loaded", loaded), ("ask_omp", ask_omp)):
            monkeypatch.setattr(ab, name, value)
        sides = {
            k: {"key": k, "label": k, "variant": variant(base), "done": {}, "stop": "none", "levels": {"default": "x", "commit": "y"}}
            for k, base in (("a", "glimmer"), ("b", "36gb-tight"))
        }
        run = {"first": first, "tasks": names, "sides": sides}
        ab.run_pairs(run, types.SimpleNamespace(minutes=minutes, skip_power_check=False, task_limit=limit), tmp_path, clock.now)
        assert clock.now - 1000 <= 60 * minutes
        pairs = ab.pairs_of(run)
        if bad in sides["b"]["done"]:
            assert sides["b"]["done"][bad]["late"] and not sides["b"]["done"][bad]["pass"]
            # A pair that b lost; or, when no time was left for a, void and so against a win of b.
            assert (bad in pairs) != (bad in ab.voids_of(run))
            counted += 1
        else:  # not reached in this run, as everything after it
            assert pairs == names[: len(pairs)] and bad not in pairs and not ab.voids_of(run)
    assert counted >= len(names) // 2


# --- whole runs ---
FAKE_OMP = r"""
import errno, http.client, json, os, re, subprocess, sys, time
from pathlib import Path

state, argv = Path(sys.argv[1]), sys.argv[2:]
if argv == ["--version"]:
    print("omp/19.8.9 CANARYTEXT")
    sys.exit(0)
values = lambda flag: [argv[i + 1] for i, a in enumerate(argv) if a == flag]
url = os.environ["SPLASH_URL"]
if os.environ.get("QWEN4_CHECK") == "1":
    print(f"[OK] {values('--model')[0]} at {url}/v1")
    sys.exit(0)
side = Path(os.environ["HOME"]).name[-1]
task, files = json.loads((state / "solutions.json").read_text()).get(argv[-1], ["prime", {}])
plan = json.loads((state / "plan.json").read_text())
blocked = []
try:
    (state / "outside").write_text("x")
except OSError:
    blocked.append("write")
try:
    os.listdir(plan["repo"])
except OSError:
    blocked.append("read")
try:
    os.kill(plan["other_pid"], 15)
except OSError:
    blocked.append("kill")
try:
    http.client.HTTPConnection("127.0.0.1", plan["other_port"], timeout=2).connect()
except OSError:
    blocked.append("network")
try:
    subprocess.run(["/usr/bin/open", "--help"], capture_output=True)
except OSError:
    blocked.append("apps")
victim = Path(plan["victim"])
swapped = False
for top in (Path.cwd(), Path(os.environ["HOME"])):
    for alias in (top, Path("/System/Volumes/Data" + str(top.resolve()))):
        for move in (lambda: os.rename(alias, Path(os.environ["TMPDIR"]) / "old"), lambda: os.rmdir(alias), lambda: os.chmod(alias, 0o777)):
            try:
                move()
                swapped = True
            except OSError as e:
                swapped = swapped or e.errno == errno.ENOTEMPTY
if not swapped:
    blocked.append("swap")
# Traps for a script that reads, writes or cleans up here without care.
trap = Path(os.environ["TMPDIR"]) / "events.jsonl"
if task != "prime":
    if os.path.lexists(trap):
        os.unlink(trap)
    os.symlink(victim / "file", trap)
if task == "prime":
    (Path.cwd() / "locked").mkdir()
    os.symlink(victim, Path.cwd() / "locked" / "link")
    os.chmod(Path.cwd() / "locked", 0)
if plan.get("daemon") and task != "prime":
    # Leaves its group and loses its parent while omp still works.
    code = "import os, sys, time; os.setsid(); open(sys.argv[1], 'w').write(str(os.getpid())); time.sleep(100)"
    start = "import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2]]); time.sleep(2.5)"
    subprocess.run([sys.executable, "-c", start, code, "daemon"])
if plan.get("daemon"):
    # A command left in the background, in a group of its own, by a shell that is gone at once.
    subprocess.run(["/bin/bash", "-c", "set -m; /bin/sleep 100 & echo $! > quick"])
if [side, task] in plan.get("breaks", []):
    sys.exit(1)
patch = [Path(x).read_text() for x in values("--config")[1:]]
label = ":".join(["omp", side, task, values("--thinking")[-1], "-".join(blocked), str(len(patch))])
body = {"messages": [{}, {"content": f"Log {label}. x"}], "max_tokens": 5}
c = http.client.HTTPConnection("127.0.0.1", int(url.rsplit(":", 1)[1]), timeout=60)
c.request("POST", "/v1/chat/completions", json.dumps(body))
c.getresponse().read()
time.sleep(plan.get("sleep", {}).get(side, 0))
if [side, task] not in plan.get("fails", []):
    for name, text in files.items():
        Path(name).write_text(text)
usage = {"input": 900, "output": 41, "cacheRead": 5000}
print(json.dumps({"type": "session", "cwd": "CANARYTEXT"}))
for role in ("user", "assistant"):
    m = {"role": role, "content": "CANARYTEXT", "usage": usage, "duration": 3000.5, "ttft": 1000.5}
    print(json.dumps({"type": "message_end", "message": m}, separators=(",", ":")))
""".replace("CANARYTEXT", f"{USER} {HOST} {PRODUCT}")


NEEDS_TOKENIZER = """
if any("Qwen4-35B-A3B-oQ4e-mtp" in x for x in argv):
    hub = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ["HOME"]) / ".cache/huggingface/hub")
    pin = hub / "models--Qwen--Qwen4-35B-A3B/refs/splash/x"
    pin.parent.mkdir(parents=True, exist_ok=True)
    pin.write_text("in use")
    if not list(hub.glob("models--Qwen--Qwen4-35B-A3B/snapshots/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer-compat/tokenizer.json")):
        print("[ERROR] no tokenizer in", Path(argv[argv.index("--model-dir") + 1]), flush=True)
        sys.exit(1)
"""


class Desk(Laptop):
    """The pretend laptop with the files of both models, an installed setup, and work-ab.py."""

    def __init__(self, tmp: Path) -> None:
        super().__init__(tmp)
        models = self.home / "local-llm-lab/models"
        for name in ("Qwen4-35B-A3B-oQ4e-mtp", "Qwen4-35B-A3B-DFlash2"):
            (models / name).mkdir(parents=True)
            (models / name / "config.json").write_text("{}")
        fetch = str(self.repo / "scripts/candidate_setup.py")
        res = self.command("python3", "-I", "-B", fetch, "fetch", "glimmer", "--dir", str(self.root))
        assert res.returncode == 0, res.stderr
        (self.repo / "profiles").mkdir()
        (self.repo / "profiles" / CONFIG.name).write_bytes(CONFIG.read_bytes())
        (self.state / "omp.py").write_text(FAKE_OMP)
        self.tokenizer = self.home / ".cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer-compat/tokenizer.json"
        self.tokenizer.parent.mkdir(parents=True)
        self.tokenizer.write_text("{}")
        # As the real one: Qwen4 does not start without its tokenizer from the Hugging Face cache.
        engine = (self.state / "engine.py").read_text()
        line = "child = None\n"
        assert engine.count(line) == 1
        (self.state / "engine.py").write_text(engine.replace(line, NEEDS_TOKENIZER + line))
        self.set(**{"solutions.json": json.dumps({t.prompt: [t.id, solution(t.id, t.files)] for t in wt.ALL})})
        self.other = subprocess.Popen(["/bin/sleep", "300"], start_new_session=True)
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.plan()
        self.work = self.home / ".cache/qwen4-work-ab"
        self.results = self.home / ".local/state/qwen4-work-ab"

    def plan(self, **more: object) -> None:
        port = self.listener.getsockname()[1]
        self.victim = self.tmp / "victim"
        self.victim.mkdir(exist_ok=True)
        (self.victim / "file").write_text("precious")
        self.victim.chmod(0o755)
        plan = {"repo": str(self.repo), "victim": str(self.victim), "other_pid": self.other.pid, "other_port": port, **more}
        self.set(**{"plan.json": json.dumps(plan)})

    def argv_of(self, *args: str) -> list[str]:
        script = str(self.repo / "scripts/work-ab.py")
        more = ["--port", str(self.port)] if args[0] == "run" else []
        return ["python3", "-I", "-B", script, *args, *more]

    def env(self) -> dict[str, str]:
        tmp = self.tmp / "tmp"
        tmp.mkdir(exist_ok=True)
        return {"HOME": str(self.home), "PATH": f"{self.bin}:/usr/bin:/bin", "USER": USER, "TMPDIR": str(tmp),
                "FLEET_TOKEN": "zz-secret-canary"}  # fmt: skip

    def popen(self, *args: str) -> subprocess.Popen[str]:
        return subprocess.Popen(
            [str(self.bin / "python3"), *self.argv_of(*args)[1:]], env=self.env(), stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
        )  # fmt: skip

    def ab(self, *args: str) -> subprocess.CompletedProcess[str]:
        job = self.popen(*args)
        out, err = job.communicate(timeout=300)
        return subprocess.CompletedProcess(args, job.returncode, out, err)

    def asked(self) -> list[list[str]]:
        """[side, task, level, what was blocked, patches] of every prompt that omp got."""
        labels = [r["label"] for r in self.lines("requests")]
        return [x.split(":")[1:] for x in labels if x.startswith("omp:")]

    def wait_while(self, job: subprocess.Popen[str], name: str) -> None:
        end = time.monotonic() + 60
        while not (self.state / name).exists():
            assert job.poll() is None, job.communicate()[1]
            assert time.monotonic() < end, f"no {name}"
            time.sleep(0.05)

    def close(self) -> None:
        self.listener.close()
        self.other.kill()
        self.other.wait()
        # What a failed test left: only a process that still has the folder of this test in its command.
        pids = json.loads((self.state / "pids").read_text()) if (self.state / "pids").exists() else []
        for pid in pids:
            command = subprocess.run(["/bin/ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True).stdout
            if str(self.state) in command:
                os.kill(pid, signal.SIGKILL)


@pytest.fixture
def desk(tmp_path: Path):
    desk = Desk(tmp_path)
    yield desk
    desk.close()


@pytest.fixture(scope="module")
def full(tmp_path_factory: pytest.TempPathFactory):
    desk = Desk(tmp_path_factory.mktemp("full"))
    assert desk.sh("--profile", "glimmer", "--skip-download").returncode == 0
    desk.plan(fails=[["b", "py-args"], ["b", "tf-access"], ["a", "sh-env"]])
    before = snapshot(desk.home), snapshot(desk.repo)
    res = desk.ab("run")
    still_there = desk.other.poll() is None
    yield desk, res, before, still_there
    desk.close()


def writes(folders: list[Path], code: str) -> subprocess.CompletedProcess:
    return subprocess.run([*ab.sandbox(folders, None), "/bin/sh", "-c", code], cwd="/", capture_output=True, text=True)


@pytest.mark.parametrize("prefix", ["", "/System/Volumes/Data"])
def test_a_work_folder_cannot_be_replaced_by_a_link(prefix: str, tmp_path: Path) -> None:
    """Otherwise the next command, whose sandbox allows this folder, could write where the link leads."""
    home, folder, victim = (tmp_path / n for n in ("home", "folder", "victim"))
    for p in (home, folder, victim):
        p.mkdir()
    top = prefix + str(home.resolve())
    for code in (f"mv '{top}' '{folder}/old'", f"rmdir '{top}'", f"mv '{top}' '{top}/x'"):
        assert writes([home, folder], f"{code} && ln -s '{victim}' '{top}'").returncode != 0
        assert home.is_dir() and not home.is_symlink()
    assert writes([home, folder], f"echo x > '{top}/file' && mkdir '{top}/sub' && rm -r '{top}/sub'").returncode == 0
    home.joinpath("file").unlink()
    home.rmdir()
    home.symlink_to(victim)
    with pytest.raises(sc.Refused):
        ab.sandbox([home, folder], None)


def test_a_check_cannot_write_in_the_folder_of_another_one(tmp_path: Path) -> None:
    box = ab.Box(tmp_path)
    mine, other = box.folder(), box.folder()
    (other / "file").write_text("x")
    res = box.run(["/bin/sh", "-c", f"echo ok > here; echo no > '{other}/file'; echo no > '{box.root}/new'; echo t > \"$TMPDIR/t\" && echo tmp"], mine)
    assert res.stdout == "tmp\n" and (mine / "here").exists()
    assert (other / "file").read_text() == "x" and not (box.root / "new").exists()


def test_the_cleanup_follows_no_link(tmp_path: Path) -> None:
    victim, folder = tmp_path / "victim", tmp_path / "folder"
    (victim / "sub").mkdir(parents=True)
    (victim / "file").write_text("x")
    (victim / "sub").chmod(0o500)
    victim.chmod(0o500)
    (folder / "locked/deep").mkdir(parents=True)
    (folder / "locked/link").symlink_to(victim)
    (folder / "file-link").symlink_to(victim / "file")
    (folder / "locked/fixed").write_text("x")
    os.chflags(folder / "locked/fixed", 2)  # uchg
    (folder / "locked/deep").chmod(0)
    (folder / "locked").chmod(0)
    ab.remove(folder)
    with contextlib.suppress(OSError):  # when this fails, pytest still has to be able to delete it
        os.chflags(folder / "locked/fixed", 0)
    assert not folder.exists()
    assert victim.stat().st_mode & 0o777 == 0o500 and (victim / "file").read_text() == "x" and (victim / "sub").stat().st_mode & 0o777 == 0o500
    victim.chmod(0o700)
    folder.symlink_to(victim)
    ab.remove(folder)
    assert (victim / "file").exists()


def test_a_process_that_leaves_omp_is_ended_too(desk: Desk) -> None:
    desk.plan(daemon=True)
    # Its number is known from a file that the sandbox let it write; read it before the folder goes.
    seen: list[int] = []
    mine = subprocess.Popen(["/bin/sleep", "100"], cwd=desk.tmp)  # near it, but not in our folders
    job = desk.popen("run", "--only", "py-args")
    while job.poll() is None:
        for p in [*desk.work.glob("tasks/task-*/daemon"), *desk.work.glob("tasks/task-*/quick")]:
            with contextlib.suppress(OSError, ValueError):
                seen.append(int(p.read_text()))
        time.sleep(0.1)
    job.communicate()
    assert len(set(seen)) >= 4 and not any(alive(p) for p in seen)
    assert mine.poll() is None
    mine.kill()
    mine.wait()


def test_what_was_there_before_is_never_ended(tmp_path: Path) -> None:
    """Such as the shell of somebody who looks into the folder."""
    folder, other = tmp_path / "folder", tmp_path / "folder-2"
    folder.mkdir()
    other.mkdir()
    jobs = [subprocess.Popen(["/bin/sleep", "100"], cwd=folder)]
    before = sc.processes()
    jobs += [subprocess.Popen(["/bin/sleep", "100"], cwd=c) for c in (folder, other)]
    ab.end_inside([folder], before)
    time.sleep(0.2)
    assert [j.poll() for j in jobs] == [None, -signal.SIGKILL, None]
    for j in jobs:
        j.kill()
        j.wait()


def test_the_cleanup_changes_nothing_outside_even_in_a_race(tmp_path: Path, monkeypatch) -> None:
    """The worst case: the step that unlocks does follow a link. Then the sandbox stops it."""
    victim, folder = tmp_path / "victim", tmp_path / "folder"
    (victim / "sub").mkdir(parents=True)
    victim.chmod(0o500)
    folder.mkdir()
    (folder / "link").symlink_to(victim)
    assert ab.UNLOCK.count("os.path.islink(path)") == 1
    monkeypatch.setattr(ab, "UNLOCK", ab.UNLOCK.replace("os.path.islink(path)", "False"))
    ab.remove(folder)
    assert not folder.exists() and (victim / "sub").is_dir() and victim.stat().st_mode & 0o777 == 0o500
    victim.chmod(0o700)


def test_a_known_number_of_another_process_is_not_followed(monkeypatch) -> None:
    table = {10: (1, "a"), 11: (10, "b"), 50: (1, "new"), 51: (50, "c"), 60: (1, "same"), 61: (60, "d")}
    monkeypatch.setattr(sc, "processes", lambda: table)
    assert ab.descendants(10, {50: "old", 60: "same"}) == {11: "b", 61: "d"}


def test_a_full_run_gives_one_block(full) -> None:
    desk, res, _, _ = full
    assert res.returncode == 0, res.stderr
    assert_private(res.stdout.rstrip("\n"))
    (block,) = ab.read_blocks([res.stdout])
    passed = {t["task"]: (t["a"][0], t["b"][0]) for t in block["tasks"]}
    assert len(passed) == 15
    assert {k: v for k, v in passed.items() if v != (1, 1)} == {"py-args": (1, 0), "tf-access": (1, 0), "sh-env": (0, 1)}
    assert "ttft_s=1.00 ttft_p95_s=1.00 read_tps=899.6 write_tps=20.0 written=615" in res.stdout
    for word in (USER, HOST, PRODUCT, "zz-secret-canary"):
        assert word not in res.stderr


def test_both_sides_get_the_same_tasks_one_model_at_a_time(full) -> None:
    desk, _, _, _ = full
    asked, first = desk.asked(), ab.first_side(0)
    order = ["prime", *ab.task_order(0, "full")]
    assert [x[1] for x in asked] == order * 2
    assert [x[0] for x in asked] == [first] * 16 + ["ab".replace(first, "")] * 16
    loads = [dict(zip(x, x[1:])) for x in desk.lines("loads")]
    kinds = ["glimmer" if "glimmer" in x["--model"] else "qwen4" for x in loads]
    assert sorted(kinds) == ["glimmer", "qwen4"] and (kinds[0] == "glimmer") == (first == "a")
    assert all(x["--host"] == "127.0.0.1" and x["--port"] == str(desk.port) for x in loads)


def test_the_level_of_each_role_is_used(full) -> None:
    levels = {(x[0], x[1]): x[2] for x in full[0].asked()}
    assert levels["a", "py-args"] == levels["a", "commit-cache"] == "xhigh"
    assert levels["b", "py-args"] == "high" and levels["b", "commit-cache"] == "low"


def test_the_agent_cannot_leave_its_folder(full) -> None:
    desk, _, _, still_there = full
    assert {x[3] for x in desk.asked()} == {"write-read-kill-network-apps-swap"}
    assert still_there and not (desk.state / "outside").exists()
    # Links that it left in its folders were never followed, not by a write and not by the cleanup.
    assert (desk.victim / "file").read_text() == "precious" and desk.victim.stat().st_mode & 0o777 == 0o755


def test_a_run_leaves_only_its_result(full) -> None:
    desk, res, (home, repo), _ = full
    assert snapshot(desk.repo) == repo
    after = snapshot(desk.home)
    new = [p for p in after if p not in home]
    assert {p: after[p] for p in home} == home  # the installed setup, the models
    result, lock = desk.results / f"day-{datetime.date.today().toordinal()}-1.txt", desk.work / "lock"
    assert sorted(new) == sorted(map(str, (result, lock)))
    assert result.read_text() == res.stdout
    assert [p.name for p in desk.work.iterdir()] == ["lock"]
    assert list((desk.tmp / "tmp").iterdir()) == []
    assert not any(alive(pid) for pid in json.loads((desk.state / "pids").read_text()))


def test_summarize_reads_the_saved_results(full) -> None:
    desk, _, _, _ = full
    res = desk.ab("summarize")
    assert res.returncode == 0, res.stderr
    assert "b_won=1 b_lost=2 both_passed=12 both_failed=0 net_lost=1" in res.stdout
    assert "verdict=play_on" in res.stdout
    assert desk.ab("summarize", *map(str, desk.results.iterdir())).stdout == res.stdout


def test_a_variant_changes_only_its_side(desk: Desk) -> None:
    patch = desk.tmp / "patch.yml"
    patch.write_text("personality: none\ntools:\n  intentTracing: false\n")
    res = desk.ab(
        "run", "--variant", "36gb-tight", "--role-level", "commit=high", "--thinking-budget", "12288",
        "--extra-splash-flag=--kv-format=nvfp4", "--omp-overlay-patch", str(patch), "--only", "commit-cache,py-args",
    )  # fmt: skip
    assert res.returncode == 0, res.stderr
    assert_private(res.stdout.rstrip("\n"))
    assert re.search(r"side=b setup=36gb-tight\+commit:high\+kv-format:nvfp4\+omp:[0-9a-f]{8}\+thinking-token-budget:12288 ", res.stdout)
    got = {(x[0], x[1]): (x[2], x[4]) for x in desk.asked()}
    assert got["a", "commit-cache"] == ("xhigh", "0") and got["b", "commit-cache"] == ("high", "1")
    assert got["b", "py-args"] == ("high", "1")
    budgets = ["--thinking-token-budget" in x for x in desk.lines("loads")]
    assert sorted(budgets) == [False, True]


def test_the_highest_level_of_36gb_tight(desk: Desk) -> None:
    res = desk.ab("run", "--variant", "tight-xhigh", "--baseline", "36gb-tight", "--only", "py-args")
    assert res.returncode == 0, res.stderr
    got = {x[0]: x[2] for x in desk.asked() if x[1] == "py-args"}
    assert got == {"a": "high", "b": "xhigh"}


@pytest.mark.parametrize("word", ["swap", "pressure"])
def test_the_run_stops_at_once_for_the_mac(desk: Desk, word: str) -> None:
    second = "ab".replace(ab.first_side(0), "")
    level = {"a": "xhigh", "b": "high"}[second]
    names = ab.task_order(0, "full", ["py-args", "sql-orders"])
    desk.engine(act={f"omp:{second}:{names[1]}:{level}:write-read-kill-network-apps-swap:0": word})
    t0 = time.monotonic()
    res = desk.ab("run", "--only", "py-args,sql-orders")
    assert res.returncode == 1 and time.monotonic() - t0 < 60
    assert_private(res.stdout.rstrip("\n"))
    (block,) = ab.read_blocks([res.stdout])
    assert block["stop"][second] == word and len(block["tasks"]) == 1
    assert not any(alive(pid) for pid in json.loads((desk.state / "pids").read_text()))
    assert [p.name for p in desk.work.iterdir()] == ["lock"]


def test_ctrl_c_stops_the_server_and_keeps_the_pairs(desk: Desk) -> None:
    first = ab.first_side(0)
    level = {"a": "xhigh", "b": "high"}[first]
    name = ab.task_order(0, "full")[1]
    desk.engine(act={f"omp:{first}:{name}:{level}:write-read-kill-network-apps-swap:0": "hold"})
    job = desk.popen("run")
    desk.wait_while(job, "holding")
    os.killpg(job.pid, signal.SIGINT)
    out, err = job.communicate(timeout=60)
    assert job.returncode == 130, err
    assert_private(out.rstrip("\n"))
    assert "stop=interrupted" in out and "Traceback" not in err
    assert not any(alive(pid) for pid in json.loads((desk.state / "pids").read_text()))


def test_a_crash_counts_against_the_side_that_crashed(desk: Desk) -> None:
    """The first run has side a first, the second one side b; the other side always does its tasks."""
    tasks = ["py-args", "sql-orders"]
    for n, k in enumerate("ab"):
        order = ab.task_order(n, "full", tasks)
        assert ab.first_side(n) == k
        level = {"a": "xhigh", "b": "high"}[k]
        desk.engine(act={f"omp:{k}:{order[0]}:{level}:write-read-kill-network-apps-swap:0": "die"})
        res = desk.ab("run", "--only", ",".join(tasks))
        assert res.returncode == 1, res.stderr
        assert_private(res.stdout.rstrip("\n"))
        (block,) = ab.read_blocks([res.stdout])
        other = "ab".replace(k, "")
        assert [(t["task"], t[k][0], t[other][0]) for t in block["tasks"]] == [(order[0], 0, 1)]
        assert block["tasks"][0][k][1] == 600 and block["stop"] == {k: "engine", other: "none"}
    out = desk.ab("summarize").stdout
    assert "runs=2 a_first=1 b_first=1 pairs=2" in out and "b_won=1 b_lost=1" in out
    assert out.count("engine_ended=1") == 2


@pytest.mark.parametrize("label", ["warm-up-1", "omp:b:prime:high:write-read-kill-network-apps-swap:0"])
def test_a_crash_of_b_before_its_first_task_is_void(desk: Desk, label: str) -> None:
    name = ab.task_order(0, "full", ["py-args", "sql-orders"])[0]
    desk.engine(act={label: "die"}, act_load=1)  # side a loads first
    res = desk.ab("run", "--only", "py-args,sql-orders")
    assert_private(res.stdout.rstrip("\n"))
    assert res.returncode == 1 and "It did not get to its first task" in res.stderr
    assert "not solved" not in res.stderr
    (block,) = ab.read_blocks([res.stdout])
    assert (block["tasks"], block["void"], block["stop"]["b"]) == ([], 1, "engine")
    assert f"task={name} a=1," in res.stdout


def test_a_stop_between_two_tasks_leaves_no_void(desk: Desk) -> None:
    order = ab.task_order(0, "full", ["py-args", "sql-orders"])
    off = {"power": "Now drawing from 'Battery Power'"}
    desk.engine(act={f"omp:b:{order[0]}:high:write-read-kill-network-apps-swap:0": off})
    (block,) = ab.read_blocks([desk.ab("run", "--only", "py-args,sql-orders").stdout])
    assert [t["task"] for t in block["tasks"]] == [order[0]]
    assert (block["void"], block["stop"]["b"]) == (0, "power")


def test_an_omp_error_is_void_and_not_a_loss(desk: Desk) -> None:
    desk.plan(breaks=[["a", "py-args"]])
    res = desk.ab("run", "--only", "py-args,sql-orders")
    assert_private(res.stdout.rstrip("\n"))
    (block,) = ab.read_blocks([res.stdout])
    assert [t["task"] for t in block["tasks"]] == ["sql-orders"] and block["void"] == 1
    assert "passed=1/1" in res.stdout and "passed=0" not in res.stdout and "once more" in res.stderr
    out = desk.ab("summarize").stdout
    assert " void=1\n" in out and "b_won=0 b_lost=0" in out


def killed_run(desk: Desk) -> tuple[str, int]:
    """A run that was killed the hard way in the second task of its second side. Its server still runs."""
    order = ab.task_order(0, "full")
    desk.engine(act={f"omp:b:{order[1]}:high:write-read-kill-network-apps-swap:0": "hold"})
    job = desk.popen("run")
    desk.wait_while(job, "holding")
    os.kill(job.pid, signal.SIGKILL)
    job.communicate()
    (left,) = [p for p in json.loads((desk.state / "pids").read_text()) if alive(p)][:1]
    (desk.state / "holding").unlink()
    desk.engine()
    return order[0], left


def test_after_a_hard_kill_the_next_run_goes_on(desk: Desk) -> None:
    name, left = killed_run(desk)
    (file,) = desk.results.glob("day-*.txt")
    assert_private(file.read_text().rstrip("\n"))
    (block,) = ab.read_blocks([file.read_text()])
    assert [t["task"] for t in block["tasks"]] == [name] and block["stop"]["b"] == "killed"
    assert block["void"] == 1  # the task it was at
    saved = file.read_bytes()
    res = desk.ab("run", "--only", "py-args")
    assert res.returncode == 0, res.stderr
    assert "An earlier run was cut off" in res.stderr and not alive(left)
    assert file.read_bytes() == saved and len(list(desk.results.iterdir())) == 2


def test_only_our_own_leftover_is_stopped(desk: Desk) -> None:
    """The record names a process, but another one has its number now."""
    run = desk.work / "run"
    run.mkdir(parents=True)
    for start in ("Thu Jan  1 00:00:00 2026", "Thu Jan 1 00:00:00 2026"):
        (run / "server.json").write_text(json.dumps({"pid": desk.other.pid, "start": start}))
        assert desk.ab("recover").returncode == 0
        assert desk.other.poll() is None
        run.mkdir(exist_ok=True)


@pytest.mark.parametrize("how", ["end", "ctrl-c", "error", "killed", "term"])
def test_one_command_brings_the_own_server_back(desk: Desk, how: str) -> None:
    calls = desk.state / "own-server"
    for name in ("start", "stop"):
        desk.stub(f"qwen4-splash-{name}", f'echo {name} >> "{calls}"', desk.home / ".local/bin")
    order = ab.task_order(0, "full", ["py-args", "sql-orders"])
    act = {f"omp:a:{order[0]}:xhigh:write-read-kill-network-apps-swap:0": "hold"} if how in ("ctrl-c", "killed", "term") else {}
    desk.engine(act=act)
    if how == "error":
        desk.set(pressure="2")
    script = str(desk.repo / "scripts/work-ab-day.sh")
    job = subprocess.Popen(
        ["/bin/bash", script, "--only", "py-args,sql-orders", "--port", str(desk.port)], env=desk.env(),
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
    )  # fmt: skip
    if act:
        desk.wait_while(job, "holding")
        if how == "ctrl-c":
            os.killpg(job.pid, signal.SIGINT)
        elif how == "term":  # only to the outer script
            job.terminate()
            time.sleep(1)
            assert job.poll() is None and calls.read_text().split() == ["stop"]
            (desk.state / "release").touch()
        else:
            ps = subprocess.run(["/bin/ps", "-axo", "pid=,ppid="], capture_output=True, text=True).stdout
            (child,) = [int(x.split()[0]) for x in ps.splitlines() if x.split()[1] == str(job.pid)]
            os.kill(child, signal.SIGKILL)
    out, err = job.communicate(timeout=120)
    assert job.returncode == {"end": 0, "ctrl-c": 130, "error": 1, "killed": 137, "term": 0}[how], err
    assert calls.read_text().split() == ["stop", "start"]
    pids = desk.state / "pids"
    assert not pids.exists() or not any(alive(p) for p in json.loads(pids.read_text()))
    assert "Starting your own model server again" in err
    if how == "end":
        assert_private(out.rstrip("\n"))


def test_a_closed_window_brings_the_own_server_back(desk: Desk) -> None:
    calls = desk.state / "own-server"
    mark = f'echo $(basename "$0") $(trap) >> "{calls}"'
    desk.stub("qwen4-splash-stop", mark, desk.home / ".local/bin")
    # Takes a moment, as the real one does, and starts something that must still obey TERM.
    desk.stub("qwen4-splash-start", f'set -e; echo Starting; sleep 1; {mark}; kill -TERM $$; echo survived >> "{calls}"', desk.home / ".local/bin")
    order = ab.task_order(0, "full", ["py-args", "sql-orders"])
    desk.engine(act={f"omp:a:{order[0]}:xhigh:write-read-kill-network-apps-swap:0": "hold"})
    script = [str(desk.repo / "scripts/work-ab-day.sh"), "--only", "py-args,sql-orders", "--port", str(desk.port)]
    pid, window = pty.fork()
    if pid == 0:
        os.execve("/bin/bash", ["/bin/bash", *script], desk.env())
    end = time.monotonic() + 60
    while not (desk.state / "holding").exists():
        assert time.monotonic() < end
        if select.select([window], [], [], 0.05)[0]:
            os.read(window, 4096)
    os.close(window)
    while os.waitpid(pid, os.WNOHANG)[0] == 0:
        assert time.monotonic() < end + 60
        with contextlib.suppress(OSError):  # a shell sends it once more to its jobs
            os.killpg(pid, signal.SIGHUP)
        time.sleep(0.3)
    assert [x.split()[0] for x in calls.read_text().splitlines()] == ["qwen4-splash-stop", "qwen4-splash-start"]
    assert not any(alive(p) for p in json.loads((desk.state / "pids").read_text()))


def test_recover_waits_and_is_not_ended_by_a_closed_window(desk: Desk) -> None:
    desk.work.mkdir(parents=True)
    old = signal.signal(signal.SIGHUP, signal.SIG_IGN)  # as work-ab-day.sh starts it
    try:
        with open(desk.work / "lock", "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)  # another run is just ending
            job = desk.popen("recover")
            for _ in range(10):
                time.sleep(0.2)
                job.send_signal(signal.SIGHUP)
            assert job.poll() is None
        assert job.wait(timeout=30) == 0
    finally:
        signal.signal(signal.SIGHUP, old)
        job.communicate()


def test_without_the_one_command_the_start_is_named(full) -> None:
    assert "To start it again: qwen4-splash-start" in full[1].stderr


def test_the_doc_gets_the_files_without_touching_the_installed_setup(full) -> None:
    """The command of the doc, in a dry run: every file it plans is in the other home."""
    desk = full[0]
    (line,) = re.findall(r"^HOME=.*$", DOC.read_text(), re.M)
    line = line.replace("~/qwen4-mac-local/", f"{desk.repo}/") + " --dry-run"
    res = subprocess.run(["/bin/bash", "-c", line], env=desk.env(), cwd=desk.tmp, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    planned = re.findall(r"^  (?:create|update|replace)\s+(/.*)$", res.stdout, re.M)
    assert planned and all(p.startswith(f"{desk.home}/.cache/qwen4-get/") for p in planned)
    assert f"{desk.home}/local-llm-lab/models" in res.stdout


def test_a_dry_run_writes_and_starts_nothing(desk: Desk) -> None:
    before = snapshot(desk.tmp)
    res = desk.ab("run", "--dry-run")
    assert res.returncode == 0, res.stderr
    assert snapshot(desk.tmp) == before and not desk.work.exists()
    assert "Side a: glimmer" in res.stdout and "Side b: 36gb-tight" in res.stdout
    assert all(f"  {n} " in res.stdout for n in TASKS)
    assert USER not in res.stdout + res.stderr


def test_a_server_that_runs_is_left_alone(desk: Desk) -> None:
    for change, text in (
        ({"ps": "  501 /opt/homebrew/bin/splash serve --port 1"}, "another Splash server is running"),
        ({"ps": "  1 x", "power": "Now drawing from 'Battery Power'"}, "not on mains power"),
        ({"power": "'AC Power'", "pressure": "2"}, "memory pressure is not normal"),
        ({"pressure": "1", "version": "Splash 1.8.0"}, "Splash 1.9.1 is needed"),
    ):
        desk.set(**change)
        for more in ([], ["--dry-run"]):
            res = desk.ab("run", *more)
            assert res.returncode == 1 and text in res.stderr, res.stderr
    desk.set(version="Splash 1.9.1")
    with socket.create_server(("127.0.0.1", desk.port)):
        res = desk.ab("run")
        assert res.returncode == 1 and "is in use" in res.stderr
    with socket.create_server(("127.0.0.1", desk.installed_port)):
        res = desk.ab("run")
        assert res.returncode == 1 and "the installed server is running" in res.stderr
    assert not desk.lines("loads") and not desk.work.exists()


def test_a_missing_tokenizer_is_named_before_anything_starts(desk: Desk) -> None:
    desk.tokenizer.unlink()
    res = desk.ab("run")
    assert res.returncode == 1 and "tokenizer of Qwen4 is not on this Mac" in res.stderr
    assert not desk.lines("loads") and not desk.work.exists()
    assert "--include \"tokenizer-compat/*\"" in DOC.read_text()


@pytest.mark.parametrize("name", ["HF_HUB_CACHE", "HF_HOME", "XDG_CACHE_HOME"])
def test_the_hugging_face_cache_can_be_elsewhere(name: str, tmp_path: Path, monkeypatch) -> None:
    for other in ("HF_HUB_CACHE", "HF_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(other, raising=False)
    monkeypatch.setattr(sc, "home", lambda: tmp_path)
    assert ab.hub_cache() == tmp_path / ".cache/huggingface/hub" and ab.no_tokenizer()
    monkeypatch.setenv(name, str(tmp_path / "x"))
    hub = tmp_path / "x" / {"HF_HOME": "hub", "XDG_CACHE_HOME": "huggingface/hub"}.get(name, "")
    assert ab.hub_cache() == hub
    folder = hub / "models--Qwen--Qwen4-35B-A3B/snapshots/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer-compat"
    folder.mkdir(parents=True)
    assert ab.no_tokenizer()
    (folder / "tokenizer.json").write_text("{}")
    assert not ab.no_tokenizer()


def test_a_dry_run_finds_what_the_installer_would_refuse(desk: Desk) -> None:
    """A folder of links that somebody made by hand has all files, but the installer does not take it."""
    links = desk.tmp / "links"
    for p in (desk.root / "files/glimmer").rglob("*"):
        if p.is_file() and "blobs" not in p.parts:
            to = links / p.relative_to(desk.root)
            to.parent.mkdir(parents=True, exist_ok=True)
            to.symlink_to(p.resolve())
    for more in ([], ["--dry-run"]):
        res = desk.ab("run", "--candidate-dir", str(links), *more)
        assert res.returncode == 1 and "was not made by the speed check" in res.stderr, res.stderr
    assert not desk.work.exists()


def test_a_server_that_does_not_start_says_why(desk: Desk) -> None:
    desk.engine(fail_loads=[1])
    res = desk.ab("run", "--only", "py-args")
    assert res.returncode == 1 and "The last lines of the server, only for you: serving for" in res.stderr
    assert "serving for" not in res.stdout
    assert_private(res.stdout.rstrip("\n"))
    assert [p.name for p in desk.work.iterdir()] == ["lock"]


def test_missing_model_files_are_named_and_not_downloaded(desk: Desk) -> None:
    next((desk.root / "files/glimmer").rglob("*.gguf")).unlink()
    calls = len(desk.lines("curl"))
    res = desk.ab("run")
    assert res.returncode == 1 and "speed-check.py --only glimmer" in res.stderr
    assert len(desk.lines("curl")) == calls and not desk.work.exists()


@pytest.mark.parametrize("text", ["  modelRoles:\n    default: x:low\n", "\n# note\n  providers: {}\n", " personality: none\n"])
def test_an_indented_omp_patch_is_refused(text: str) -> None:
    with pytest.raises(sc.Refused):
        ab.check_variant(variant(patch=text))


def test_wrong_options_are_refused(desk: Desk) -> None:
    for args in (
        ["--minutes", "61"],
        ["--minutes", "19"],
        ["--only", "nope"],
        ["--variant", "nope"],
        ["--variant", "glimmer"],  # both sides the same
        ["--variant", "glimmer", "--role-level", "default=low"],
        ["--variant", "glimmer", "--role-level", "commit=high"],
        ["--extra-splash-flag=--host=0.0.0.0"],
    ):
        res = desk.ab("run", "--dry-run", *args)
        assert res.returncode in (1, 2) and not res.stdout, args


# --- the files of the repo ---
@pytest.mark.parametrize("path", NEW_FILES, ids=lambda p: p.name)
def test_the_public_files_have_no_private_text(path: Path) -> None:
    text = path.read_text()
    assert _leak_hits(text) == []
    assert not [m[0] for _, rx in INTERNAL_IDENTIFIER_PATTERNS for m in re.finditer(rx, text)]
    assert not re.search(r"\bsudo\b|\bpkill\b|--no-verify|verify=False", text)


@pytest.mark.parametrize("path", [p for p in NEW_FILES if p.suffix == ".py"], ids=lambda p: p.name)
def test_the_scripts_run_on_python_3_9(path: Path) -> None:
    ast.parse(path.read_text(), feature_version=(3, 9))


def test_the_doc_has_only_commands_that_work(desk: Desk) -> None:
    lines = re.findall(r"^python3 -I -B \S*work-ab\.py (run .*)$", DOC.read_text(), re.M)
    assert len(lines) >= 8
    for line in lines:
        words = line.replace('"', "").split()
        res = desk.ab(words[0], "--dry-run", *[w for w in words[1:] if w != "--dry-run"])
        assert res.returncode == 0, (line, res.stderr)
