"""The candidate setups (--profile glimmer | thinkingcap), run as a user runs them.

A copy of the repo's scripts with small made-up model files, stub tools on PATH, a fake engine on
loopback, an empty environment and a temporary HOME. No GPU, no network, no model.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import candidate_check as cc  # noqa: E402
import candidate_setup as cs  # noqa: E402
from test_setup_qwen4_work_laptop import (  # noqa: E402
    INTERNAL_IDENTIFIER_PATTERNS,
    _guard_hits,
    _leak_hits,
)
from test_speed_check import (  # noqa: E402
    FLAGS,
    PYTHON,
    REPO,
    SHARED,
    USER,
    VM_STAT,
    Mac,
    alive,
    fields,
    pairs,
    snapshot,
)

NAMES = ["glimmer", "thinkingcap"]
DEFAULT = cs.DEFAULT_PROFILE
(OTHER,) = set(NAMES) - {DEFAULT}
SETUP = REPO / "scripts" / "setup-qwen4-local.sh"
NEW_FILES = [
    REPO / "addons" / "keep-task.ts",
    REPO / "docs" / "candidate-setup.md",
    REPO / "scripts" / "candidate_check.py",
    REPO / "scripts" / "candidate_setup.py",
    REPO / "scripts" / "laptop-setup.sh",
    REPO / "scripts" / "speed-check.py",
]
KEEP_TASK_SHA256 = "08fe8d03aab13c122ce541e0cd180de6fce385e4327b903dcf0390cb6f3513ed"

# Answers the launcher's check like local-splash.ts does, then plays the agent.
STUB_OMP = r"""
import json, os, re, sys
from pathlib import Path

state, argv = Path(sys.argv[1]), sys.argv[2:]
if argv == ["--version"]:
    print("omp/" + (state / "omp_version").read_text())
    sys.exit(0)
values = lambda flag: [argv[i + 1] for i, a in enumerate(argv) if a == flag]
if os.environ.get("QWEN4_CHECK") == "1":
    port = re.search(r"127\.0\.0\.1:(\d+)/v1", Path(values("--extension")[0]).read_text())[1]
    print(f"[OK] {values('--model')[0]} at http://127.0.0.1:{port}/v1")
    sys.exit(0)
with open(state / "omp_argv", "a") as f:
    f.write(json.dumps(argv) + "\n")
(state / "omp_env").write_text(json.dumps(dict(os.environ)))
if (state / "omp_solves").exists():
    Path("durations.py").write_text('''import re
def parse_duration(text):
    parts = re.findall(r"([0-9]+)([dhms])", text)
    units = [u for _, u in parts]
    if not parts or "".join(n + u for n, u in parts) != text or len(set(units)) != len(units):
        raise ValueError(text)
    return sum(int(n) * dict(d=86400, h=3600, m=60, s=1)[u] for n, u in parts)
''')
sys.exit(0)
"""


def result_data(name: str, **changes: object) -> dict[str, object]:
    return {
        "schema": 1,
        "model": name,
        "chip": "Apple M3 Pro",
        "memory_gb": 36,
        "splash": "1.9.1",
        "peak_gib": 19.8,
        "stop": "none",
        "cold_reads": [
            {"size": "7K", "read_tps": 900.0},
            {"size": "110K", "read_tps": 200.0},
        ],
        **changes,
    }


class Laptop(Mac):
    """The pretend 36 GB Mac with a copy of this repo and nothing installed."""

    def __init__(self, tmp: Path) -> None:
        super().__init__(tmp)
        self.tmp = tmp
        self.repo = tmp / "repo"
        scripts = self.repo / "scripts"
        shutil.copytree(
            REPO / "scripts", scripts, ignore=shutil.ignore_patterns("__pycache__")
        )
        shutil.copytree(REPO / "addons", self.repo / "addons")
        shutil.copy(self.script, scripts / "speed-check.py")
        self.patch(
            "setup-qwen4-local.sh", 'PORT="18096"\n', f'PORT="{self.installed_port}"\n'
        )
        # Never look at a real server on this machine.
        for path in (self.script, scripts / "speed-check.py"):
            text = path.read_text().replace(
                "INSTALLED_PORT = 18096", f"INSTALLED_PORT = {self.installed_port}"
            )
            path.write_text(text)
        self.set(omp_version="19.8.9", omp_solves="", git_head="old")
        s = self.state
        # A cold read at about 50,000 tokens/s: faster than any Mac, but a speed that is accepted.
        engine = (s / "engine.py").read_text()
        slow = "        time.sleep(0 if text in seen else n / 5e4)\n        seen.add(text)\n"
        assert engine.count("        seen.add(text)\n") == 1
        (s / "engine.py").write_text(engine.replace("        seen.add(text)\n", slow))
        (s / "omp.py").write_text(STUB_OMP)
        self.stub("python3", f'exec "{PYTHON}" "$@"')
        self.stub("uname", 'case "$1" in -s) echo Darwin;; *) echo arm64;; esac')
        self.stub("omp", self.omp_body())
        self.stub(
            "curl",
            f'case "$*" in *huggingface.co*) exec "{sys.executable}" -I "{s}/curl.py" "{s}" "$@";; esac\nexec /usr/bin/curl "$@"',
        )
        for name in ("brew", "hf", "uvx"):
            self.stub(name, f'echo "{name} $*" >> "{s}/calls"')
        self.stub(
            "git",
            f'echo "git $*" >> "{s}/calls"\ncase "$*" in *rev-parse*) cat "{s}/git_head";; *pull*) [ -e "{s}/git_works" ] && echo new > "{s}/git_head";; esac',
        )

    def install(self) -> None:
        """Unlike the speed check's Mac, this one starts without an installed server."""

    def stub(self, name: str, body: str, folder: Path | None = None) -> None:
        path = (folder or self.bin) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"#!/bin/sh\n{body}\n")
        path.chmod(0o755)

    def omp_body(self) -> str:
        return f'exec "{sys.executable}" -I "{self.state}/omp.py" "{self.state}" "$@"'

    def patch(self, script: str, old: str, new: str) -> None:
        path = self.repo / "scripts" / script
        text = path.read_text()
        assert text.count(old) == 1, old
        path.write_text(text.replace(old, new))

    def sh(
        self, *args: str, script: str = "setup-qwen4-local.sh", **env: str
    ) -> subprocess.CompletedProcess[str]:
        return self.command("bash", str(self.repo / "scripts" / script), *args, **env)

    def command(self, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
        tmp = self.tmp / "tmp"
        tmp.mkdir(exist_ok=True)
        full = {
            "HOME": str(self.home),
            "PATH": f"{self.bin}:/usr/bin:/bin",
            "USER": USER,
            "TMPDIR": str(tmp),
            **env,
        }
        return subprocess.run(
            args,
            env=full,
            cwd=tmp,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=120,
        )

    def check(self, name: str, *args: str, **env: str):
        script = str(self.repo / "scripts" / "candidate_check.py")
        return self.command("python3", "-I", "-B", script, name, *args, **env)

    def result(self, name: str, **changes: object) -> None:
        """What speed-check.py writes for a measured model."""
        cs.sc.make_folder(self.root)
        path = self.root / cs.sc.RESULTS[name]
        path.write_text(json.dumps(result_data(name, **changes)))

    @property
    def omp_dir(self) -> Path:
        return self.home / ".config/qwen4-splash/omp"

    @property
    def overlay(self) -> str:
        return (self.omp_dir / "local.yml").read_text()

    @property
    def start(self) -> Path:
        return self.home / ".local/bin/qwen4-splash-start"

    @property
    def instruction(self) -> Path:
        return self.home / ".omp/agent/model-instructions/qwen4-mac-local.md"


@pytest.fixture
def laptop(tmp_path: Path) -> Laptop:
    return Laptop(tmp_path)


def untouched(laptop: Laptop) -> bool:
    return not snapshot(laptop.home) and not (laptop.home / ".cache").exists()


def both(res: subprocess.CompletedProcess[str]) -> str:
    return res.stdout + res.stderr


def setting(overlay: str, key: str) -> int:
    return int(re.search(rf"^  {key}: (\d+)$", overlay, re.M)[1])


def reads(tps: float) -> dict[str, object]:
    return {"cold_reads": [{"size": "110K", "read_tps": tps}]}


def cells(res: subprocess.CompletedProcess[str]) -> dict[str, str]:
    lines = res.stdout.splitlines()
    rows = lines[
        lines.index("===== BEGIN CANDIDATE CHECK (paste from here) =====")
        + 1 : lines.index("===== END CANDIDATE CHECK (to here) =====")
    ]
    return {k.strip(): v.strip() for k, v in (r.split(" | ", 1) for r in rows)}


# --- the formula, with numbers worked out by hand ---
# L is what a cold read covers: 0.8 x timeout x speed. At 600 s that is 480 x speed.
FORMULA = {
    # The cap needs L / 1.22 = 180,000, so L = 219,600: 457.5 tokens/s at 600 s.
    "the cap at 600 s": (Fraction("457.5"), 180_000, 600),
    "one less needs 900 s": (Fraction("456.5"), 180_000, 900),
    # 0.8 x 900 x 305 = 219,600
    "the cap at 900 s": (Fraction(305), 180_000, 900),
    "one less needs 1,200 s": (Fraction(304), 180_000, 1200),
    # 0.8 x 1200 x 228.75 = 219,600
    "the cap at 1,200 s": (Fraction("228.75"), 180_000, 1200),
    # 0.8 x 1200 x 227.75 = 218,640; divided by 1.22 is 179,213. There is no further step.
    "one less stays below the cap": (Fraction("227.75"), 179_000, 1200),
    "far over the cap": (Fraction(5_000), 180_000, 600),
    "700": (Fraction(700), 180_000, 600),
    # L = 163,200; minus 22,000 is 141,200, divided by 1.22 is 133,770.
    "170": (Fraction(170), 133_000, 1200),
    # L = 122,000: L - 22,000 and L / 1.22 are both exactly 100,000.
    "both terms equal": (Fraction(122_000, 960), 100_000, 1200),
    # L = 105,600; minus 22,000 is 83,600.
    "110": (Fraction(110), 83_000, 1200),
    "exactly 75,000": (Fraction(97_000, 960), 75_000, 1200),
    "one token below 75,000": (Fraction(96_999, 960), 74_000, 1200),
    "100": (Fraction(100), 74_000, 1200),
    "exactly 60,000": (Fraction(82_000, 960), 60_000, 1200),
    "one token below 60,000": (Fraction(81_999, 960), 59_000, 1200),
}


@pytest.mark.parametrize("case", FORMULA)
def test_limits(case: str) -> None:
    speed, point, timeout = FORMULA[case]
    assert cs.limits(speed) == (point, timeout)


ASSUMED = {"glimmer": (130_000, 1200), "thinkingcap": (180_000, 600)}


@pytest.mark.parametrize("name", NAMES)
def test_an_assumed_speed_gives_a_coarser_point(name: str) -> None:
    speed = cs.assumed(name)
    assert cs.limits(speed.tps, speed.step) == ASSUMED[name]
    assert cs.ASSUMED_POINT_STEP == 10_000
    for source in ("measured", "given"):
        assert speed._replace(source=source).step == 1_000


def test_a_cold_read_of_a_full_request_always_ends_in_time() -> None:
    for speed in range(86, 1000):
        point, timeout = cs.limits(Fraction(speed))
        assert max(point + 22_000, point * 1.22) <= 0.8 * timeout * speed
        assert point % 1000 == 0 and 60_000 <= point <= 180_000
        assert timeout in (600, 900, 1200)
        assert timeout == 600 or cs.shrink_point(timeout - 300, Fraction(speed)) < (
            180_000
        )
        assert point == 180_000 or timeout == 1200
        assert cs.silent_minutes(Fraction(speed), point) <= 16


# --- what is installed ---
def expected_flags(name: str, root: Path, port: int) -> list[tuple[str, ...]]:
    """The frozen flags of the measured setup, without what only a measurement has."""
    text = (SHARED + FLAGS[name]).replace("/r/", f"{root}/")
    text = text.replace("--port 1 ", f"--port {port} ")
    text = text.replace("--shutdown-timeout 0", "")
    text = re.sub(r"--cache-dir \S+", "", text)
    return pairs(text.split())


@pytest.fixture(scope="module", params=NAMES)
def whole(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory):
    laptop = Laptop(tmp_path_factory.mktemp(request.param))
    res = laptop.sh(
        request.param, script="laptop-setup.sh", FLEET_TOKEN="zz-secret-canary"
    )
    return request.param, laptop, res


def test_the_one_command_installs_and_checks(whole) -> None:
    name, laptop, res = whole
    assert res.returncode == 0, both(res)
    table = cells(res)
    assert table["setup"] == name and table["result"] == "PASS"
    assert table["Mac"] == "Apple M3 Pro, 36 GB" and table["omp"] == "19.8.9"
    assert table["coding task with omp"].startswith("16 of 16 cases right")
    assert "assumption" in table["read speed behind limits"]
    # The update did not work here, and that is said.
    assert "Going on with the copy that is here" in res.stderr
    for pid in json.loads((laptop.state / "pids").read_text()):
        assert not alive(pid)
    left = {p.name for p in (laptop.home / ".local/state/qwen4-splash").iterdir()}
    assert left == {
        *("port", "instruction.sha256"),
        *("check-server.log", "check-omp.log"),
    }
    # What the installer and the check leave, the doc removes by name.
    assert all(f" ~/.local/state/qwen4-splash/{n}" in remove_lines() for n in left)
    assert "tokens from the cache" in table["same prompt again"]
    ours = ("candidate-check-", "qwen4-setup.", "omp-qwen4.")
    assert not [
        p for p in (laptop.tmp / "tmp").iterdir() if p.name.startswith(ours)
    ]


def remove_lines() -> str:
    """The commands under "Remove it" in the doc."""
    doc = (REPO / "docs/candidate-setup.md").read_text().split("\n## Remove it\n")[1]
    return re.search(r"```bash\n(.*?)```", doc, re.S)[1]


def test_the_table_has_no_private_text(whole) -> None:
    _, _, res = whole
    table = res.stdout[res.stdout.index("===== BEGIN") :]
    assert USER not in table and "/" not in table.replace("tokens/s", "")


def test_the_server_gets_the_frozen_flags(whole) -> None:
    name, laptop, _ = whole
    (argv,) = laptop.lines("loads")
    assert argv[0] == "serve"
    assert pairs(argv[1:]) == expected_flags(name, laptop.root, laptop.installed_port)
    assert argv.count("--host") == 1 and argv[argv.index("--host") + 1] == "127.0.0.1"


def test_no_key_of_the_shell_reaches_the_server_or_omp(whole) -> None:
    _, laptop, _ = whole
    for name in ("env", "omp_env"):
        assert "zz-secret-canary" not in (laptop.state / name).read_text()


def test_installed_settings(whole) -> None:
    name, laptop, _ = whole
    model = {
        "glimmer": "splash/local/glimmer-1.5-int4-q4k",
        "thinkingcap": "splash/local/qwen4-35b-a3b",
    }[name]
    roles = re.search(r"^modelRoles:\n((?:  .*\n)+)", laptop.overlay, re.M)[1]
    assert re.findall(r": (\S+)", roles) == [f"{model}:xhigh"] * 8
    point, timeout = ASSUMED[name]
    assert setting(laptop.overlay, "thresholdTokens") == point
    assert setting(laptop.overlay, "streamFirstEventTimeoutSeconds") == timeout
    assert f"topK: {dict(glimmer=64, thinkingcap=20)[name]}\n" in laptop.overlay
    assert "maxInFlightRequests" not in laptop.overlay
    assert "  setupWizard: false\n" in laptop.overlay
    assert laptop.instruction.read_text().count(f'models: "{model}"\n') == 1
    extension = (laptop.omp_dir / "local-splash.ts").read_text()
    assert f'id: "{model[7:]}"' in extension and "maxTokens: 65536" in extension
    assert 'efforts: ["low", "high", "xhigh"]' in extension


def test_the_assumption_is_marked(whole) -> None:
    name, laptop, res = whole
    speed = {"glimmer": 170, "thinkingcap": 700}[name]
    note = f"Read speed: {speed} tokens/s, assumption, not measured on this Mac"
    command = f"speed-check.py --only {name}"
    assert note in res.stdout and command in res.stdout
    assert f"# {note}\n" in laptop.overlay and command in laptop.overlay
    # 130,000 x 1.22 = 158,600 tokens at 170 tokens/s are 15.5 minutes; 219,600 at 700 are 5.2.
    minutes = {"glimmer": 16, "thinkingcap": 6}[name]
    for text in (
        "The shrink point and the timeout are an estimate from an assumed speed. They were not measured on this Mac.",
        f"the screen can stay silent for about {minutes} minutes while",
    ):
        assert text in res.stdout and text in laptop.overlay


def test_omp_never_retries(whole) -> None:
    _, laptop, _ = whole
    assert re.findall(r"^retry:\n  maxRetries: (\d+)$", laptop.overlay, re.M) == ["0"]
    assert laptop.overlay.count("maxRetries") == 1


def test_omp_gets_both_extensions_in_order(whole) -> None:
    _, laptop, _ = whole
    (argv,) = laptop.lines("omp_argv")
    files = [argv[i + 1] for i, a in enumerate(argv) if a == "--extension"]
    assert files == [
        str(laptop.omp_dir / n) for n in ("local-splash.ts", "keep-task.ts")
    ]
    assert argv[argv.index("--thinking") + 1] == "xhigh" and "--offline" in argv


# omp's window adds these to the request, "omp -p" does not. Both must send the same.
WINDOW = {
    "personality": "none",
    "tools.intentTracing": "false",
    "tui.renderMermaid": "false",
    "tui.renderSvg": "false",
    "tui.renderEmbeds": "false",
    "tui.reactions": "false",
    "tui.autoGraph": '"off"',
}


def settings_of(overlay: str) -> list[tuple[str, str]]:
    """The settings of the first two levels, as omp names them."""
    found, group = [], ""
    for line in overlay.splitlines():
        if m := re.fullmatch(r"(  )?([A-Za-z]\w*):(?: (.*))?", line):
            if not m[1]:
                group = m[2]
            found.append((f"{group}.{m[2]}" if m[1] else m[2], m[3] or ""))
    return found


@pytest.mark.parametrize("key", WINDOW)
def test_the_window_adds_nothing_that_has_a_setting(whole, key: str) -> None:
    _, laptop, _ = whole
    # A group that is there twice would lose its first settings.
    group = key.split(".")[0]
    keys = [k for k, _ in settings_of(laptop.overlay)]
    assert keys.count(group) == 1
    assert [v for k, v in settings_of(laptop.overlay) if k == key] == [WINDOW[key]]


def test_the_window_asks_for_no_title(whole) -> None:
    _, laptop, _ = whole
    (argv,) = laptop.lines("omp_argv")
    assert "--no-title" in argv


def test_a_shell_variable_does_not_turn_the_notes_on_tool_calls_on(laptop: Laptop) -> None:
    """omp takes PI_INTENT_TRACING before the setting in local.yml."""
    assert laptop.sh("--profile", "glimmer").returncode == 0
    laptop.stub("omp", f'[ "$QWEN4_CHECK" = 1 ] || echo "got=$PI_INTENT_TRACING"\n{laptop.omp_body()}')
    res = ask_omp(laptop, PI_INTENT_TRACING="1")
    assert res.returncode == 0, both(res)
    assert "got=0\n" in res.stdout


def ask_omp(laptop: Laptop, **env: str) -> subprocess.CompletedProcess[str]:
    """omp-qwen4 with a server that only listens."""
    with socket.create_server(("127.0.0.1", laptop.installed_port)):
        launcher = str(laptop.home / ".local/bin/omp-qwen4")
        return laptop.command(launcher, "-p", "hi", **env)


def test_the_launcher_says_that_omp_does_not_ask(laptop: Laptop) -> None:
    assert laptop.sh("--profile", "glimmer").returncode == 0
    res = ask_omp(laptop)
    assert res.returncode == 0, both(res)
    assert res.stderr.count(f"[INFO] {NO_QUESTION}\n") == 1


def test_the_readme_names_only_options_that_exist(laptop: Laptop) -> None:
    text = (REPO / "README.md").read_text()
    script = SETUP.read_text()
    flags = set(re.findall(r"setup-qwen4-local\.sh[^`\n]*?(--[a-z-]+)", text))
    assert flags and all(f"\n      {flag})" in script for flag in flags)
    for doc, title in re.findall(r"\]\((docs/[a-z-]+\.md)#([a-z0-9-]+)\)", text):
        heads = re.findall(r"^#+ (.*)$", (REPO / doc).read_text(), re.M)
        assert title in [re.sub(r"[^a-z0-9 -]", "", h.lower()).replace(" ", "-") for h in heads]


def test_the_one_command_brings_the_window_settings(laptop: Laptop) -> None:
    """An install from before they came: both files are updated with a backup, the start script is not."""
    assert laptop.sh("--profile", "glimmer").returncode == 0
    launcher = laptop.home / ".local/bin/omp-qwen4"
    new = {p: p.read_text() for p in (laptop.omp_dir / "local.yml", launcher)}
    old = {
        p: re.sub(r"\n\n# These keep the request.*", "\n", t, flags=re.S)
        .replace('keep-task.ts" --no-title)', 'keep-task.ts")')
        for p, t in new.items()
    }
    for path, text in old.items():
        assert text != new[path]
        path.write_text(text)
    start = laptop.start.read_text()
    res = laptop.sh("glimmer", "--skip-agent", script="laptop-setup.sh")
    assert res.returncode == 0, both(res)
    assert {p: p.read_text() for p in new} == new and laptop.start.read_text() == start
    backups = (laptop.home / ".local/state/qwen4-splash/backups").iterdir()
    assert sorted(p.read_text() for p in backups) == sorted(old.values())


def test_the_qwen4_profiles_keep_the_window_of_omp(laptop: Laptop) -> None:
    res = laptop.sh("--profile", "36gb-tight", "--skip-download")
    assert res.returncode == 0, both(res)
    assert not {k for k, _ in settings_of(laptop.overlay)} & set(WINDOW)


def test_the_addon_is_shipped_byte_for_byte(whole) -> None:
    _, laptop, _ = whole
    for path in (REPO / "addons/keep-task.ts", laptop.omp_dir / "keep-task.ts"):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == KEEP_TASK_SHA256
    assert cs.KEEP_TASK_SHA256 == KEEP_TASK_SHA256


def test_generated_files_keep_the_guards(whole) -> None:
    _, laptop, _ = whole
    files = [p for p in (laptop.home / ".local/bin").iterdir()]
    files += [*laptop.omp_dir.iterdir(), laptop.instruction]
    assert len(files) == 7
    for path in files:
        text = path.read_text()
        assert not _guard_hits(text), path.name
        assert USER not in text, path.name


def test_a_second_install_changes_nothing(laptop: Laptop) -> None:
    assert laptop.sh("--profile", "glimmer").returncode == 0
    before, loads = snapshot(laptop.home), len(laptop.lines("curl"))
    res = laptop.sh("--profile", "glimmer")
    assert res.returncode == 0, both(res)
    assert snapshot(laptop.home) == before
    assert len(laptop.lines("curl")) == loads  # the verified files are used again
    assert "Updated" not in res.stdout and "Created" not in res.stdout


# --- one source for files and flags ---
@pytest.mark.parametrize("name", NAMES)
def test_plan_shows_the_pinned_files(laptop: Laptop, name: str) -> None:
    res = laptop.sh("--profile", name, "--dry-run")
    assert res.returncode == 0, both(res)
    for r in cs.sc.files_of([name]):
        assert f"{r['repo']}@{r['revision'][:12]}  {r['path']}" in res.stdout


def test_no_second_copy_of_a_pin() -> None:
    texts = [p.read_text() for p in NEW_FILES if p.name != "speed-check.py"]
    for r in cs.sc.files_of(["glimmer"]):
        for text in (*texts, SETUP.read_text()):
            assert r["sha256"] not in text and r["revision"] not in text


def test_the_default_folder_is_the_one_of_the_speed_check() -> None:
    line = f'CANDIDATE_MODEL_DIR="${{HOME}}/{cs.sc.FOLDER}"\n'
    assert SETUP.read_text().count(line) == 1


def test_an_unknown_engine_flag_stops_the_install(laptop: Laptop) -> None:
    laptop.patch(
        "speed-check.py", '*("--verify-rows", "auto"),', '*("--new-flag", "x"),'
    )
    res = laptop.sh("--profile", "glimmer")
    assert res.returncode == 1 and "--new-flag" in res.stderr
    assert not snapshot(laptop.home)


def test_speed_check_and_installer_share_files_and_result(laptop: Laptop) -> None:
    measured = laptop.run("--yes", "--only", "thinkingcap")
    assert measured.returncode == 0, measured.stderr
    speed = [r["read_tps"] for r in fields(measured.stdout) if r.get("size") == "110K"]
    loads = len(laptop.lines("curl"))
    res = laptop.sh("--profile", "thinkingcap")
    assert res.returncode == 0, both(res)
    assert len(laptop.lines("curl")) == loads
    assert "measured on this Mac by the speed check (110K cold read)" in laptop.overlay
    used = float(re.search(r"Read speed: ([\d.]+) tokens/s", laptop.overlay)[1])
    assert abs(used - float(speed[0])) < 0.11
    # Its folder is in use now, so --remove keeps it.
    res = laptop.run("--remove")
    assert res.returncode == 1 and "nothing was deleted" in res.stderr
    assert (laptop.root / "files").exists()


# --- the read speed ---
def limits_of(laptop: Laptop, *args: str) -> tuple[int, int, str]:
    res = laptop.sh("--profile", "glimmer", "--dry-run", *args)
    assert res.returncode == 0, both(res)
    m = re.search(
        r"Shrink point: (\d+) tokens\. First-token timeout: (\d+) s\.", res.stdout
    )
    return int(m[1]), int(m[2]), both(res)


READS = {
    # 0.8 x 1200 x 200 = 192,000; divided by 1.22 is 157,377.
    "largest size": ({}, 157_000, 1200, "200 tokens/s, measured"),
    # 0.8 x 1200 x 150 = 144,000; divided by 1.22 is 118,032.
    "slowest repeat": (
        {
            "cold_reads": [
                {"size": "110K", "read_tps": 175.0},
                {"size": "110K", "read_tps": 150.0},
                {"size": "110K", "read_tps": 210.0},
                {"size": "7K", "read_tps": 100.0},
            ]
        },
        118_000,
        1200,
        "150 tokens/s, measured",
    ),
    "another Mac": ({"chip": "Apple M5 Max"}, 130_000, 1200, "from another Mac"),
    "another Splash": (
        {"splash": "1.9.2"},
        130_000,
        1200,
        "is from another Splash version, so it is not used",
    ),
}


@pytest.mark.parametrize("case", READS)
def test_the_measured_speed_is_used(laptop: Laptop, case: str) -> None:
    changes, point, timeout, text = READS[case]
    laptop.result("glimmer", **changes)
    got = limits_of(laptop)
    assert got[:2] == (point, timeout) and text in got[2]
    assert ("assumption" in got[2]) == case.startswith("another")


def test_a_result_must_be_from_the_installed_splash(laptop: Laptop) -> None:
    laptop.set(version="Splash 1.9.2")
    laptop.result("glimmer", splash="1.9.2")
    point, _, text = limits_of(laptop)
    assert point == 157_000 and "200 tokens/s, measured" in text
    laptop.result("glimmer", stop="memory")  # 1.9.1
    point, _, text = limits_of(laptop)
    assert point == 130_000 and "is from another Splash version" in text
    laptop.set(version="no number")  # then it must be from the usual one
    res = laptop.sh("--profile", "glimmer", "--dry-run")
    assert res.returncode == 1 and "did not fit on this Mac" in res.stderr


def test_the_measure_command_can_be_pasted(tmp_path: Path) -> None:
    root = tmp_path / """my model's "$HOME" folder"""
    words = shlex.split(cs.measure_command("glimmer", root))
    assert words[-4:] == ["--only", "glimmer", "--dir", str(root)]


def test_a_speed_by_hand_wins(laptop: Laptop) -> None:
    laptop.result("glimmer")
    point, timeout, text = limits_of(laptop, "--read-speed", "150")
    assert (point, timeout) == (118_000, 1200)
    assert "150 tokens/s, given with --read-speed" in text
    res = laptop.sh("--profile", "glimmer", "--read-speed", "150")
    assert res.returncode == 0, both(res)
    assert setting(laptop.overlay, "thresholdTokens") == 118_000


BROKEN = {
    "no JSON": "{",
    "another model": '{"schema": 1, "model": "thinkingcap"}',
    "a list": "[]",
    "not a number": None,
}


@pytest.mark.parametrize("case", BROKEN)
def test_a_broken_found_result_falls_back(laptop: Laptop, case: str) -> None:
    laptop.result("glimmer", cold_reads=[{"size": "110K", "read_tps": "NaN"}])
    if BROKEN[case]:
        (laptop.root / cs.sc.RESULTS["glimmer"]).write_text(BROKEN[case])
    point, timeout, text = limits_of(laptop)
    assert (point, timeout) == (130_000, 1200) and "assumption" in text
    assert "[WARN]" in text and "cannot be read" in text and "not used" in text


def named_result(laptop: Laptop, **changes: object) -> str:
    """A result file for glimmer outside the speed check's folder."""
    laptop.result("glimmer", **changes)
    path = laptop.tmp / "my result.json"
    (laptop.root / cs.sc.RESULTS["glimmer"]).rename(path)
    return str(path)


def test_the_order_of_the_sources(laptop: Laptop) -> None:
    named = ("--speed-file", named_result(laptop, **reads(150.0)))
    laptop.result("glimmer")  # the found file: 200 tokens/s
    point, _, text = limits_of(laptop, "--read-speed", "500", *named)
    assert point == 180_000 and "500 tokens/s, given with --read-speed" in text
    point, _, text = limits_of(laptop, *named)
    assert point == 118_000 and "150 tokens/s, measured on this Mac" in text
    point, _, text = limits_of(laptop)
    assert point == 157_000 and "200 tokens/s, measured on this Mac" in text
    (laptop.root / cs.sc.RESULTS["glimmer"]).unlink()
    point, _, text = limits_of(laptop)
    assert point == 130_000 and "170 tokens/s, assumption" in text


OTHERS = {"another Mac": {"chip": "Apple M5 Max"}, "another Splash": {"splash": "1.9.2"}}


@pytest.mark.parametrize("case", [*BROKEN, "missing", "a folder", *OTHERS])
def test_a_named_result_of_no_use_stops(laptop: Laptop, case: str) -> None:
    wrong = OTHERS.get(case, reads("NaN"))
    path = Path(named_result(laptop, **wrong))
    if BROKEN.get(case):
        path.write_text(BROKEN[case])
    elif case == "missing":
        path.unlink()
    elif case == "a folder":
        path = laptop.tmp
    laptop.result("glimmer")  # a good found file does not hide it
    before = snapshot(laptop.home)
    for script, args in (
        ("setup-qwen4-local.sh", ["--profile", "glimmer"]),
        ("laptop-setup.sh", ["glimmer"]),
    ):
        res = laptop.sh(*args, "--speed-file", str(path), script=script)
        assert res.returncode == 1 and "given with --speed-file" in res.stderr
        why = f"is from {case}" if case in OTHERS else "cannot be read"
        assert why in res.stderr
    assert snapshot(laptop.home) == before and not laptop.lines("curl")


def one_read(size: object, tps: object) -> dict[str, object]:
    return {"cold_reads": [{"size": size, "read_tps": tps}]}


UNUSABLE = {
    **{f"size {x!r}": one_read(x, 200.0) for x in ("110", "110k", "K", "-110K", 110)},
    **{
        f"speed {x!r}": one_read("110K", x)
        for x in (float("nan"), float("inf"), 0, -200.0, "200", True, None)
    },
    **{
        f"peak {x!r}": {"peak_gib": x}
        for x in (float("nan"), float("inf"), 0, -1.0, "19.8", True, None)
    },
    "huge peak": {"peak_gib": 10**400},
    "one bad read": {
        "cold_reads": [
            {"size": "110K", "read_tps": 200.0},
            {"size": "7K", "read_tps": 0},
        ]
    },
    "no read": {"cold_reads": []},
    "only 7K": one_read("7K", 900.0),
    "interrupted after 55K": {"stop": "interrupted", **one_read("55K", 300.0)},
    "stopped after 55K": {"stop": "other", **one_read("55K", 300.0)},
    "stopped after 110K": {"stop": "other"},
    "unknown word": {"stop": "swap grew by 90 MB"},
    "stop is a list": {"stop": []},
    "another schema": {"schema": 2},
}


@pytest.mark.parametrize("case", UNUSABLE)
def test_only_a_whole_and_valid_result_counts(
    case: str, tmp_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(cs.sc, "splash_version", lambda: "1.9.1")
    monkeypatch.setattr(cs.sc, "chip_name", lambda: "Apple M3 Pro")
    monkeypatch.setattr(cs.sc, "memory_bytes", lambda: 36 * cs.sc.GIB)
    path = tmp_path / cs.sc.RESULTS["glimmer"]
    path.write_text(json.dumps(result_data("glimmer")))
    assert cs.read_speed("glimmer", tmp_path).tps == 200
    path.write_text(json.dumps(result_data("glimmer", **UNUSABLE[case])))
    # The found file: a warning, and the next source.
    assert cs.read_speed("glimmer", tmp_path) == cs.assumed("glimmer")
    err = capsys.readouterr().err
    assert err.startswith("[WARN]") and "not used" in err
    # The same file named with --speed-file: a stop.
    with pytest.raises(cs.sc.Refused, match="given with --speed-file"):
        cs.read_speed("glimmer", tmp_path, speed_file=path)


UNFIT = {
    "memory after 7K": (
        {"stop": "memory", "peak_gib": 20.7, **one_read("7K", 900.0)},
        "memory",
    ),
    "memory before the first read": ({"stop": "memory", "cold_reads": []}, "memory"),
    "swap": ({"stop": "swap"}, "swap"),
    "pressure": ({"stop": "pressure"}, "pressure"),
    "high peak without a stop": ({"peak_gib": 20.6}, "memory"),
}


@pytest.mark.parametrize("case", UNFIT)
def test_a_model_that_did_not_fit_is_refused(laptop: Laptop, case: str) -> None:
    changes, word = UNFIT[case]
    laptop.result("glimmer", **changes)
    found = snapshot(laptop.home)
    tries = [
        laptop.sh("--profile", "glimmer"),
        laptop.sh("glimmer", script="laptop-setup.sh"),
    ]
    assert snapshot(laptop.home) == found
    path = named_result(laptop, **changes)
    named = snapshot(laptop.home)
    tries.append(laptop.sh("--profile", "glimmer", "--speed-file", path))
    assert snapshot(laptop.home) == named and not laptop.lines("curl")
    for res in tries:
        assert res.returncode == 1, both(res)
        assert "did not fit on this Mac" in res.stderr
        assert cs.sc.NO_FIT[word] in res.stderr
        peak = changes.get("peak_gib", 19.8)
        assert f"highest memory was {peak} GiB" in res.stderr
        assert "speed-check.py --only glimmer\n" in res.stderr
        assert commands(res) == ["thinkingcap"]


def test_a_speed_by_hand_does_not_say_that_it_fits(laptop: Laptop) -> None:
    by_hand = ("--profile", "glimmer", "--read-speed", "300")
    path = named_result(laptop, stop="swap")
    laptop.result("glimmer")  # a good found result does not hide the named one
    before = snapshot(laptop.home)
    tries = [laptop.sh(*by_hand, "--speed-file", path)]
    assert snapshot(laptop.home) == before
    Path(path).write_text(json.dumps(result_data("glimmer")))
    laptop.result("glimmer", stop="swap")  # and the other way round
    before = snapshot(laptop.home)
    tries += [
        laptop.sh(*by_hand),
        laptop.sh(*by_hand[:2], "--speed-file", path),
        laptop.sh("glimmer", *by_hand[2:], script="laptop-setup.sh"),
    ]
    assert snapshot(laptop.home) == before and not laptop.lines("curl")
    for res in tries:
        assert res.returncode == 1 and "did not fit on this Mac" in res.stderr
        assert "speed-check.py --only glimmer\n" in res.stderr


def test_an_unfit_result_of_another_mac_does_not_refuse(laptop: Laptop) -> None:
    laptop.result("glimmer", stop="memory", chip="Apple M5 Max")
    assert limits_of(laptop, "--read-speed", "150")[0] == 118_000
    point, _, text = limits_of(laptop)
    assert point == 130_000 and "from another Mac" in text


def test_an_unfit_result_of_another_splash_does_not_refuse(laptop: Laptop) -> None:
    laptop.result("glimmer", stop="memory", peak_gib=20.7, splash="1.9.2")
    point, _, text = limits_of(laptop)
    assert point == 130_000 and "from another Splash version" in text
    assert "did not fit" not in text
    path = named_result(laptop, stop="memory", splash="1.9.2")
    res = laptop.sh("--profile", "glimmer", "--speed-file", path)
    assert res.returncode == 1 and "from another Splash version" in res.stderr
    assert "did not fit" not in res.stderr and not laptop.lines("curl")


def test_a_result_without_the_splash_version_is_not_used(laptop: Laptop) -> None:
    data = result_data("glimmer", stop="memory")
    del data["splash"]
    laptop.result("glimmer")
    (laptop.root / cs.sc.RESULTS["glimmer"]).write_text(json.dumps(data))
    point, _, text = limits_of(laptop)
    assert point == 130_000 and "cannot be read" in text


@pytest.mark.parametrize("speed", ["0", "-5", "fast", "1e9", "", "nan", "200000"])
def test_a_wrong_speed_by_hand_stops(laptop: Laptop, speed: str) -> None:
    res = laptop.sh("--profile", "glimmer", f"--read-speed={speed}")
    if speed:
        assert res.returncode == 1 and "must be a number" in res.stderr
        assert not snapshot(laptop.home)
    else:  # an empty value is no value
        assert "assumption" in res.stdout


def test_too_slow_installs_nothing(laptop: Laptop) -> None:
    # 0.8 x 1200 x 85.4 = 81,984; 85.5 gives 82,080.
    res = laptop.sh("--profile", "glimmer", "--read-speed", "85.4")
    assert res.returncode == 1 and "too slow on this Mac" in res.stderr
    assert not snapshot(laptop.home) and not laptop.lines("curl")
    assert limits_of(laptop, "--read-speed", "85.5")[:2] == (60_000, 1200)


def test_a_low_point_gets_the_longest_timeout(laptop: Laptop) -> None:
    res = laptop.sh("--profile", "glimmer", "--read-speed", "110")
    assert res.returncode == 0, both(res)
    assert setting(laptop.overlay, "thresholdTokens") == 83_000
    assert setting(laptop.overlay, "streamFirstEventTimeoutSeconds") == 1200


# --- the default ---
def commands(res: subprocess.CompletedProcess[str]) -> list[str]:
    """The names in the install commands of a message."""
    return re.findall(r": bash \S+/laptop-setup\.sh (\w+)$", res.stderr, re.M)


def default_lines(res: subprocess.CompletedProcess[str]) -> list[str]:
    """The names in the lines that say which one is the default."""
    return re.findall(r"No name was given, so this is .*: (\w+)$", res.stderr, re.M)


@pytest.mark.parametrize("name", NAMES)
def test_one_line_sets_the_default(laptop: Laptop, name: str) -> None:
    line = 'DEFAULT_PROFILE = "{}"  # set when the default is chosen\n'
    laptop.patch("candidate_setup.py", line.format(DEFAULT), line.format(name))
    for args, script in (
        (["--dry-run"], "laptop-setup.sh"),
        (["--default-candidate", "--dry-run"], "setup-qwen4-local.sh"),
    ):
        res = laptop.sh(*args, script=script)
        assert res.returncode == 0, both(res)
        assert f"Profile               : {name} (" in res.stdout
        assert default_lines(res) == ([name] if script == "laptop-setup.sh" else [])
    res = laptop.sh("--check-only", script="laptop-setup.sh")
    assert res.returncode == 1 and f"{name} is not installed" in res.stderr
    assert default_lines(res) == [name]


def test_no_second_place_names_a_default() -> None:
    names = "|".join(NAMES)
    named = rf"(?i)\bdefault.*\b({names})\b|\b({names})\b.*\bdefault"
    fixed = rf"""(^|[^=!])=\s*["']?({names})\b|:-({names})\b"""
    files = [REPO / "README.md", Path(__file__)]
    for pattern in ("scripts/*.py", "scripts/*.sh", "docs/*.md", ".github/*/*.yml"):
        files += REPO.glob(pattern)
    hits = [
        line
        for path in files
        for line in path.read_text().splitlines()
        if re.search(named, line) or re.search(fixed, line)
    ]
    assert hits == [
        f'DEFAULT_PROFILE = "{DEFAULT}"  # set when the default is chosen'
    ]
    assert DEFAULT in cs.CANDIDATES


def test_a_slow_measured_default_stops(laptop: Laptop) -> None:
    # 0.8 x 1200 x 100 = 96,000; minus 22,000 is 74,000.
    laptop.result(DEFAULT, **reads(100.0))
    before = snapshot(laptop.home)
    for args in ([], ["--dry-run"]):
        res = laptop.sh(*args, script="laptop-setup.sh")
        assert res.returncode == 1 and commands(res) == [OTHER, DEFAULT]
        assert "100 tokens/s" in res.stderr and "74,000 tokens" in res.stderr
        assert snapshot(laptop.home) == before and not laptop.lines("curl")
    res = laptop.sh("--default-candidate")
    assert res.returncode == 1 and commands(res) == [OTHER, DEFAULT]
    assert snapshot(laptop.home) == before


def test_the_stop_repeats_a_named_result(laptop: Laptop) -> None:
    laptop.result(DEFAULT, **reads(100.0))
    path = laptop.tmp / "my result.json"
    (laptop.root / cs.sc.RESULTS[DEFAULT]).rename(path)
    res = laptop.sh("--speed-file", str(path), script="laptop-setup.sh")
    assert res.returncode == 1
    assert f"laptop-setup.sh {DEFAULT} --speed-file '{path}'\n" in res.stderr
    assert f"laptop-setup.sh {OTHER}\n" in res.stderr


def test_a_measured_default_at_the_least_point_installs(laptop: Laptop) -> None:
    # 0.8 x 1200 x 101.1 = 97,056; minus 22,000 is 75,056.
    laptop.result(DEFAULT, **reads(101.1))
    res = laptop.sh("--no-update", "--skip-agent", script="laptop-setup.sh")
    assert res.returncode == 0, both(res)
    assert cells(res)["setup"] == DEFAULT
    assert setting(laptop.overlay, "thresholdTokens") == 75_000


@pytest.mark.parametrize("name", NAMES)
def test_a_named_slow_setup_installs(laptop: Laptop, name: str) -> None:
    laptop.result(name, **reads(100.0))
    args = (name, "--no-update", "--skip-agent")
    res = laptop.sh(*args, script="laptop-setup.sh")
    assert res.returncode == 0, both(res)
    assert setting(laptop.overlay, "thresholdTokens") == 74_000


@pytest.mark.parametrize("args", [[], ["--read-speed", "100"]])
def test_only_a_measured_speed_stops_the_default(
    laptop: Laptop, args: list[str]
) -> None:
    # A limit that no speed can reach: the assumption and a given number still install.
    laptop.patch(
        "candidate_setup.py",
        "DEFAULT_LEAST_POINT = 75_000",
        "DEFAULT_LEAST_POINT = 999_000",
    )
    res = laptop.sh("--default-candidate", *args)
    assert res.returncode == 0 and laptop.start.exists(), both(res)
    laptop.result(DEFAULT)
    assert laptop.sh("--default-candidate").returncode == 1


def test_a_default_below_the_floor_names_only_the_other_one(laptop: Laptop) -> None:
    laptop.result(DEFAULT, **reads(80.0))
    res = laptop.sh("--default-candidate")
    assert res.returncode == 1 and "too slow on this Mac" in res.stderr
    assert commands(res) == [OTHER]
    res = laptop.sh("--profile", DEFAULT)
    assert res.returncode == 1 and commands(res) == []


# --- failures leave HOME as it was ---
@pytest.mark.parametrize("name", ["setup-qwen4-local.sh", "laptop-setup.sh"])
def test_python_leaves_no_compiled_files(name: str) -> None:
    """The snapshots show it only with the python3 of macOS, so the text is checked too."""
    text = (REPO / "scripts" / name).read_text()
    assert "\nexport PYTHONDONTWRITEBYTECODE=1\n" in text
    calls = re.findall(r"\bpython3 -I.*", text.replace('"python3 -I"', ""))
    assert calls and all(c.startswith("python3 -I -B ") for c in calls)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("mode", ["wrong", "22", "60"])
def test_a_bad_download_leaves_home_unchanged(
    laptop: Laptop, name: str, mode: str
) -> None:
    laptop.set(curl_mode=mode)
    res = laptop.sh("--profile", name)
    want = {"wrong": "sha256", "22": "download failed", "60": "secure connection"}
    assert res.returncode == 1 and want[mode] in res.stderr
    assert untouched(laptop)


@pytest.mark.parametrize("change", ["content", "size", "missing"])
def test_a_changed_model_file_stops(laptop: Laptop, change: str) -> None:
    assert laptop.sh("--profile", "glimmer").returncode == 0
    path = cs.sc.blob_of(laptop.root, cs.sc.files_of(["glimmer"])[0])
    path = next(
        p for p in path.parent.iterdir() if p.stat().st_size == len(path_data(laptop))
    )
    data = path.read_bytes()
    if change == "content":
        path.write_bytes(b"y" * len(data))
    elif change == "size":
        path.write_bytes(data[:-1])
    else:
        path.unlink()
    before = snapshot(laptop.home)
    res = laptop.sh("--profile", "glimmer", "--skip-download", "--read-speed", "400")
    assert res.returncode == 1 and "[ERROR]" in res.stderr
    assert ("sha256" if change == "content" else "wrong size") in res.stderr
    assert snapshot(laptop.home) == before


def path_data(laptop: Laptop) -> bytes:
    """The made-up content of the first pinned file."""
    row = cs.sc.files_of(["glimmer"])[0]
    name = f"{row['repo']}/resolve/{row['revision']}/{row['path']}".replace("/", "_")
    return (laptop.state / "hub" / name).read_bytes()


def test_a_planted_file_stops(laptop: Laptop) -> None:
    assert laptop.sh("--profile", "glimmer").returncode == 0
    (laptop.root / "files/glimmer/draft/tokenizer.json").write_text("{}")
    res = laptop.sh("--profile", "glimmer")
    assert res.returncode == 1 and "not in the pinned list" in res.stderr


def test_a_folder_of_someone_else_is_left_alone(laptop: Laptop) -> None:
    laptop.root.mkdir(parents=True)
    (laptop.root / "mine.txt").write_text("keep")
    before = snapshot(laptop.home)
    res = laptop.sh("--profile", "glimmer")
    assert res.returncode == 1 and "was not made by" in res.stderr
    assert snapshot(laptop.home) == before


def test_little_disk_stops(laptop: Laptop) -> None:
    laptop.set(df="/dev/x 971350180 300000000 9437184 97% /")
    res = laptop.sh("--profile", "glimmer")
    assert res.returncode == 1 and "free disk is 9.0 GiB" in res.stderr
    assert untouched(laptop)


@pytest.mark.parametrize("name", NAMES)
def test_dry_run_changes_nothing(laptop: Laptop, name: str) -> None:
    res = laptop.sh(name, "--dry-run", script="laptop-setup.sh")
    assert res.returncode == 0, both(res)
    assert untouched(laptop) and not laptop.lines("curl")
    assert "=== DRY-RUN PLAN (no changes made) ===" in res.stdout
    for text in ("--max-memory 20G", "--max-context 262144", "loopback only", "xhigh"):
        assert text in res.stdout
    calls = laptop.state / "calls"
    assert not calls.exists() or "pull" not in calls.read_text()


# --- omp ---
def test_without_omp_the_dry_run_fails_like_the_install(laptop: Laptop) -> None:
    (laptop.bin / "omp").unlink()
    for args in (["--dry-run"], []):
        res = laptop.sh("--profile", "glimmer", *args)
        assert res.returncode == 1 and "omp is not installed" in res.stderr
        assert "@oh-my-pi/pi-coding-agent@19.8.9" in res.stderr
        assert untouched(laptop)


@pytest.mark.parametrize(
    ("version", "ok"),
    [("19.8.8", False), ("19.8.9", True), ("19.8.10", True), ("20.0.0", True)],
)
def test_omp_version(laptop: Laptop, version: str, ok: bool) -> None:
    laptop.set(omp_version=version)
    res = laptop.sh("--profile", "glimmer", "--dry-run")
    assert (res.returncode == 0) == ok
    assert ("too old" in res.stderr) == (not ok)
    assert ("newer than the tested" in res.stderr) == (ok and version != "19.8.9")


def with_bun(laptop: Laptop) -> str:
    folder = laptop.home / ".bun/bin"
    s = laptop.state
    new = s / "new-omp"
    new.write_text(f"#!/bin/sh\n{laptop.omp_body()}\n")
    new.chmod(0o755)
    laptop.stub(
        "bun",
        f'case "$1" in --version) echo 1.4.4;; install) echo "bun $*" >> "{s}/calls"; echo 19.8.9 > "{s}/omp_version"; cp -p "{new}" "{folder}/omp";; esac',
        folder,
    )
    return f"{laptop.bin}:{folder}:/usr/bin:/bin"


@pytest.mark.parametrize("before", ["missing", "old"])
def test_install_omp(laptop: Laptop, before: str) -> None:
    path = with_bun(laptop)
    (laptop.bin / "omp").unlink()
    if before == "old":
        laptop.set(omp_version="19.8.6")
        shutil.copy2(laptop.state / "new-omp", laptop.home / ".bun/bin/omp")
    res = laptop.sh("--profile", "glimmer", "--install-omp", PATH=path)
    assert res.returncode == 0, both(res)
    calls = (laptop.state / "calls").read_text().splitlines()
    want = "bun install -g @oh-my-pi/pi-coding-agent@19.8.9"
    assert [c for c in calls if c.startswith("bun")] == [want]


def test_install_omp_without_bun_stops_first(laptop: Laptop) -> None:
    (laptop.bin / "omp").unlink()
    res = laptop.sh("--profile", "glimmer", "--install-omp")
    assert res.returncode == 1 and "Bun 1.4.4+ is not installed" in res.stderr
    assert untouched(laptop) and not laptop.lines("curl")


# --- options and other profiles ---
@pytest.mark.parametrize(
    "args",
    [
        ["--profile", "36gb", "--read-speed", "300"],
        ["--profile", "36gb", "--install-omp"],
        ["--profile", "36gb", "--speed-file", "x.json"],
        ["--profile", "glimmer", "--speed-file="],
        ["--profile", "36gb", "--default-candidate"],
        ["--profile", "glimmer", "--install-omp", "--offline"],
        ["--profile", "glimmer", "--ignore-result"],
        ["--profile", "36gb", "--dry-run", "--ignore-result"],
        ["--profile", "glimmer", "--profile-json", str(SETUP)],
        ["--profile", "other"],
    ],
)
def test_options_that_do_not_fit(laptop: Laptop, args: list[str]) -> None:
    res = laptop.sh(*args)
    assert res.returncode == 2 and "[ERROR]" in res.stderr
    assert untouched(laptop)


def test_auto_never_picks_a_candidate(laptop: Laptop) -> None:
    res = laptop.sh("--skip-download", "--dry-run")
    assert res.returncode == 0 and "Profile               : 36gb-tight" in res.stdout


def test_another_profile_puts_the_candidate_files_away(laptop: Laptop) -> None:
    assert laptop.sh("--profile", "thinkingcap").returncode == 0
    res = laptop.sh("--profile", "36gb-tight", "--skip-download")
    assert res.returncode == 0, both(res)
    assert not laptop.instruction.exists()
    assert not (laptop.omp_dir / "keep-task.ts").exists()
    names = [
        p.name for p in (laptop.home / ".local/state/qwen4-splash/backups").iterdir()
    ]
    assert [n for n in names if n.startswith("keep-task.ts")]
    assert not [n for n in names if n.startswith("qwen4-mac-local.md")]
    launcher = (laptop.home / ".local/bin/omp-qwen4").read_text()
    assert "keep-task" not in launcher and "startup:" not in laptop.overlay


# --- files of someone else in the way ---
TARGETS = [
    ".local/bin/qwen4-splash-start",
    ".local/bin/qwen4-splash-stop",
    ".local/bin/omp-qwen4",
    ".config/qwen4-splash/omp/local-splash.ts",
    ".config/qwen4-splash/omp/local.yml",
    ".config/qwen4-splash/omp/keep-task.ts",
]


def put(laptop: Laptop, target: str) -> Path:
    path = laptop.home / target
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("mine\n")
    return path


def test_the_list_of_targets_is_whole(whole) -> None:
    _, laptop, _ = whole
    folders = (laptop.home / ".local/bin", laptop.omp_dir)
    files = {p for folder in folders for p in folder.iterdir()}
    assert files == {laptop.home / t for t in TARGETS}


@pytest.mark.parametrize("target", TARGETS)
def test_a_foreign_file_in_the_way_stops_first(laptop: Laptop, target: str) -> None:
    path = put(laptop, target)
    before = snapshot(laptop.home)
    for args in (["--dry-run"], []):
        res = laptop.sh("--profile", "glimmer", *args)
        assert res.returncode == 1, both(res)
        assert f"{path} is not generated by this script. Move it away" in res.stderr
        assert "Install complete" not in res.stdout
        assert snapshot(laptop.home) == before and not laptop.lines("curl")


def test_every_file_in_the_way_is_listed(laptop: Laptop) -> None:
    paths = [put(laptop, t) for t in TARGETS[:-1]]
    link = laptop.home / TARGETS[-1]
    link.symlink_to(paths[0])
    own_instruction(laptop)
    before = snapshot(laptop.home)
    res = laptop.sh("--default-candidate")
    assert res.returncode == 1 and snapshot(laptop.home) == before
    for path in (*paths, link, laptop.instruction):
        assert f"  - {path} is " in res.stderr
    assert f"{link} is a symlink" in res.stderr and link.is_symlink()


@pytest.mark.parametrize("args", [[], ["--measure"]])
def test_no_check_after_an_install_that_stopped(
    laptop: Laptop, args: list[str]
) -> None:
    path = put(laptop, TARGETS[2])
    own_speed_port(laptop)
    before = snapshot(laptop.home)
    res = laptop.sh("glimmer", "--no-update", *args, script="laptop-setup.sh")
    assert res.returncode == 1, both(res)
    assert f"{path} is not generated by this script. Move it away" in res.stderr
    # With --measure it is found before the speed check, which takes long.
    why = "Nothing was measured and nothing was installed." if args else "The install stopped"
    assert why in res.stderr
    assert ("== Install glimmer ==" in res.stderr) == (not args)
    assert "== Check" not in res.stderr and "== Measure" not in res.stderr
    assert not laptop.lines("loads") and not laptop.lines("curl")
    assert snapshot(laptop.home) == before


def without_models(laptop: Laptop) -> dict[str, str]:
    """HOME without the folder of the speed check, which has the model files."""
    found = snapshot(laptop.home).items()
    return {p: h for p, h in found if not p.startswith(str(laptop.root))}


def own_speed_port(laptop: Laptop) -> None:
    """The speed check's usual port can be in use on the machine that runs this test."""
    laptop.patch(
        "laptop-setup.sh",
        '--only "${name}" --yes',
        f'--only "${{name}}" --yes --port {laptop.port}',
    )


def test_our_own_older_file_is_backed_up_and_replaced(laptop: Laptop) -> None:
    assert laptop.sh("--profile", "glimmer").returncode == 0
    path, new = laptop.omp_dir / "local.yml", laptop.overlay
    path.write_text(new + "# older\n")
    res = laptop.sh("--profile", "glimmer")
    assert res.returncode == 0 and f"Updated {path}" in res.stdout
    assert laptop.overlay == new
    (backup,) = (laptop.home / ".local/state/qwen4-splash/backups").iterdir()
    assert backup.read_text() == new + "# older\n"


# --- the instruction in omp's own folder ---
def own_instruction(laptop: Laptop, text: str = "mine\n") -> None:
    laptop.instruction.parent.mkdir(parents=True, exist_ok=True)
    laptop.instruction.write_text(text)


def test_instruction_when_there_is_none(laptop: Laptop) -> None:
    res = laptop.sh("--profile", "glimmer")
    assert res.returncode == 0 and f"Created {laptop.instruction}" in res.stdout
    assert laptop.instruction.is_file()


def test_an_identical_instruction_is_left_without_a_word(laptop: Laptop) -> None:
    assert laptop.sh("--profile", "glimmer").returncode == 0
    laptop.instruction.chmod(0o600)
    # Also without the record: the same content is enough.
    (laptop.home / ".local/state/qwen4-splash/instruction.sha256").unlink()
    before = laptop.instruction.stat()
    for args in (["--dry-run"], []):
        res = laptop.sh("--profile", "glimmer", *args)
        assert res.returncode == 0 and laptop.instruction.name not in both(res)
    after = laptop.instruction.stat()
    assert (after.st_ino, after.st_mode) == (before.st_ino, before.st_mode)


def test_our_own_older_instruction_is_replaced(laptop: Laptop) -> None:
    # The two setups have different texts, so the other one's file is an older one of ours.
    assert laptop.sh("--profile", "glimmer").returncode == 0
    old = laptop.instruction.read_text()
    plan = laptop.sh("--profile", "thinkingcap", "--dry-run")
    assert f"update     {laptop.instruction}" in plan.stdout
    assert laptop.instruction.read_text() == old
    res = laptop.sh("--profile", "thinkingcap")
    assert res.returncode == 0 and f"Updated {laptop.instruction}" in res.stdout
    assert laptop.instruction.read_text() != old
    # The new one is recorded, so it is ours again.
    assert laptop.sh("--profile", "glimmer").returncode == 0
    assert laptop.instruction.read_text() == old


FOREIGN = [
    *("differs", "empty", "changed by the user", "unreadable"),
    *("link to a file", "link to our text", "dead link", "folder"),
]


@pytest.mark.parametrize("case", FOREIGN)
def test_an_instruction_that_is_not_ours_stops_first(laptop: Laptop, case: str) -> None:
    path, elsewhere = laptop.instruction, laptop.home / "notes.md"
    if case in ("changed by the user", "link to our text"):
        assert laptop.sh("--profile", "glimmer").returncode == 0
    path.parent.mkdir(parents=True, exist_ok=True)
    if case == "changed by the user":
        path.write_text(path.read_text() + "And be brief.\n")
    elif case == "link to our text":
        path.rename(elsewhere)
        path.symlink_to(elsewhere)
    elif case == "link to a file":
        elsewhere.write_text("mine\n")
        path.symlink_to(elsewhere)
    elif case == "dead link":
        path.symlink_to("nowhere")
    elif case == "folder":
        path.mkdir()
    else:
        path.write_text("" if case == "empty" else "mine\n")
    before, loads = snapshot(laptop.home), len(laptop.lines("curl"))
    link = os.readlink(path) if path.is_symlink() else None
    if case == "unreadable":
        path.chmod(0)
    try:
        tries = [laptop.sh("--profile", "glimmer", *a) for a in (["--dry-run"], [])]
    finally:
        if case == "unreadable":
            path.chmod(0o644)
    for res in tries:
        assert res.returncode == 1, both(res)
        assert f"  - {path} is there, and it is not" in res.stderr
        assert "Move it away or rename it, then run this again" in res.stderr
    assert f"STOP       {path}" in tries[0].stdout
    assert snapshot(laptop.home) == before and len(laptop.lines("curl")) == loads
    assert (os.readlink(path) if path.is_symlink() else None) == link


def test_undo_removes_our_instruction(laptop: Laptop) -> None:
    assert laptop.sh("--profile", "glimmer").returncode == 0
    res = laptop.sh("--profile", "36gb-tight", "--skip-download")
    assert res.returncode == 0 and not laptop.instruction.exists()
    assert f"Removed {laptop.instruction}" in res.stdout


def test_undo_keeps_a_link(laptop: Laptop) -> None:
    assert laptop.sh("--profile", "glimmer").returncode == 0
    elsewhere = laptop.home / "notes.md"
    laptop.instruction.rename(elsewhere)
    laptop.instruction.symlink_to(elsewhere)
    res = laptop.sh("--profile", "36gb-tight", "--skip-download")
    assert res.returncode == 0 and laptop.instruction.is_symlink()
    assert elsewhere.exists() and "in place" in res.stderr


def test_undo_keeps_an_instruction_the_user_changed(laptop: Laptop) -> None:
    assert laptop.sh("--profile", "thinkingcap").returncode == 0
    text = laptop.instruction.read_text() + "And be brief.\n"
    laptop.instruction.write_text(text)
    args = ("--profile", "36gb-tight", "--skip-download")
    assert f"keep       {laptop.instruction}" in laptop.sh(*args, "--dry-run").stdout
    res = laptop.sh(*args)
    assert res.returncode == 0 and laptop.instruction.read_text() == text
    assert f"Left {laptop.instruction} in place" in res.stderr


def test_undo_says_nothing_about_a_file_it_never_wrote(laptop: Laptop) -> None:
    own_instruction(laptop)
    res = laptop.sh("--profile", "36gb-tight", "--skip-download")
    assert res.returncode == 0 and laptop.instruction.name not in both(res)
    assert laptop.instruction.read_text() == "mine\n"


@pytest.mark.parametrize("changed", [False, True])
def test_the_remove_line_of_the_doc(laptop: Laptop, changed: bool) -> None:
    assert laptop.sh("--profile", "glimmer").returncode == 0
    if changed:
        laptop.instruction.write_text("mine")
    doc = (REPO / "docs/candidate-setup.md").read_text()
    (line,) = re.findall(r"^shasum .*$", doc, re.M)
    laptop.command("bash", "-c", line)
    assert laptop.instruction.exists() == changed


def test_the_remove_lines_delete_only_our_files(laptop: Laptop) -> None:
    lines = remove_lines()
    assert not re.search(r"\brm\s+(-\w*[rR]|--recursive)", lines)
    assert "backups" not in lines and "*" not in lines
    assert laptop.sh("--profile", "glimmer").returncode == 0
    laptop.instruction.parent.joinpath("other.md").write_text("mine")
    state = laptop.home / ".local/state/qwen4-splash"
    for name in ("splash.log", "check-server.log", "check-omp.log", "notes.txt"):
        (state / name).write_text("x")
    (state / "backups").mkdir()
    (state / "backups/local.yml.bak.1").write_text("mine")
    (laptop.omp_dir / "notes.txt").write_text("mine")
    # Not the last line: it needs the copy of the repo in HOME.
    keep = [x for x in lines.splitlines() if "speed-check.py" not in x]
    laptop.command("bash", "-c", "\n".join(keep))
    left = [p for p in snapshot(laptop.home) if not p.startswith(str(laptop.root))]
    assert sorted(left) == sorted(
        str(p)
        for p in (
            laptop.instruction.parent / "other.md",
            state / "notes.txt",
            state / "backups/local.yml.bak.1",
            laptop.omp_dir / "notes.txt",
        )
    )


@pytest.mark.skipif(os.getuid() == 0, reason="root can write everywhere")
def test_a_read_only_instruction_folder_stops_first(laptop: Laptop) -> None:
    own_instruction(laptop)
    before = snapshot(laptop.home)
    laptop.instruction.parent.chmod(0o555)
    try:
        res = laptop.sh("--profile", "glimmer")
    finally:
        laptop.instruction.parent.chmod(0o755)
    assert res.returncode == 1 and "Cannot write in" in res.stderr
    assert snapshot(laptop.home) == before and not laptop.lines("curl")


@pytest.mark.parametrize("older", [False, True])
def test_a_failed_write_of_the_instruction_changes_nothing(
    laptop: Laptop, older: bool
) -> None:
    if older:
        assert laptop.sh("--profile", "thinkingcap").returncode == 0

    def outside() -> dict[str, str]:
        """Without the verified model files, which stay for the next try."""
        found = snapshot(laptop.home).items()
        return {p: h for p, h in found if not p.startswith(str(laptop.root))}

    before = outside()
    laptop.stub(
        "mv", 'case "$*" in *qwen4-mac-local.md*) exit 1;; esac\nexec /bin/mv "$@"'
    )
    res = laptop.sh("--profile", "glimmer")
    assert res.returncode == 1 and "[ERROR] Cannot move the new" in res.stderr
    assert outside() == before


def test_update_profile_keeps_model_and_speed(laptop: Laptop) -> None:
    first = laptop.sh("--profile", "glimmer", "--read-speed", "150")
    assert first.returncode == 0, both(first)
    before = snapshot(laptop.home)
    res = laptop.sh("--update-profile")
    assert res.returncode == 0, both(res)
    assert snapshot(laptop.home) == before
    assert setting(laptop.overlay, "thresholdTokens") == 118_000
    for other in ("thinkingcap", "36gb"):
        res = laptop.sh("--update-profile", "--profile", other)
        assert res.returncode == 1 and "keeps the model" in res.stderr
    assert snapshot(laptop.home) == before


def test_update_profile_takes_a_new_measurement(laptop: Laptop) -> None:
    assert laptop.sh("--profile", "glimmer").returncode == 0
    laptop.result("glimmer")
    assert laptop.sh("--update-profile").returncode == 0
    assert setting(laptop.overlay, "thresholdTokens") == 157_000
    assert "assumption" not in laptop.overlay


def test_a_measurement_replaces_a_speed_given_earlier(laptop: Laptop) -> None:
    first = laptop.sh("--profile", "glimmer", "--read-speed", "150")
    assert first.returncode == 0 and "an estimate" not in both(first)
    laptop.result("glimmer")
    assert laptop.sh("--update-profile").returncode == 0
    assert setting(laptop.overlay, "thresholdTokens") == 157_000


def test_update_profile_keeps_a_named_result_until_a_new_one(laptop: Laptop) -> None:
    path = named_result(laptop, **reads(150.0))
    res = laptop.sh("--profile", "glimmer", "--speed-file", path)
    assert res.returncode == 0, both(res)
    before = laptop.overlay
    assert laptop.sh("--update-profile").returncode == 0
    assert laptop.overlay == before
    laptop.result("glimmer")
    assert laptop.sh("--update-profile").returncode == 0
    assert setting(laptop.overlay, "thresholdTokens") == 157_000


def test_a_found_result_of_no_use_keeps_the_speed_given_earlier(
    laptop: Laptop,
) -> None:
    first = laptop.sh("--profile", "glimmer", "--read-speed", "150")
    assert first.returncode == 0, both(first)
    laptop.result("glimmer", chip="Apple M5 Max")
    res = laptop.sh("--update-profile")
    assert res.returncode == 0 and "from another Mac" in res.stderr
    assert setting(laptop.overlay, "thresholdTokens") == 118_000


def estimate_lines(overlay: str) -> list[str]:
    marks = ("are an estimate from an assumed speed", "the screen can stay silent for")
    return [x for x in overlay.splitlines() if any(m in x for m in marks)]


def test_the_one_command_takes_a_new_measurement(laptop: Laptop) -> None:
    args = ("glimmer", "--no-update", "--skip-agent")
    first = laptop.sh(*args, script="laptop-setup.sh")
    assert first.returncode == 0, both(first)
    assert len(estimate_lines(laptop.overlay)) == 2
    laptop.result("glimmer")
    second = laptop.sh(*args, script="laptop-setup.sh")
    assert second.returncode == 0, both(second)
    assert setting(laptop.overlay, "thresholdTokens") == 157_000
    assert "# Read speed: 200 tokens/s, measured on this Mac" in laptop.overlay
    assert estimate_lines(laptop.overlay) == []


def test_an_absurd_speed_never_lifts_the_cap(laptop: Laptop) -> None:
    assert cs.limits(Fraction(10**12)) == (180_000, 600)
    res = laptop.sh("--profile", "glimmer", "--read-speed", "100000")
    assert res.returncode == 0, both(res)
    assert setting(laptop.overlay, "thresholdTokens") == 180_000
    assert laptop.sh("--update-profile").returncode == 0
    assert setting(laptop.overlay, "thresholdTokens") == 180_000
    before = snapshot(laptop.home)
    res = laptop.sh("--profile", "glimmer", "--read-speed", "999999999")
    assert res.returncode == 1 and "must be a number" in res.stderr
    assert snapshot(laptop.home) == before


def test_self_test_asks_for_the_installed_model(laptop: Laptop) -> None:
    assert laptop.sh("--profile", "glimmer").returncode == 0
    laptop.result("glimmer", stop="memory")  # plays no part here
    res = laptop.sh("--self-test")
    assert res.returncode == 1  # no server runs
    assert "(model: local/glimmer-1.5-int4-q4k)" in res.stdout


# --- the check ---
def test_the_check_needs_the_setup(laptop: Laptop) -> None:
    assert laptop.sh("--profile", "glimmer").returncode == 0
    res = laptop.check("thinkingcap")
    assert res.returncode == 1 and "thinkingcap is not installed" in res.stderr
    assert not laptop.lines("loads")


def test_too_much_memory_is_a_loud_failure(laptop: Laptop) -> None:
    assert laptop.sh("--profile", "glimmer").returncode == 0
    laptop.patch(
        "speed-check.py",
        "\n\nif __name__ ==",
        "\n\ndef rusage(pid):\n    return (int(20.6 * GIB), 0, 0) if pid == Engine.active.proc.pid else None\n\n\nif __name__ ==",
    )
    res = laptop.check("glimmer")
    assert res.returncode == 1
    assert "[ERROR] MEMORY TOO HIGH: 20.6 GiB, the limit is 20.5 GiB" in res.stderr
    assert cells(res)["result"].startswith("FAIL: stopped, engine memory 20.6 GiB")


def test_a_check_that_cannot_start_says_so(laptop: Laptop) -> None:
    note = "The setup is installed, but it was not checked. To check it: "
    vm_stat = (laptop.state / "vm_stat").read_text()
    laptop.set(vm_stat=VM_STAT.format(anonymous=1_200_000))
    assert note not in laptop.check("glimmer").stderr  # not installed yet
    assert laptop.sh("--profile", "glimmer").returncode == 0
    res = laptop.check("glimmer")
    assert res.returncode == 1 and "GiB is needed. Close some apps." in res.stderr
    (command,) = [x.split(note)[1] for x in res.stderr.splitlines() if note in x]
    assert command.endswith("/laptop-setup.sh glimmer --check-only")
    laptop.set(vm_stat=vm_stat)
    with socket.create_server(("127.0.0.1", laptop.installed_port)):
        assert note in laptop.check("glimmer").stderr
        look = laptop.check("glimmer", "--only-look")
        assert look.returncode == 1 and note not in look.stderr
    res = laptop.command("bash", "-c", f"{command} --skip-agent")
    assert res.returncode == 0 and cells(res)["setup"] == "glimmer", both(res)


def test_an_unsolved_task_is_a_failure(laptop: Laptop) -> None:
    assert laptop.sh("--profile", "glimmer").returncode == 0
    (laptop.state / "omp_solves").unlink()
    res = laptop.check("glimmer")
    assert res.returncode == 1
    assert cells(res)["result"] == "FAIL: the coding task is not solved"
    assert STOPPED in res.stderr and USE not in res.stderr
    assert NO_QUESTION not in res.stderr
    res = laptop.check("glimmer", "--skip-agent")
    assert res.returncode == 0 and cells(res)["coding task with omp"] == "-"


def test_slower_than_the_limits_expect_is_a_failure(laptop: Laptop) -> None:
    # The fake engine reads 7K tokens in some milliseconds, so ask for more than any Mac has.
    assert laptop.sh("--profile", "glimmer").returncode == 0
    path = laptop.omp_dir / "local.yml"
    path.write_text(
        laptop.overlay.replace("Read speed: 170 ", "Read speed: 999999999 ")
    )
    res = laptop.check("glimmer", "--skip-agent")
    assert res.returncode == 1 and "run the speed check" in cells(res)["result"]


@pytest.mark.parametrize(("over_half", "result"), [(0, "FAIL"), (1, "PASS")])
def test_the_second_read_must_come_from_the_cache(
    laptop: Laptop, over_half: int, result: str
) -> None:
    assert laptop.sh("--profile", "glimmer").returncode == 0
    laptop.engine(over_half=over_half)
    res = laptop.check("glimmer", "--skip-agent")
    table = cells(res)
    assert re.search(r" s, \d+ of \d+ tokens from the cache$", table["same prompt again"])
    assert res.returncode == (result == "FAIL"), both(res)
    why = ": the cache did not work, the same prompt was read again"
    assert table["result"] == result + (why if result == "FAIL" else "")


def test_a_running_server_is_never_stopped(laptop: Laptop) -> None:
    assert laptop.sh("--profile", "glimmer").returncode == 0
    path = f"{laptop.bin}:/usr/bin:/bin"
    started = subprocess.run(
        [str(laptop.start)],
        env={"HOME": str(laptop.home), "PATH": path},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=60,
    )
    assert started.returncode == 0, started.stdout
    (pid,) = json.loads((laptop.state / "pids").read_text())
    try:
        before = snapshot(laptop.omp_dir)
        for res in (
            laptop.check("glimmer"),
            laptop.sh("glimmer", script="laptop-setup.sh"),
            laptop.sh("--profile", "thinkingcap"),
        ):
            assert res.returncode == 1 and "qwen4-splash-stop" in both(res)
        assert alive(pid) and snapshot(laptop.omp_dir) == before
    finally:
        laptop.command(str(laptop.home / ".local/bin/qwen4-splash-stop"))
    assert not alive(pid)


def test_a_server_started_during_the_download_stops_the_install(
    laptop: Laptop,
) -> None:
    assert laptop.sh("--profile", "glimmer").returncode == 0
    old_id, s = cs.sc.SETUPS["glimmer"]["id"], laptop.state
    pid_file = laptop.home / ".local/state/qwen4-splash/splash.pid"
    before, loads = without_models(laptop), len(laptop.lines("curl"))
    code = "import time; time.sleep(120)"
    server = subprocess.Popen(
        [sys.executable, "-I", "-c", code, "splash", "serve", "--model", old_id]
    )
    try:
        # It runs from the start, but only the download makes it the installed server.
        laptop.stub(
            "curl",
            f'echo {server.pid} > "{pid_file}"\nexec "{sys.executable}" -I "{s}/curl.py" "{s}" "$@"',
        )
        res = laptop.sh("--profile", "thinkingcap")
        assert res.returncode == 1, both(res)
        assert "Stop it with: qwen4-splash-stop" in res.stderr
        assert "The model files are in place" in res.stderr
        assert "run the same command again" in res.stderr
        assert len(laptop.lines("curl")) > loads and server.poll() is None
        after = without_models(laptop)
        assert after.pop(str(pid_file)) and after == before
    finally:
        server.kill()
        server.wait()
    loads = len(laptop.lines("curl"))
    res = laptop.sh("--profile", "thinkingcap")
    assert res.returncode == 0, both(res)
    assert len(laptop.lines("curl")) == loads


@pytest.mark.parametrize("how", ["qwen4-splash-start", "--foreground"])
def test_a_server_with_the_same_model_name_stops_the_install(
    laptop: Laptop, how: str
) -> None:
    """The Qwen4 profiles and thinkingcap share a name, and --foreground writes no pid file."""
    res = laptop.sh("--profile", "36gb-tight", "--skip-download")
    assert res.returncode == 0, both(res)
    assert f'--model "{cs.sc.SETUPS["thinkingcap"]["id"]}"' in laptop.start.read_text()
    models = laptop.home / "local-llm-lab/models"
    for name in ("Qwen4-35B-A3B-oQ4e-mtp", "Qwen4-35B-A3B-DFlash2"):
        (models / name).mkdir(parents=True)
    env = {"HOME": str(laptop.home), "PATH": f"{laptop.bin}:/usr/bin:/bin"}
    server = subprocess.Popen(
        [str(laptop.start), *([how] if how.startswith("--") else [])],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    pid_file = laptop.home / ".local/state/qwen4-splash/splash.pid"
    try:
        end = time.monotonic() + 30
        while not cs.sc.port_answers(laptop.installed_port):
            assert time.monotonic() < end
            time.sleep(0.05)
        if how == "qwen4-splash-start":
            assert server.wait(timeout=30) == 0
        assert pid_file.exists() == (how == "qwen4-splash-start")
        before = without_models(laptop)
        res = laptop.sh("--profile", "thinkingcap")
        assert res.returncode == 1, both(res)
        assert "The model files are in place, but the setup files were not" in res.stderr
        assert "  - the installed server is running. Stop it first" in res.stderr
        assert without_models(laptop) == before
        assert cs.sc.port_answers(laptop.installed_port)
    finally:
        laptop.command(str(laptop.home / ".local/bin/qwen4-splash-stop"))
        if server.poll() is None:
            server.kill()
            server.wait()


STOPPED = "The model server is stopped now."
USE = "To use the setup: qwen4-splash-start, then omp-qwen4 in your project folder."
NO_QUESTION = (
    "omp runs commands and changes files without asking, unless you set tools.approvalMode "
    "in your own omp settings. Commit your work first."
)


def test_a_test_server_that_does_not_end_is_a_failure(laptop: Laptop) -> None:
    earlier = laptop.sh("--profile", "36gb-tight", "--skip-download")
    assert earlier.returncode == 0, both(earlier)
    assert laptop.sh("--profile", "glimmer").returncode == 0
    # It ignores TERM, and the time for KILL is over at once.
    laptop.engine(stubborn=True)
    laptop.patch("speed-check.py", "\nSTOP_WAIT_S = 40\n", "\nSTOP_WAIT_S = 1\n")
    laptop.patch("speed-check.py", "\nKILL_WAIT_S = 10\n", "\nKILL_WAIT_S = 0\n")
    pid = 0
    try:
        res = laptop.check("glimmer", "--skip-agent")
        (pid,) = json.loads((laptop.state / "pids").read_text())
        assert alive(pid) and res.returncode == 1, both(res)
        why = f"the test server did not end, stop it with: kill {pid}"
        assert cells(res)["result"] == f"FAIL: {why}"
        assert f"[ERROR] {why}" in res.stderr
        assert STOPPED not in res.stderr and USE not in res.stderr
        assert NO_QUESTION not in res.stderr
        assert go_back(res) == []  # not while that server runs
    finally:
        cmd = ["/bin/ps", "-ww", "-o", "command=", "-p", str(pid)]
        if pid and str(laptop.state) in subprocess.run(
            cmd, capture_output=True, text=True
        ).stdout:
            os.kill(pid, signal.SIGKILL)
    end = time.monotonic() + 10
    while alive(pid) and time.monotonic() < end:
        time.sleep(0.05)
    assert not alive(pid)


# --- the lines after the table ---
def go_back(res: subprocess.CompletedProcess[str]) -> list[str]:
    """The line that says so and the command under it."""
    lines = res.stderr.splitlines()
    at = [i for i, x in enumerate(lines) if x.startswith("To go back")]
    return [x for i in at for x in lines[i : i + 2]]


def go_back_text(profile: str) -> str:
    return (
        f"To go back to the setup you had before ({profile}), stop the server with "
        "qwen4-splash-stop and run this. Its model files were not touched."
    )


def test_the_check_says_how_to_go_back(laptop: Laptop) -> None:
    for name in ("48gb", "36gb-tight"):
        res = laptop.sh("--profile", name, "--skip-download")
        assert res.returncode == 0, both(res)
    for name in ("glimmer", "thinkingcap"):
        assert laptop.sh("--profile", name).returncode == 0
    # The newest backup is of glimmer, and an older one is of 48gb.
    folder = laptop.home / ".local/state/qwen4-splash/backups"
    stamps = {"48gb": "1", "36gb-tight": "2", "glimmer": "3"}
    for path in folder.glob("qwen4-splash-start.bak.*"):
        profile = re.search(r"\(profile: (.*)\)", path.read_text())[1]
        path.rename(folder / f"qwen4-splash-start.bak.{stamps.pop(profile) * 14}.aB3xYz")
    assert not stamps
    before = snapshot(folder)
    res = laptop.check("thinkingcap", "--skip-agent")
    assert res.returncode == 0, both(res)
    script = laptop.repo / "scripts/setup-qwen4-local.sh"
    command = f"bash {script} --profile 36gb-tight --skip-download"
    assert go_back(res) == [go_back_text("36gb-tight"), command]
    # To compare, the check installed it in a HOME of its own: no brew, no download, nothing left.
    assert not (laptop.state / "calls").exists()
    assert list((laptop.tmp / "tmp").iterdir()) == []
    assert STOPPED in res.stderr and "up to 20 GB of memory" in res.stderr
    # How to start it, that omp does not ask, and only then the way back.
    lines = res.stderr.splitlines()
    at = lines.index(USE)
    assert lines[at : at + 4] == [USE, NO_QUESTION, *go_back(res)]
    assert snapshot(folder) == before
    assert res.stdout.endswith("===== END CANDIDATE CHECK (to here) =====\n")
    back = laptop.command("bash", "-c", go_back(res)[1])
    assert back.returncode == 0, both(back)
    assert "(profile: 36gb-tight)" in laptop.start.read_text()


def test_the_go_back_command_is_quoted_when_needed(laptop: Laptop) -> None:
    laptop.repo = laptop.repo.rename(laptop.tmp / "my repo's copy")
    res = laptop.sh("--profile", "36gb-tight", "--skip-download")
    assert res.returncode == 0, both(res)
    old = laptop.start.read_text()
    assert laptop.sh("--profile", "glimmer").returncode == 0
    res = laptop.check("glimmer", "--skip-agent")
    text, command = go_back(res)
    script = str(laptop.repo / "scripts/setup-qwen4-local.sh")
    assert shlex.split(command)[:2] == ["bash", script]
    back = laptop.command("bash", "-c", command)
    assert back.returncode == 0, both(back)
    assert laptop.start.read_text() == old


def test_a_path_to_paste(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    assert cc.pasted(tmp_path / "a/b-1.sh") == "~/a/b-1.sh"
    for name in ("a b", "a$b", "a'b", "a;b"):
        path = tmp_path / name / "x.sh"
        assert shlex.split(cc.pasted(path)) == [str(path)]
        assert not cc.pasted(path).startswith("~")
    assert cc.pasted(Path("/opt/x.sh")) == "/opt/x.sh"


def test_without_splash_no_start_script_is_made(monkeypatch) -> None:
    """The installer would call brew then."""
    monkeypatch.setattr(cc.shutil, "which", lambda *a, **kw: None)
    monkeypatch.setattr(cc.subprocess, "run", lambda *a, **kw: pytest.fail("it ran"))
    assert cc.start_script_of("36gb-tight") == ""


@pytest.mark.parametrize("own", ["port", "flags", "model folder", "offline default"])
def test_no_go_back_command_that_gives_another_setup(laptop: Laptop, own: str) -> None:
    args = []
    if own in ("port", "flags"):
        path = laptop.tmp / "own.json"
        value = {"port": laptop.port} if own == "port" else {"decode_gap": 100}
        path.write_text(json.dumps(value))
        args = ["--profile-json", str(path)]
    elif own == "model folder":
        args = ["--model-dir", str(laptop.home / "models")]
    res = laptop.sh("--profile", "36gb-tight", "--skip-download", *args)
    assert res.returncode == 0, both(res)
    if own == "offline default":  # --offline itself needs the model files
        text = laptop.start.read_text()
        assert text.count("SPLASH_OFFLINE:-0}") == 1
        laptop.start.write_text(text.replace("SPLASH_OFFLINE:-0}", "SPLASH_OFFLINE:-1}"))
    assert laptop.sh("--profile", "glimmer").returncode == 0
    res = laptop.check("glimmer", "--skip-agent")
    assert res.returncode == 0, both(res)
    assert STOPPED in res.stderr and go_back(res) == []


# "36gb" here is a known name in a file without the lines that decide what runs.
@pytest.mark.parametrize("backup", [None, "glimmer", "other", "", "36gb"])
def test_no_way_back_without_an_earlier_setup(
    laptop: Laptop, backup: str | None
) -> None:
    assert laptop.sh("--profile", "glimmer").returncode == 0
    if backup is not None:
        folder = laptop.home / ".local/state/qwen4-splash/backups"
        folder.mkdir()
        head = f"# Generated by setup-qwen4-local.sh (profile: {backup}).\n"
        (folder / "qwen4-splash-start.bak.20260102030405.aB3xYz").write_text(head)
    res = laptop.check("glimmer", "--skip-agent")
    assert res.returncode == 0, both(res)
    assert go_back(res) == [] and STOPPED in res.stderr
    assert f"{USE}\n{NO_QUESTION}\n" in res.stderr


def test_the_check_knows_the_other_profiles() -> None:
    names = "|".join([*cc.OTHER_PROFILES, *cs.CANDIDATES])
    assert f"\n    auto|{names}) ;;\n" in SETUP.read_text()


def test_the_server_is_started_by_hand_and_keeps_its_memory(whole) -> None:
    """What the line after the table says, looked up in the installed files."""
    _, laptop, res = whole
    assert STOPPED in res.stderr
    launcher = (laptop.home / ".local/bin/omp-qwen4").read_text()
    assert "Start it with qwen4-splash-start." in launcher
    start = laptop.start.read_text()
    assert 'IDLE_RELEASE="${SPLASH_IDLE_RELEASE:-off}"' in start
    assert '--max-memory "20G"' in start


# --- the one command ---
@pytest.mark.parametrize("args", [[OTHER, "--skip-agent"], []])
def test_the_update_starts_the_new_version_once(
    laptop: Laptop, args: list[str]
) -> None:
    laptop.set(git_works="")
    res = laptop.sh(*args, script="laptop-setup.sh")
    assert res.returncode == 0, both(res)
    calls = (laptop.state / "calls").read_text()
    pulls = [c for c in calls.splitlines() if "pull" in c]
    assert len(pulls) == 1 and "--ff-only" in pulls[0]
    assert " -c http.sslVerify=true " in pulls[0]
    assert res.stderr.count(f"== Install {args[0] if args else DEFAULT} ==") == 1


def test_the_update_keeps_the_tls_check_on(laptop: Laptop) -> None:
    s = laptop.state
    laptop.stub(
        "git",
        f'case "$*" in *rev-parse*) cat "{s}/git_head";; *pull*) echo "${{GIT_SSL_NO_VERIFY-unset}} $*" >> "{s}/pulls";; esac',
    )
    res = laptop.sh(
        "--skip-agent", script="laptop-setup.sh", GIT_SSL_NO_VERIFY="1"
    )
    assert res.returncode == 0, both(res)
    (pull,) = (s / "pulls").read_text().splitlines()
    assert pull.startswith("unset ") and " -c http.sslVerify=true " in pull


@pytest.mark.parametrize("scope", ["http.https://github.com/", "http"])
def test_a_tls_setting_for_one_address(laptop: Laptop, scope: str) -> None:
    """With the real git. Only the download itself is a stub, so no network is used."""
    git = ["/usr/bin/git", "-C", str(laptop.repo)]
    url = "https://github.com/example/example.git"
    for args in (
        ["init", "--quiet"],
        ["remote", "add", "origin", url],
        ["config", f"{scope}.sslVerify", "false"],
    ):
        assert laptop.command(*git, *args).returncode == 0
    log = laptop.state / "git_calls"
    laptop.stub(
        "git",
        f'echo "$*" >> "{log}"\ncase "$*" in *" pull --ff-only"*) exit 1;; esac\nexec /usr/bin/git "$@"',
    )
    put(laptop, TARGETS[0])  # the install stops at once
    res = laptop.sh("glimmer", script="laptop-setup.sh")
    assert res.returncode == 1 and "== Install glimmer ==" in res.stderr, both(res)
    one_address = scope != "http"
    assert (" pull " in log.read_text()) == (not one_address)
    warnings = [x for x in res.stderr.splitlines() if "copy that is here" in x]
    assert len(warnings) == 1 and warnings[0].startswith("[WARN] ")
    assert ("switch the TLS check off" in warnings[0]) == one_address
    assert ("did not work" in warnings[0]) == (not one_address)


def test_an_update_that_changes_the_default(laptop: Laptop) -> None:
    path, s = laptop.repo / "scripts/candidate_setup.py", laptop.state
    line = 'DEFAULT_PROFILE = "{}"'
    old, new = line.format(DEFAULT), line.format(OTHER)
    assert path.read_text().count(old) == 1
    (s / "new.py").write_text(path.read_text().replace(old, new))
    laptop.stub(
        "git",
        f'case "$*" in *rev-parse*) cat "{s}/git_head";; *pull*) cp "{s}/new.py" "{path}"; echo new > "{s}/git_head";; esac',
    )
    res = laptop.sh("--skip-agent", script="laptop-setup.sh")
    assert res.returncode == 0, both(res)
    assert default_lines(res) == [OTHER]
    assert cells(res)["setup"] == OTHER
    assert f"(profile: {OTHER})" in laptop.start.read_text()


def test_measure_sets_the_limits(laptop: Laptop) -> None:
    # The speed check's own power and port checks run as they are.
    own_speed_port(laptop)
    res = laptop.sh(
        *("thinkingcap", "--no-update", "--measure", "--skip-agent"),
        script="laptop-setup.sh",
    )
    assert "measured on this Mac by the speed check" in laptop.overlay, both(res)
    assert "assumption" not in laptop.overlay


MEASURE = ("glimmer", "--no-update", "--measure", "--skip-agent")
LEAVE_OUT = "You can also leave out --measure"


def test_measure_with_another_splash_version(laptop: Laptop) -> None:
    own_speed_port(laptop)
    laptop.set(version="Splash 1.9.2")
    res = laptop.sh(*MEASURE, "--other-version", script="laptop-setup.sh")
    assert "measured on this Mac by the speed check" in laptop.overlay, both(res)
    result = json.loads((laptop.root / cs.sc.RESULTS["glimmer"]).read_text())
    assert result["splash"] == "1.9.2"


@pytest.mark.parametrize("omp", ["missing", "of Bun"])
def test_measure_without_omp_and_bun_stops_first(laptop: Laptop, omp: str) -> None:
    own_speed_port(laptop)
    (laptop.bin / "omp").unlink()
    if omp == "of Bun":
        (laptop.bin / "omp").write_text("#!/usr/bin/env bun\n")
        (laptop.bin / "omp").chmod(0o755)
    res = laptop.sh(*MEASURE, script="laptop-setup.sh")
    assert res.returncode == 1 and "Bun 1.4.4+ is not installed" in res.stderr
    assert "Nothing was measured and nothing was installed." in res.stderr
    assert "== Measure" not in res.stderr
    assert not laptop.lines("curl") and untouched(laptop)


def test_the_look_before_measure_leaves_out_an_old_result(laptop: Laptop) -> None:
    own_speed_port(laptop)
    laptop.result("glimmer", stop="memory", peak_gib=20.7)
    path = put(laptop, TARGETS[2])
    before = snapshot(laptop.home)
    res = laptop.sh(*MEASURE, script="laptop-setup.sh")
    assert res.returncode == 1, both(res)
    assert f"{path} is not generated by this script. Move it away" in res.stderr
    assert "Nothing was measured and nothing was installed." in res.stderr
    assert "did not fit" not in res.stderr and "== Measure" not in res.stderr
    assert snapshot(laptop.home) == before and not laptop.lines("curl")


def test_every_stop_of_the_look_stops_before_the_speed_check(laptop: Laptop) -> None:
    own_speed_port(laptop)
    (laptop.repo / "addons/keep-task.ts").unlink()
    res = laptop.sh(*MEASURE, script="laptop-setup.sh")
    assert res.returncode == 1 and "keep-task.ts is missing" in res.stderr
    assert "Nothing was measured and nothing was installed." in res.stderr
    assert "== Measure" not in res.stderr and untouched(laptop)


def test_ignore_result_leaves_out_only_the_found_file(laptop: Laptop) -> None:
    path = named_result(laptop, stop="swap")
    look = ("--dry-run", "--ignore-result")
    laptop.result(DEFAULT, **reads(100.0))
    res = laptop.sh("--default-candidate", *look)
    assert res.returncode == 0 and "assumption" in res.stdout, both(res)
    laptop.result("glimmer", stop="memory")
    assert "assumption" in limits_of(laptop, "--ignore-result")[2]
    assert limits_of(laptop, "--ignore-result", "--read-speed", "150")[0] == 118_000
    res = laptop.sh("--profile", "glimmer", *look, "--speed-file", path)
    assert res.returncode == 1 and "did not fit on this Mac" in res.stderr


def test_an_old_result_that_did_not_fit_gives_the_right_advice(laptop: Laptop) -> None:
    own_speed_port(laptop)
    laptop.result("glimmer", stop="memory", peak_gib=20.7)
    laptop.set(power="Now drawing from 'Battery Power'")
    res = laptop.sh(*MEASURE, script="laptop-setup.sh")
    assert res.returncode == 1 and "mains power" in res.stderr, both(res)
    assert "glimmer does not fit beside what is open" in res.stderr
    assert LEAVE_OUT not in res.stderr and commands(res) == ["thinkingcap"]
NOT_READY = {
    "on battery": ({"power": "Now drawing from 'Battery Power'"}, "mains power"),
    "Low Power Mode": ({"pmset": " lowpowermode         1\n"}, "Low Power Mode is on"),
    "little memory": (
        {"vm_stat": VM_STAT.format(anonymous=1_200_000)},
        "GiB is needed. Close some apps",
    ),
    "another Splash": ({"version": "Splash 1.9.2"}, "Splash is version 1.9.2"),
}


@pytest.mark.parametrize("case", NOT_READY)
def test_measure_stops_before_the_download(laptop: Laptop, case: str) -> None:
    files, why = NOT_READY[case]
    own_speed_port(laptop)
    laptop.set(**files)
    res = laptop.sh(*MEASURE, script="laptop-setup.sh")
    assert res.returncode == 1 and why in res.stderr, both(res)
    assert res.stderr.count("STOP: ") == 1
    assert "Nothing was installed" in res.stderr and LEAVE_OUT in res.stderr
    assert "== Install" not in res.stderr
    assert not laptop.lines("curl") and untouched(laptop)


def test_measure_goes_on_after_a_result_that_did_not_fit(laptop: Laptop) -> None:
    own_speed_port(laptop)
    laptop.result("glimmer", stop="memory", peak_gib=20.7)
    path = laptop.root / cs.sc.RESULTS["glimmer"]
    # It measures again, and this time swap grows: nothing is installed.
    swap = (laptop.state / "swap").read_text()
    laptop.engine(act={"7K": "swap"})
    res = laptop.sh(*MEASURE, script="laptop-setup.sh")
    assert res.returncode == 1 and "Nothing was installed" in res.stderr, both(res)
    assert "close apps and run the same command again" in res.stderr
    assert "leave out --measure" not in res.stderr and "== Install" not in res.stderr
    assert commands(res) == ["thinkingcap"]
    assert json.loads(path.read_text())["stop"] == "swap"
    assert len(laptop.lines("loads")) == 1 and not without_models(laptop)
    # Apps are closed now, and the same command gets to its end.
    laptop.engine()
    laptop.set(swap=swap)
    res = laptop.sh(*MEASURE, script="laptop-setup.sh")
    assert json.loads(path.read_text())["stop"] == "none", both(res)
    assert "measured on this Mac by the speed check" in laptop.overlay
    assert cells(res)["read speed behind limits"].endswith(", measured")


def test_the_order_of_the_steps_with_measure(laptop: Laptop) -> None:
    own_speed_port(laptop)
    s = laptop.state
    laptop.stub("python3", f'echo "$*" >> "{s}/steps"\nexec "{PYTHON}" "$@"')
    res = laptop.sh(*MEASURE, script="laptop-setup.sh")
    assert laptop.start.exists(), both(res)
    marks = {
        "look": r"/candidate_check\.py glimmer --only-look$",
        "speed check": r"/speed-check\.py --only glimmer --yes",
        "install": r"/candidate_setup\.py fetch glimmer ",
        "check": r"/candidate_check\.py glimmer --skip-agent$",
    }
    lines = (s / "steps").read_text().splitlines()
    steps = [k for x in lines for k, mark in marks.items() if re.search(mark, x)]
    # The installer looks again just before it writes the setup files.
    assert steps == ["look", "speed check", "install", "look", "check"]
    assert "--update-profile" not in both(res)
    files = len(cs.sc.files_of(["glimmer"]))
    assert len(laptop.lines("curl")) == files  # nothing is downloaded twice


@pytest.mark.parametrize(
    "args",
    [
        ["other"],
        ["glimmer", "thinkingcap"],
        ["glimmer", "--check-only", "--dry-run"],
        ["glimmer", "--measure", "--read-speed", "300"],
        ["glimmer", "--other-version"],
        ["glimmer", "--read-speed"],
        ["glimmer", "--speed-file"],
        ["glimmer", "--measure", "--speed-file", "x.json"],
        ["--check-only", "--speed-file", "x.json"],
    ],
)
def test_wrong_use_of_the_one_command(laptop: Laptop, args: list[str]) -> None:
    res = laptop.sh(*args, script="laptop-setup.sh")
    assert res.returncode == 2 and "[ERROR]" in res.stderr
    assert untouched(laptop)


# --- the merged hang fix ---
HANG_FIX = {
    "render_omp_launcher": "83fbf815649833ab63a3c2ace4cd6e244c804a9d579df9d242c7a0d92d9d8440",
    "render_omp_extension": "ed159c7c30af91b05814e632157751980d769c11a3a0938cbbcc8c65b65d5d31",
}


@pytest.mark.parametrize("function", HANG_FIX)
def test_launcher_and_extension_differ_only_in_the_title_and_the_addon(
    function: str,
) -> None:
    """With the new variables at their values for the Qwen4 profiles, both are as they were merged."""
    text = re.search(
        rf"^{function}\(\) \{{\n.*?^EOF\n\n?\}}\n", SETUP.read_text(), re.M | re.S
    )
    body = text[0]
    for name, value in (
        ("MODEL_TITLE", "Qwen4-35B-A3B"),
        ("LAUNCH_EXTRA_FILES", ""),
        ("LAUNCH_EXTRA_ARGS", ""),
        ("LAUNCH_EXTRA_ENV", ""),
        ("LAUNCH_NOTE", ""),
    ):
        assert f'\n{name}="{value}"\n' in SETUP.read_text()
        body = body.replace(f"${{{name}}}", value)
    assert hashlib.sha256(body.encode()).hexdigest() == HANG_FIX[function]


# --- what is public ---
@pytest.mark.parametrize("path", NEW_FILES, ids=lambda p: p.name)
def test_public_text(path: Path) -> None:
    text = path.read_text()
    assert _leak_hits(text) == [] and "/Users/" not in text
    for _, pattern in INTERNAL_IDENTIFIER_PATTERNS:
        assert not re.search(pattern, text)
    # No word that ranks the two, no score.
    ranks = r"(?i)\b(winner|winning|won|finalists?|finals|runner-up|scoreboard|scored?|better|best|recommended)\b"
    assert not re.search(ranks, text), path.name
    assert "0.0.0.0" not in text


@pytest.mark.parametrize("path", NEW_FILES, ids=lambda p: p.name)
def test_new_files_have_no_admin_rights_or_bypass(path: Path) -> None:
    assert _guard_hits(path.read_text()) == []


def test_this_file_is_public_too() -> None:
    text = Path(__file__).read_text()
    assert not re.search(r"/Users/[a-z]", text)


def test_the_one_command_is_executable() -> None:
    path = REPO / "scripts" / "laptop-setup.sh"
    assert os.access(path, os.X_OK)
    assert subprocess.run(["bash", "-n", str(path)]).returncode == 0
