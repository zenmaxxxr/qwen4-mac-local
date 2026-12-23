"""scripts/speed-check.py, run as a user runs it: the real script with stub
tools on PATH, a fake engine on loopback, an empty environment, a temporary
HOME and no terminal. No GPU, no network, no model.

The copy that runs has small made-up files in its pinned list and shorter
waits; everything else is the script as it ships.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import mmap
import os
import pty
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "speed-check.py"
GIB = 1024**3
# The Python a laptop has without any setup (3.9), else the one of the tests.
PYTHON = "/usr/bin/python3" if Path("/usr/bin/python3").exists() else sys.executable
USER, HOST, PRODUCT = "zz-user-canary", "zz-host-canary", "ZZProductCanary"

FAKE_ENGINE = r"""
import json, os, signal, socket, subprocess, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# The server looks up its own name when it starts. On a GitHub Mac that takes 35 s each time.
socket.getfqdn = lambda name="": name
state = Path(sys.argv[1])
argv = sys.argv[2:]
cfg = json.loads((state / "engine.json").read_text())
with open(state / "loads", "a") as f:
    f.write(json.dumps(argv) + "\n")
load = len((state / "loads").read_text().splitlines()) - 1
(state / "env").write_text(json.dumps(dict(os.environ)))
print("serving for CANARYTEXT", flush=True)
if load in cfg.get("fail_loads", []):
    sys.exit(3)
if cfg.get("slow_load"):
    (state / "pids").write_text(json.dumps([os.getpid()]))
    (state / "holding").touch()
    time.sleep(120)
child = None
if cfg.get("child"):
    code = "import signal, time\n" + ("signal.signal(signal.SIGTERM, signal.SIG_IGN)\n" if cfg.get("stubborn") else "") + "time.sleep(120)"
    child = subprocess.Popen([sys.executable, "-I", "-c", code])
(state / "pids").write_text(json.dumps([os.getpid()] + ([child.pid] if child else [])))

def end(*_):
    if cfg.get("blind"):
        (state / "ps_blind").touch()
    (state / "termed").touch()
    if cfg.get("stubborn"):
        return
    if child:
        child.kill()
    os._exit(0)

signal.signal(signal.SIGTERM, end)
seen, asked = set(), []
# One entry per load; "a>b" is state a before the first request and b after it.
ane = cfg.get("ane", ["off"])
ane = ane[min(load, len(ane) - 1)].split(">")

def ane_now():
    return ane[min(len(asked), len(ane) - 1)]

class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, body, code=200):
        self.send_response(code)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        table = {"prefill": {"requested_rows": 1000 * len(asked)}, "decode": {"requested_rows": 5}}
        self.reply(json.dumps({
            "ane_ffn": {"state": ane_now(), "share": 0.5641 if ane_now() == "split" else 0, "reason": "CANARYTEXT"},
            "streamed_table": table if "--ple-file-cache" in argv else None,
            "capabilities": {"max_context_tokens": cfg.get("context", 262144)},
            "memory_plan": {"device": {"gpu_core_count": 18}}, "thermal_state": "nominal"}).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text = body.pop("messages")[1]["content"]
        label = text.split()[1].rstrip(".")
        with open(state / "requests", "a") as f:
            f.write(json.dumps({"label": label, "load": load, "ane": ane_now(), "tokens": len(text) // 3, "sha": __import__("hashlib").sha256(text.encode()).hexdigest(), **body}) + "\n")
        act = cfg.get("act", {}).get(label) if load == cfg.get("act_load", load) else None
        if act == "die":
            os._exit(1)
        if act == "http500":
            return self.reply(b"CANARYTEXT", 500)
        if act == "swap":
            (state / "swap").write_text("total = 2048.00M  used = 400.00M  free = 1.00M")
            time.sleep(20)
        if act == "pressure":
            (state / "pressure").write_text("2")
            time.sleep(20)
        if act == "hold":
            (state / "holding").touch()
            while not (state / "release").exists():
                time.sleep(0.02)
        if isinstance(act, dict):  # the Mac changes while this is read
            for name, value in act.items():
                (state / name).write_text(value)
        n = len(text) // 3
        warm = n // 2 + cfg["over_half"] if "over_half" in cfg else n - 5
        cached = warm if text in seen else cfg.get("cached", {}).get(label, 128)
        seen.add(text)
        asked.append(label)
        k = body["max_tokens"]
        events = [{"choices": [{"delta": {"role": "assistant"}}]}, {"choices": [{"delta": {"reasoning_content": "a"}}]},
                  {"choices": [{"delta": {"content": "b"}}]},
                  {"choices": [], "usage": {"prompt_tokens": n, "completion_tokens": k, "prompt_tokens_details": {"cached_tokens": cached}},
                   "timings": {"draft_n": 100, "draft_n_accepted": 40, "predicted_per_second": cfg.get("rate", 77.7)}}]
        self.send_response(200)
        self.end_headers()
        for e in events:
            self.wfile.write(b"data: " + json.dumps(e).encode() + b"\n\n")
            self.wfile.flush()
            time.sleep(0.01)
        self.wfile.write(b"data: [DONE]\n\n")

ThreadingHTTPServer(("127.0.0.1", int(argv[argv.index("--port") + 1])), H).serve_forever()
""".replace("CANARYTEXT", f"{USER} {HOST} {PRODUCT}")

FAKE_CURL = r"""
import json, os, sys, time
from pathlib import Path

state, argv = Path(sys.argv[1]), sys.argv[2:]
with open(state / "curl", "a") as f:
    f.write(json.dumps(argv) + "\n")
mode = (state / "curl_mode").read_text()
out = Path(argv[argv.index("--output") + 1])
data = (state / "hub" / argv[-1].split("https://huggingface.co/")[1].replace("/", "_")).read_bytes()
print("curl: CANARYTEXT", file=sys.stderr)
if mode.isdigit():
    sys.exit(int(mode))
if mode == "wrong":
    data = b"x" * len(data)
have = out.stat().st_size if out.exists() else 0
if mode == "no_ranges" and have:
    sys.exit(33)
end = len(data) // 2 if mode in ("cut", "hold") else len(data)
with open(out, "ab") as f:
    f.write(data[have:end])
if mode == "hold":
    (state / "pids").write_text(json.dumps([os.getpid()]))
    (state / "holding").touch()
    time.sleep(120)
sys.exit(18 if mode == "cut" else 0)
""".replace("CANARYTEXT", f"{USER} {HOST} {PRODUCT}")

VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                              100000.
Pages wired down:                        200000.
Pages purgeable:                              0.
"Translation faults":                 123456789.
Anonymous pages:                         {anonymous}.
File-backed pages:                       131072.
Pages occupied by compressor:             65536.
"""


def load_script(path: Path = SCRIPT):
    spec = importlib.util.spec_from_file_location("speed_check", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["speed_check"] = module
    spec.loader.exec_module(module)
    return module


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def snapshot(root: Path) -> dict[str, str]:
    return {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


class Mac:
    """A pretend 36 GB laptop with an installed qwen4 server that is not running."""

    def __init__(self, tmp: Path) -> None:
        self.home, self.bin, self.state = (
            tmp / "Users" / USER,
            tmp / "bin",
            tmp / "state",
        )
        for d in (self.home, self.bin, self.state / "hub"):
            d.mkdir(parents=True)
        self.root = self.home / ".cache" / "qwen4-speed-check"
        self.port, self.installed_port = free_port(), free_port()
        self.set(
            chip="Apple M3 Pro",
            memsize=str(36 * GIB),
            swap="total = 2048.00M  used = 100.00M  free = 1948.00M  (encrypted)",
            pressure="1",
            macos="26.4.1",
            power="Now drawing from 'AC Power'",
            pmset=" standby              1\n lowpowermode         0\n",
            df=f"/dev/{HOST} 971350180 300000000 200000000 61% /Volumes/{PRODUCT}",
            vm_stat=VM_STAT.format(anonymous=300000),
            ps=f"  501 /Applications/{PRODUCT}.app/{PRODUCT} --user {USER}\n  502 /bin/zsh -c echo splash serve",
            version="Splash 1.9.1",
            help="  --recalibrate-ane     x\n  --ple-file-cache {on,off,auto}\n",
            curl_mode="ok",
        )
        self.engine()
        s = self.state
        py = f'exec "{sys.executable}" -I'
        (s / "engine.py").write_text(FAKE_ENGINE)
        (s / "curl.py").write_text(FAKE_CURL)
        noise = f"echo '{USER} {HOST} {PRODUCT}'"
        stubs = {
            "sysctl": f'case "$*" in *brand_string*) cat "{s}/chip";; *memsize*) cat "{s}/memsize";; *) cat "{s}/swap"; echo; cat "{s}/pressure"; echo;; esac',
            "vm_stat": f'cat "{s}/vm_stat"',
            "sw_vers": f'cat "{s}/macos"',
            "pmset": f'case "$*" in "-g batt") cat "{s}/power";; *) cat "{s}/pmset";; esac; {noise}',
            # As the real one: it runs until the process after -w has ended.
            "caffeinate": f'echo "$$ $PPID $*" >> "{s}/caffeinate"; while kill -0 "$3" 2>/dev/null; do sleep 0.1; done',
            "df": f'echo "Filesystem 1024-blocks Used Available Capacity Mounted on"; cat "{s}/df"',
            "ps": f'case "$*" in *command=*) cat "{s}/ps";; *) [ -e "{s}/ps_blind" ] || exec /bin/ps "$@";; esac',
            "splash": f'case "$*" in --version) cat "{s}/version"; {noise};; "serve --help") cat "{s}/help";; *) {py} "{s}/engine.py" "{s}" "$@";; esac',
            "curl": f'{py} "{s}/curl.py" "{s}" "$@"',
        }
        for name, body in stubs.items():
            (self.bin / name).write_text(f"#!/bin/sh\n{body}\n")
            (self.bin / name).chmod(0o755)
        self.script = tmp / "speed-check.py"
        self.script.write_text(self.patched())
        self.install()

    def set(self, **files: str) -> None:
        for name, text in files.items():
            (self.state / name).write_text(text)

    def engine(self, **cfg: object) -> None:
        self.set(**{"engine.json": json.dumps(cfg)})

    def patched(self) -> str:
        text = SCRIPT.read_text()
        rows = []
        for row in load_script().FILES.split():
            f = row.split("|")
            kinds = {".gguf": b"GGUF", ".safetensors": b"\x08" + bytes(7) + b"{"}
            data = kinds.get(Path(f[4]).suffix, b"") + (f[4] * 40).encode()
            (
                self.state / "hub" / f"{f[2]}/resolve/{f[3]}/{f[4]}".replace("/", "_")
            ).write_bytes(data)
            rows.append(
                "|".join([*f[:5], str(len(data)), hashlib.sha256(data).hexdigest()])
            )
        body = (
            '# BEGIN PINNED FILES\nFILES = """\n'
            + "\n".join(rows)
            + '\n"""\n# END PINNED FILES'
        )
        text, n = re.subn(
            r"# BEGIN PINNED FILES\n.*?# END PINNED FILES",
            lambda _: body,
            text,
            flags=re.S,
        )
        assert n == 1
        for name, value in (
            ("POLL_S", "0.1"),
            ("SETTLE_S", "1"),
            ("PENDING_S", "0.3"),
        ):
            text, n = re.subn(rf"^{name} = \S+", f"{name} = {value}", text, flags=re.M)
            assert n == 1
        return text

    def install(self) -> None:
        start = self.home / ".local/bin/qwen4-splash-start"
        overlay = self.home / ".config/qwen4-splash/omp/local.yml"
        models = self.home / "local-llm-lab/models"
        for p, text in (
            (
                start,
                f'PORT="${{QWEN4_SPLASH_PORT:-{self.installed_port}}}"\nMODEL_DIR="${{QWEN4_MODEL_DIR:-${{HOME}}/local-llm-lab/models}}"\n',
            ),
            (overlay, "modelRoles: {}\n"),
            (models / "Qwen4-35B-A3B-oQ4e-mtp/config.json", "{}"),
            (models / "Qwen4-35B-A3B-DFlash2/config.json", "{}"),
        ):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)

    def argv(self, *args: str, port: int | None = None) -> list[str]:
        env = [
            f"HOME={self.home}",
            f"PATH=/usr/bin:/bin:{self.bin}",
            f"USER={USER}",
            f"HOSTNAME={HOST}",
            f"FLEET={PRODUCT}",
        ]
        # The stubs come first; the system folders are what an empty shell has.
        env[1] = f"PATH={self.bin}:/usr/bin:/bin"
        return [
            "/usr/bin/env",
            "-i",
            *env,
            PYTHON,
            "-B",
            str(self.script),
            "--port",
            str(port or self.port),
            *args,
        ]

    def run(self, *args: str, **kw) -> subprocess.CompletedProcess[str]:
        kw.setdefault("stdin", subprocess.DEVNULL)
        return subprocess.run(
            self.argv(*args),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=60,
            **kw,
        )

    def start(self, *args: str) -> subprocess.Popen[str]:
        """In a process group of its own, so that a test can press Ctrl-C as a terminal does."""
        return subprocess.Popen(
            self.argv(*args),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )

    def lines(self, name: str) -> list:
        p = self.state / name
        return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []

    def wait_for(self, name: str) -> None:
        end = time.monotonic() + 20
        while not (self.state / name).exists():
            assert time.monotonic() < end, f"no {name}"
            time.sleep(0.02)

    def assert_unloaded(self) -> None:
        for pid in json.loads((self.state / "pids").read_text()):
            assert not alive(pid)
        with socket.socket() as s:
            assert s.connect_ex(("127.0.0.1", self.port)) != 0
        assert not (self.root / "run").exists()


@pytest.fixture
def mac(tmp_path: Path):
    mac = Mac(tmp_path)
    yield mac
    # Only after a failed test: a fake engine that is still there, known by its state folder.
    for pid in (mac.lines("pids") or [[]])[0]:
        cmd = ["/bin/ps", "-ww", "-o", "command=", "-p", str(pid)]
        if str(mac.state) in subprocess.run(cmd, capture_output=True, text=True).stdout:
            os.kill(pid, signal.SIGKILL)


def stops(res: subprocess.CompletedProcess[str]) -> list[str]:
    return [x for x in res.stderr.splitlines() if x.startswith("STOP: ")]


def fields(text: str) -> list[dict[str, str]]:
    return [
        dict(p.split("=", 1) for p in x.split(" "))
        for x in text.splitlines()
        if not x.startswith("-----")
    ]


# --- one whole run, looked at from several sides ---
@pytest.fixture(scope="module")
def whole(tmp_path_factory: pytest.TempPathFactory):
    mac = Mac(tmp_path_factory.mktemp("whole"))
    mac.engine(ane=["no_gain", "split", "off"], child=True)
    before = snapshot(mac.home)
    res = mac.run("--yes", "--baseline")
    return mac, res, before


LINE = {
    "chip": r"chip=Apple-M\d+(-Pro|-Max|-Ultra)? gpu_cores=\d+ memory_gb=\d+ macos=[\d.]+ splash=[\d.]+",
    "model": r"model=(glimmer|thinkingcap|qwen4) load_s=[\d.]+(/[\d.]+)* context=\d+ neural=(on:[\d.]+|off:unsupported|[a-z_]+) recalibrated=[a-z_]+ thermal=[a-z_]+ "
    r"table_rows=(-|\d+) peak_gib=[\d.]+ wired_gib=[\d.]+ resident_gib=[\d.]+ wired_rise_gib=[\d.]+ file_gib=2.00/2.00 swap_mb=\d+/\d+ stop=\S+",
    "size": r"size=(7|55|110)K prompt=\d+ cached=128 read_s=[\d.]+ read_tps=[\d.]+ write_tps=77.7 write_by=engine out=\d+/\d+ again_cached=\d+ "
    r"again_read_s=[\d.]+ again_write_tps=77.7 draft=[\d.]+/[\d.]+",
    "table_cache": r"table_cache=(off|on) load_s=[\d.]+ prompt=\d+ cached=128 read_s=[\d.]+ read_tps=[\d.]+ table_rows=\d+ file_gib=2.00/2.00 "
    r"compressed_gib=1.00/1.00 swap_mb=\d+/\d+ stop=\S+",
}


def test_whole_run_prints_the_block(whole) -> None:
    mac, res, _ = whole
    assert res.returncode == 0, res.stderr
    out = res.stdout.splitlines()
    first, last = "----- qwen4 speed check v1 -----", "----- end -----"
    kinds = [x if x in (first, last) else x.split("=")[0] for x in out]
    top, sizes = [first, "chip", "model"], ["size"] * 3
    table = ["table_cache"] * 2
    assert kinds == [
        *(*top, *sizes, last),
        *(*top, *sizes, *table, last),
        *(*top, *sizes, last),
    ]
    for kind, text in zip(kinds, out):
        assert kind in (first, last) or re.fullmatch(LINE[kind], text), text
    rows = fields(res.stdout)
    models = [r for r in rows if "model" in r]
    assert [r["model"] for r in models] == ["glimmer", "thinkingcap", "qwen4"]
    # Glimmer was loaded twice. Only the other two read an n-gram table from the disk.
    assert [r["load_s"].count("/") for r in models] == [1, 0, 0]
    assert models[0]["table_rows"] == "-" and int(models[1]["table_rows"]) > 0
    assert {r["stop"] for r in rows if "stop" in r} == {"none"}
    for r in (r for r in rows if "size" in r):
        assert abs(int(r["prompt"]) / (int(r["size"][:-1]) * 1000) - 1) < 0.05
        assert int(r["again_cached"]) > 0.9 * int(r["prompt"])
    mac.assert_unloaded()


def test_whole_run_starts_the_right_servers(whole) -> None:
    mac, _, _ = whole
    loads = mac.lines("loads")
    value = lambda a, flag: a[a.index(flag) + 1]  # noqa: E731
    assert [value(a, "--ple-file-cache") for a in loads if "--ple-file-cache" in a] == [
        "on",
        "off",
        "on",
        "on",
    ]
    assert {value(a, "--host") for a in loads} == {"127.0.0.1"}
    assert {value(a, "--port") for a in loads} == {str(mac.port)}
    env = json.loads((mac.state / "env").read_text())
    assert env["HOME"] == str(mac.root / "run" / "home")
    everything = mac.lines("requests")
    # Load 0 found the Neural Engine off after the warm-up, so it was not measured.
    assert [r["label"] for r in everything if r["load"] == 0] == ["warm-up-1"]
    requests = everything[1:]
    assert [r["label"] for r in requests[:7]] == [
        "warm-up-1",
        "7K",
        "7K",
        "55K",
        "55K",
        "110K",
        "110K",
    ]
    assert {r["max_tokens"] for r in requests if r["label"] != "warm-up-1"} == {400}
    assert [r["temperature"] for r in requests[1:3]] == [0, 1]
    assert {r["reasoning_effort"] for r in requests[:7]} == {"xhigh"}
    # The same text for both models here means the same text on two machines.
    assert len({r["sha"] for r in requests if r["label"] == "7K"}) == 1


def test_whole_run_leaves_the_install_alone(whole) -> None:
    mac, _, before = whole
    after = snapshot(mac.home)
    assert {p: h for p, h in after.items() if not p.startswith(str(mac.root))} == before


def test_whole_run_shows_no_private_text(whole) -> None:
    mac, res, _ = whole
    texts = [res.stdout, res.stderr]
    texts += [
        p.read_text(errors="replace") + p.name
        for p in mac.root.rglob("*")
        if p.is_file()
    ]
    for canary in (USER, HOST, PRODUCT):
        assert not [t for t in texts if canary in t], canary


def test_whole_run_writes_the_cold_reads_for_the_installer(whole) -> None:
    mac, res, _ = whole
    model, shown = "", {}
    for r in fields(res.stdout):
        model = r.get("model", model)
        if "size" in r:
            shown.setdefault(model, []).append((r["size"], float(r["read_tps"])))
    assert sorted(shown) == ["glimmer", "qwen4", "thinkingcap"]
    for name, reads in shown.items():
        d = json.loads((mac.root / f"speed-{name}.json").read_text())
        assert [(c["size"], c["read_tps"]) for c in d.pop("cold_reads")] == reads
        assert d.pop("peak_gib") >= 0
        assert d == {
            "schema": 1,
            "model": name,
            "chip": "Apple M3 Pro",
            "memory_gb": 36,
            "splash": "1.9.1",
            "stop": "none",
        }
    assert not list(mac.root.glob("*.part"))


def test_a_run_cut_short_keeps_the_old_result(tmp_path: Path) -> None:
    sc = load_script()
    facts = {"chip": "Apple M3 Pro", "memory_gb": 36, "engine": "1.9.1"}
    cold = {"prompt": 7000, "read_s": 10.0, "cached": 128}
    row = sc.new_row("glimmer", peak={"footprint": 19 * GIB})
    row["sizes"] = [{"label": "7K", "cold": cold}, {"label": "55K"}]
    sc.save_result(tmp_path, facts, row)
    path = tmp_path / "speed-glimmer.json"
    before = path.read_text()
    assert json.loads(before)["cold_reads"] == [{"size": "7K", "read_tps": 700.0}]
    sc.save_result(tmp_path, facts, {**row, "stop_word": "interrupted"})
    sc.save_result(tmp_path, facts, {**row, "stop_word": "other"})
    warm = {"label": "7K", "cold": {**cold, "cached": 6000}}
    sc.save_result(tmp_path, facts, {**row, "sizes": [warm]})
    assert path.read_text() == before
    # That it does not fit counts, also before the first read.
    sc.save_result(tmp_path, facts, {**row, "stop_word": "memory", "sizes": []})
    data = json.loads(path.read_text())
    assert (data["stop"], data["cold_reads"]) == ("memory", [])
    before = path.read_text()
    sc.save_result(tmp_path, facts, {**row, "stop_word": "other"})
    assert path.read_text() == before
    row["sizes"] = [{"label": "110K", "cold": cold}]
    sc.save_result(tmp_path, facts, row)
    assert json.loads(path.read_text())["stop"] == "none"
    path.unlink()
    sc.save_result(tmp_path, facts, {**row, "stop_word": "interrupted"})
    assert not path.exists()


def test_what_counts_as_from_the_cache() -> None:
    sc = load_script()
    for prompt, cached, good in (
        *((7000, 0, False), (7000, 3500, False), (7000, 3501, True)),
        # More than half of a short prompt is still what a cold read may have.
        *((600, sc.COLD_TOKENS, False), (600, sc.COLD_TOKENS + 1, True)),
    ):
        assert sc.from_cache({"prompt": prompt, "cached": cached}) == good


def test_block_format_is_stable() -> None:
    sc = load_script()
    facts = {
        "chip": "Apple M3 Pro",
        "gpu_cores": 18,
        "memory_gb": 36,
        "macos": "26.4",
        "engine": "1.9.1",
    }
    one = {
        "prompt": 7000,
        "output": 400,
        "cached": 0,
        "read_s": 10,
        "write_tps": 80.04,
        "write_by": "engine",
        "draft": 0.4,
    }
    row = {
        "name": "thinkingcap",
        "loads": [65, 70.12],
        "table_rows": 4500,
        "context": 262144,
        "neural": "on:0.56",
        "recalibrated": "no",
        "thermal": "nominal",
        "stop": "swap grew by 60 MB",
    }
    row |= {
        "peak": dict.fromkeys(
            ("footprint", "wired", "resident", "wired_rise"), 20 * GIB
        ),
        "swap": [100.4, 160.0],
    }
    row["sizes"] = [
        {
            "label": "7K",
            "cold": one,
            "again": {**one, "cached": 6990, "read_s": 0.2, "draft": None},
        },
        {"label": "55K", "cold": {**one, "cached": 3000, "write_by": "client"}},
        {"label": "110K"},
    ]
    last = {
        "swap": [100, 100],
        "compressed": [GIB, 2 * GIB],
        "file": [5 * GIB, 4 * GIB],
    }
    row["last"] = last
    row["tables"] = [
        sc.new_row(
            "thinkingcap", value="off", loads=[9], last=last, cold=one, table_rows=9
        ),
        sc.new_row("thinkingcap", value="on", stop="interrupted"),
    ]
    head = [
        "----- qwen4 speed check v1 -----",
        "chip=Apple-M3-Pro gpu_cores=18 memory_gb=36 macos=26.4 splash=1.9.1",
    ]
    assert sc.block(facts, row).splitlines() == [
        *head,
        "model=thinkingcap load_s=65.0/70.1 context=262144 neural=on:0.56 recalibrated=no thermal=nominal table_rows=4500 peak_gib=20.00 "
        "wired_gib=20.00 resident_gib=20.00 wired_rise_gib=20.00 file_gib=5.00/4.00 swap_mb=100/160 stop=swap_grew_by_60_MB",
        "size=7K prompt=7000 cached=0 read_s=10.00 read_tps=700.0 write_tps=80.0 write_by=engine out=400/400 again_cached=6990 "
        "again_read_s=0.20 again_write_tps=80.0 draft=0.40/-",
        "size=55K prompt=7000 cached=3000 read_s=- read_tps=- write_tps=80.0 write_by=client out=400/- again_cached=- "
        "again_read_s=- again_write_tps=- draft=0.40/-",
        "table_cache=off load_s=9.0 prompt=7000 cached=0 read_s=10.00 read_tps=700.0 table_rows=9 file_gib=5.00/4.00 "
        "compressed_gib=1.00/2.00 swap_mb=100/100 stop=none",
        "table_cache=on load_s=- prompt=- cached=- read_s=- read_tps=- table_rows=- file_gib=-/- compressed_gib=-/- swap_mb=-/- stop=interrupted",
        "----- end -----",
    ]
    assert sc.block(facts, sc.new_row("qwen4", stop="interrupted")).splitlines() == [
        *head,
        "model=qwen4 load_s=- context=- neural=- recalibrated=no thermal=- table_rows=- peak_gib=- wired_gib=- resident_gib=- "
        "wired_rise_gib=- file_gib=-/- swap_mb=-/- stop=interrupted",
        "----- end -----",
    ]


# --- the pinned list and the flags ---
def test_pinned_files() -> None:
    rows = load_script().files_of(["glimmer", "thinkingcap"])
    assert len(rows) == 9 and len({(r["setup"], r["dest"]) for r in rows}) == 9
    assert sum(r["size"] for r in rows) == 56_602_255_122
    for r in rows:
        assert re.fullmatch(r"[0-9a-f]{40}", r["revision"]) and re.fullmatch(
            r"[0-9a-f]{64}", r["sha256"]
        )
        assert ".." not in r["dest"] and not r["dest"].startswith("/")


SHARED = (
    "--host 127.0.0.1 --port 1 --no-webui --offline --activations bf16 --max-context 262144 --max-memory 20G --max-concurrent-requests 1 "
    "--max-cache-disk 4G --persistent-cache --cache-dir /r/run/cache --verify-rows auto --decode-gap 5000 --idle-release off --language-only "
    "--sampling-default temperature=1 --sampling-default top_p=0.95 --shutdown-timeout 0 "
)
FLAGS = {
    "glimmer": "--model local/glimmer-1.5-int4-q4k --model-dir /r/files/glimmer/model/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf "
    "--draft-model /r/files/glimmer/draft --kv-format q4_gs32_zpf16 --sampling-default top_k=64",
    "thinkingcap": "--model local/qwen4-35b-a3b --model-dir /r/files/thinkingcap/model/ThinkingCap-Qwen4-35B-A3B-RCO-Q3_K-00001-of-00002.gguf "
    "--draft-model /r/files/thinkingcap/draft --kv-format int8 --sampling-default top_k=20 --ple-file-cache on --strict-thinking auto "
    "--expert-memory auto --expert-file-cache on",
}


def pairs(argv: list[str]) -> list[tuple[str, ...]]:
    return sorted(
        tuple(x.split()) for x in re.findall(r"--\S+(?: (?!--)\S+)?", " ".join(argv))
    )


@pytest.mark.parametrize("name", FLAGS)
def test_engine_flags(name: str) -> None:
    argv = load_script().command(name, Path("/r"), Path("/m"), 1)
    assert argv[0] == "serve"
    assert pairs(argv[1:]) == pairs((SHARED + FLAGS[name]).split())


# --- checks before anything is written ---
INSTALLED = (
    "the installed qwen4 server is running. Stop it first with qwen4-splash-stop"
)
RUNNING = ("another Splash server is running. Stop it where you started it.",)
PREFLIGHT = {
    "chip": ({"chip": "Intel(R) Core(TM) i9"}, (), "no Apple Silicon chip"),
    "little memory": ({"memsize": str(16 * GIB)}, (), "16 GB of memory"),
    "old macOS": ({"macos": "15.2"}, (), "macOS 15.2 is too old"),
    "disk": (
        {"df": "/dev/x 971350180 300000000 9437184 97% /"},
        (),
        "free disk is 9.0 GiB",
    ),
    "free memory": (
        {"vm_stat": VM_STAT.format(anonymous=1500000)},
        (),
        "free memory is",
    ),
    "pressure": ({"pressure": "2"}, (), "memory pressure is not normal"),
    "engine version": ({"version": "Splash 1.8.0"}, (), "version 1.8.0, not 1.9.1"),
    "battery": (
        {"power": "Now drawing from 'Battery Power'"},
        (),
        "not on mains power",
    ),
    "low power mode": (
        {"pmset": " standby              1\n lowpowermode         1\n"},
        (),
        "Low Power Mode is on",
    ),
    "low power mode, its other name": (
        {"pmset": " standby              1\n powermode            1\n"},
        (),
        "Low Power Mode is on",
    ),
    "splash serve": (
        {"ps": "  77 /opt/homebrew/bin/splash serve --model x"},
        (),
        *RUNNING,
    ),
    "splash shim": (
        {"ps": "  77 /bin/sh /opt/homebrew/bin/splash serve --model x"},
        (),
        *RUNNING,
    ),
    "splash server": (
        {"ps": "  77 /x/python3 -u -P -m server.server /y"},
        (),
        *RUNNING,
    ),
    "splash engine": ({"ps": "  77 /x/engine/splash serve-native /y"}, (), *RUNNING),
    "no process list": ({"ps": ""}, (), "cannot list the running processes"),
}


@pytest.mark.parametrize("case", PREFLIGHT)
def test_a_failed_check_is_one_line_and_changes_nothing(mac: Mac, case: str) -> None:
    files, args, text = PREFLIGHT[case]
    mac.set(**files)
    before = snapshot(mac.home)
    res = mac.run("--yes", *args)
    assert res.returncode == 1 and res.stdout == ""
    assert len(stops(res)) == 1 and text in stops(res)[0], res.stderr
    assert snapshot(mac.home) == before and not mac.root.exists()
    assert not mac.lines("loads") and not mac.lines("curl")


def test_splash_missing(mac: Mac) -> None:
    (mac.bin / "splash").unlink()
    # The script also looks in Homebrew's folder, which can have a real one.
    mac.script.write_text(
        mac.script.read_text().replace("/opt/homebrew/bin", "/nowhere")
    )
    assert stops(mac.run("--yes")) == ["STOP: Splash is not installed."]


@pytest.mark.parametrize("which", ["installed_port", "port"])
def test_a_port_in_use(mac: Mac, which: str) -> None:
    with socket.socket() as s:
        s.bind(("127.0.0.1", getattr(mac, which)))
        s.listen()
        res = mac.run("--yes")
    want = INSTALLED if which == "installed_port" else f"port {mac.port} is in use"
    assert len(stops(res)) == 1 and want in stops(res)[0]


@pytest.mark.parametrize(
    "flag,files",
    [
        ("--skip-power-check", {"power": "Battery"}),
        ("--skip-power-check", {"pmset": " lowpowermode         1\n"}),
        ("--other-version", {"version": "Splash 1.9.4"}),
    ],
)
def test_flags_that_skip_a_check(mac: Mac, flag: str, files: dict) -> None:
    mac.set(**files)
    assert mac.run("--dry-run").returncode == 1
    assert mac.run("--dry-run", flag).returncode == 0


def test_dry_run_writes_and_starts_nothing(mac: Mac) -> None:
    before = snapshot(mac.home)
    res = mac.run("--dry-run", "--baseline")
    assert res.returncode == 0, res.stderr
    assert res.stdout.count("to download") == 9 and res.stdout.count("\nRun ") == 3
    assert snapshot(mac.home) == before and not mac.root.parent.exists()
    assert not mac.lines("loads") and not mac.lines("curl")
    assert not [c for c in (USER, HOST, PRODUCT) if c in res.stdout + res.stderr]


# --- the download ---
def test_no_terminal_needs_yes(mac: Mac) -> None:
    res = mac.run()
    assert res.returncode == 1 and "Add --yes" in res.stderr
    assert re.search(
        r"Download: [\d.]+ GiB from huggingface.co. Free disk now: 190.7 GiB",
        res.stderr,
    )
    assert not mac.root.exists() and not mac.lines("curl")


@pytest.mark.parametrize("answer", ["no", "", "yes"])
def test_the_question_wants_yes(mac: Mac, answer: str) -> None:
    mac.set(curl_mode="6")
    ours, theirs = pty.openpty()
    os.write(ours, f"{answer}\n".encode())
    res = mac.run(stdin=theirs)
    os.close(theirs)
    os.close(ours)
    assert res.returncode == 1
    assert len(mac.lines("curl")) == (1 if answer == "yes" else 0)
    assert mac.root.exists() == (answer == "yes")


def test_download_goes_on_where_it_stopped(mac: Mac) -> None:
    mac.set(curl_mode="cut")
    res = mac.run("--yes", "--only", "thinkingcap")
    assert "continues where it stopped" in stops(res)[0]
    part = next(mac.root.rglob("*.part"))
    half = part.stat().st_size
    assert half > 0
    mac.set(
        curl_mode="60"
    )  # the next run fails before it writes: the half is still there
    mac.run("--yes", "--only", "thinkingcap")
    assert part.stat().st_size == half
    mac.set(curl_mode="ok")
    mac.engine(act={"warm-up-1": "http500"})
    mac.run("--yes", "--only", "thinkingcap")
    assert not list(mac.root.rglob("*.part"))
    links = [p for p in mac.root.rglob("*") if p.is_symlink()]
    assert len(links) == 4  # Splash takes the sha256 of a blob from its name
    for p in links:
        blob = p.resolve()
        assert blob.parent.name == "blobs"
        assert blob.name == hashlib.sha256(blob.read_bytes()).hexdigest()
    n = len(mac.lines("curl"))
    mac.run("--yes", "--only", "thinkingcap")  # all there: nothing is downloaded again
    assert len(mac.lines("curl")) == n


PAGE = b"<!DOCTYPE html><html>This page is blocked</html>"


@pytest.mark.parametrize("kind", [".gguf", ".safetensors"])
def test_a_page_in_place_of_a_model_file_starts_over(mac: Mac, kind: str) -> None:
    mac.engine(act={"warm-up-1": "http500"})
    mac.run("--yes", "--only", "thinkingcap")
    path = next(p for p in mac.root.rglob(f"*{kind}") if p.is_symlink()).resolve()
    data = path.read_bytes()
    path.unlink()
    part = path.with_name(path.name + ".part")
    # As long as the file, so only its start tells that nothing of it is there.
    part.write_bytes(PAGE.ljust(len(data)))
    n = len(mac.lines("curl"))
    res = mac.run("--only", "thinkingcap")
    assert "Add --yes" in res.stderr and part.exists()  # it asks before it deletes
    res = mac.run("--yes", "--only", "thinkingcap")
    assert res.stderr.count("is not a model file, so it starts over") == 1
    assert len(mac.lines("curl")) == n + 1
    assert path.read_bytes() == data and not part.exists()


@pytest.mark.parametrize("pmset", [" powermode            0\n", " powermode            2\n", ""])
def test_other_power_modes_are_not_low_power(monkeypatch, pmset: str) -> None:
    sc = load_script()
    monkeypatch.setattr(sc, "run", lambda *a, **k: pmset)
    assert not sc.low_power_mode()


@pytest.mark.parametrize("data", [b"", b"<", b"<html>ab"])
def test_a_part_that_is_too_short_to_tell_is_kept(tmp_path: Path, data: bytes) -> None:
    sc = load_script()
    part = tmp_path / "x.gguf.part"
    part.write_bytes(data)
    assert not sc.not_a_model(part, {"dest": "model/x.gguf"})
    assert not sc.not_a_model(tmp_path / "none.part", {"dest": "model/x.gguf"})
    part.write_bytes(b"<!DOCTYPE html>")
    assert sc.not_a_model(part, {"dest": "model/x.gguf"})
    assert sc.not_a_model(part, {"dest": "draft/model.safetensors"})
    assert not sc.not_a_model(part, {"dest": "draft/config.json"})


def test_a_network_that_cannot_continue_starts_the_file_over(mac: Mac) -> None:
    mac.set(curl_mode="cut")
    mac.run("--yes", "--only", "thinkingcap")
    assert next(mac.root.rglob("*.part")).stat().st_size > 0
    mac.set(curl_mode="no_ranges")
    mac.engine(act={"warm-up-1": "http500"})
    res = mac.run("--yes", "--only", "thinkingcap")
    assert res.stderr.count("so this file starts over") == 1
    assert len(mac.lines("curl")) == 1 + 1 + 4  # cut, refused, then all four files
    assert mac.lines("loads") and not list(mac.root.rglob("*.part"))


def test_a_second_no_to_a_download_stops(mac: Mac) -> None:
    mac.set(curl_mode="33")
    res = mac.run("--yes")
    assert res.returncode == 1 and len(mac.lines("curl")) == 2
    assert len(stops(res)) == 1 and "curl error 33" in stops(res)[0]


@pytest.mark.parametrize(
    "mode,text",
    [
        ("60", "secure connection"),
        ("35", "secure connection"),
        ("6", "download failed"),
        ("22", "download failed"),
        ("wrong", "sha256"),
    ],
)
def test_a_bad_download_stops(mac: Mac, mode: str, text: str) -> None:
    mac.set(curl_mode=mode)
    res = mac.run("--yes")
    assert res.returncode == 1 and res.stdout == ""
    assert len(stops(res)) == 1 and text in stops(res)[0]
    calls = mac.lines("curl")
    assert len(calls) == 1  # no second try
    assert calls[0][0] == "-q" and calls[0][-1].startswith("https://huggingface.co/")
    assert (
        calls[0][calls[0].index("--proto") + 1]
        == calls[0][calls[0].index("--proto-redir") + 1]
        == "=https"
    )
    assert not {"-k", "--insecure", "--proxy-insecure", "--proxy"} & set(calls[0])
    assert not [
        p for p in (mac.root / "files").rglob("*") if p.is_file()
    ] and not mac.lines("loads")
    assert not [c for c in (USER, HOST, PRODUCT) if c in res.stderr]


def test_a_changed_file_is_not_used(mac: Mac) -> None:
    mac.engine(act={"warm-up-1": "http500"})
    mac.run("--yes", "--only", "thinkingcap")
    path = next(mac.root.rglob("*.gguf"))
    path.write_bytes(b"y" * path.stat().st_size)
    n = len(mac.lines("loads"))
    res = mac.run("--yes", "--only", "thinkingcap")
    assert (
        "wrong sha256" in stops(res)[0]
        and not path.exists()
        and len(mac.lines("loads")) == n
    )


# --- stops during a run ---
STOPS = {
    "swap": ({"act": {"55K": "swap"}}, "swap_grew_by_300_MB", 1),
    "pressure": (
        {"act": {"55K": "pressure"}},
        "memory_pressure_is_not_normal_(level_2)",
        1,
    ),
    "engine dies": ({"act": {"55K": "die"}}, "the_engine_", 1),
    "HTTP 500": ({"act": {"110K": "http500"}}, "the_engine_answered_with_HTTP_500", 2),
    "small context": ({"context": 60000}, "the_engine_serves_only_60000_tokens", 2),
    "no load": ({"fail_loads": [0]}, "the_engine_ended_by_itself", 0),
}


def saved_stop(mac: Mac, name: str) -> str | None:
    """The word in the result file, always one that the installer knows."""
    path = mac.root / f"speed-{name}.json"
    word = json.loads(path.read_text())["stop"] if path.exists() else None
    assert word is None or word in load_script().STOP_WORDS
    return word


@pytest.mark.parametrize("case", STOPS)
def test_a_stop_unloads_and_keeps_the_numbers(mac: Mac, case: str) -> None:
    cfg, text, sizes = STOPS[case]
    mac.engine(**cfg, **({} if case in ("engine dies", "no load") else {"child": True}))
    res = mac.run("--yes", "--only", "thinkingcap")
    rows = fields(res.stdout)
    assert res.returncode == 1 and rows[1]["stop"].startswith(text), res.stderr
    assert len([r for r in rows if "size" in r]) == sizes
    assert not [r for r in rows if "table_cache" in r]
    word = {"swap": "swap", "pressure": "pressure", "no load": None}.get(case, "other")
    assert saved_stop(mac, "thinkingcap") == word
    if case != "no load":
        mac.assert_unloaded()


def test_a_stop_of_one_model_does_not_stop_the_next(mac: Mac) -> None:
    mac.engine(act={"7K": "http500"}, act_load=0, ane=["split"])
    rows = fields(mac.run("--yes").stdout)
    assert [r["stop"] for r in rows if "model" in r] == [
        "the_engine_answered_with_HTTP_500",
        "none",
    ]
    assert len([r for r in rows if "size" in r]) == 3


def test_too_much_engine_memory(mac: Mac) -> None:
    text = mac.script.read_text()
    fake = "\n\ndef rusage(pid):\n    return 21 * GIB, 0, 0\n\n\nif __name__ =="
    mac.script.write_text(text.replace("\n\nif __name__ ==", fake))
    res = mac.run("--yes", "--only", "glimmer")
    row = fields(res.stdout)[1]
    assert row["stop"].endswith("GiB_is_over_20.5_GiB") and float(row["peak_gib"]) >= 21
    assert saved_stop(mac, "glimmer") == "memory"
    assert not mac.root.joinpath("run").exists()


def test_a_short_peak_between_two_looks_counts(mac: Mac) -> None:
    text = mac.script.read_text()
    fake = "\n\ndef highest_footprint(pid):\n    return int(20.6 * GIB)\n\n\nif __name__ =="
    mac.script.write_text(text.replace("\n\nif __name__ ==", fake))
    row = fields(mac.run("--yes", "--only", "glimmer").stdout)[1]
    assert row["stop"] == "engine_memory_20.6_GiB_is_over_20.5_GiB"
    assert row["peak_gib"] == "20.60" and saved_stop(mac, "glimmer") == "memory"


def test_macos_keeps_the_highest_footprint() -> None:
    sc, size = load_script(), 64 * 1024**2
    with mmap.mmap(-1, size) as block:
        block.write(b"x" * size)
        during = sc.rusage(os.getpid())[0]
    after = sc.rusage(os.getpid())[0]
    assert after < during - size / 2
    assert sc.highest_footprint(os.getpid()) >= during


def test_engine_memory_that_cannot_be_read(mac: Mac) -> None:
    text = mac.script.read_text()
    fake = "\n\ndef rusage(pid):\n    return None\n\n\nif __name__ =="
    mac.script.write_text(text.replace("\n\nif __name__ ==", fake))
    row = fields(mac.run("--yes", "--only", "glimmer").stdout)[1]
    assert row["stop"] == "cannot_read_the_engine's_memory"
    assert saved_stop(mac, "glimmer") is None  # no read, and no word on its size
    assert len(mac.lines("loads")) == 1 and not (mac.root / "run").exists()


LATER = {
    "free memory": (
        {"vm_stat": VM_STAT.format(anonymous=1500000)},
        "not_loaded,_free_memory",
    ),
    "battery": (
        {"power": "Now drawing from 'Battery Power'"},
        "not_loaded,_not_on_mains_power",
    ),
    "another server": (
        {"ps": "  77 /opt/homebrew/bin/splash serve --model x"},
        "not_loaded,_another_Splash_server_was_started",
    ),
}


@pytest.mark.parametrize("case", LATER)
def test_checks_before_a_later_load(mac: Mac, case: str) -> None:
    files, text = LATER[case]
    mac.engine(act={"110K": files}, act_load=0, ane=["split"])
    rows = fields(mac.run("--yes").stdout)
    stop = [r["stop"] for r in rows if "model" in r]
    # Without mains power the model that is being read stops too.
    first = "not_on_mains_power_any_more" if case == "battery" else "none"
    assert stop[0] == first and stop[1].startswith(text)
    assert len(mac.lines("loads")) == 1


@pytest.mark.parametrize("flags", [(), ("--skip-power-check",)])
def test_power_is_checked_after_each_timed_read(mac: Mac, flags: tuple) -> None:
    mac.engine(act={"55K": {"power": "Now drawing from 'Battery Power'"}})
    rows = fields(mac.run("--yes", "--only", "glimmer", *flags).stdout)
    labels = [r["label"] for r in mac.lines("requests")]
    if flags:
        assert rows[1]["stop"] == "none" and labels.count("110K") == 2
        return
    assert rows[1]["stop"] == "not_on_mains_power_any_more"
    assert labels == ["warm-up-1", "7K", "7K", "55K"]
    assert saved_stop(mac, "glimmer") == "other"
    mac.assert_unloaded()


@pytest.mark.parametrize("load,word", [(1, "none"), (2, "swap")])
def test_no_fit_in_the_table_cache_run_reaches_the_file(
    mac: Mac, load: int, word: str
) -> None:
    """Load 1 runs with off, load 2 with on, as the setup does. Only that one decides."""
    mac.engine(act={"table": "swap"}, act_load=load)
    res = mac.run("--yes", "--only", "thinkingcap")
    assert res.returncode == (word != "none"), res.stderr
    rows = fields(res.stdout)
    tables = [r["stop"] for r in rows if "table_cache" in r]
    assert rows[1]["stop"] == "none" and len(tables) == load
    assert tables[-1].startswith("swap_grew")
    assert saved_stop(mac, "thinkingcap") == word
    data = json.loads((mac.root / "speed-thinkingcap.json").read_text())
    assert len(data["cold_reads"]) == 3


def test_the_mac_stays_awake_during_a_run(mac: Mac) -> None:
    log = mac.state / "caffeinate"
    assert mac.run("--dry-run").returncode == 0 and not log.exists()
    mac.engine(act={"7K": "hold"})
    p = mac.start("--yes", "--only", "thinkingcap")
    mac.wait_for("holding")
    pid, parent, *args = log.read_text().split()
    assert args == ["-i", "-w", parent] and alive(int(pid))
    (mac.state / "release").touch()
    _, err = p.communicate(timeout=60)
    assert p.returncode == 0, err
    assert not alive(int(pid)) and len(log.read_text().splitlines()) == 1
    assert mac.run("--remove").returncode == 0
    assert len(log.read_text().splitlines()) == 1


@pytest.mark.parametrize("tool", [None, "/nowhere/caffeinate", "/usr/bin/true"])
def test_a_run_goes_on_without_caffeinate(monkeypatch, tool: str | None) -> None:
    sc = load_script()
    monkeypatch.setattr(sc, "find", lambda name: tool)
    done = []
    with sc.awake():
        time.sleep(0.2)  # the third one ends by itself meanwhile
        done.append(1)
    assert done == [1]


@pytest.mark.parametrize("case", ["new calibration", "table cache"])
def test_no_reload_after_a_safety_stop(mac: Mac, case: str) -> None:
    label = "warm-up-1" if case == "new calibration" else "table"
    mac.engine(act={label: "swap"}, act_load=1, ane=["no_gain"])
    model = "glimmer" if case == "new calibration" else "thinkingcap"
    rows = fields(mac.run("--yes", "--only", model).stdout)
    row = rows[1] if case == "new calibration" else rows[-1]
    assert row["stop"].startswith("swap_grew")
    assert len(mac.lines("loads")) == 2
    mac.assert_unloaded()


def test_a_read_from_the_cache_is_not_a_cold_read(mac: Mac) -> None:
    mac.engine(cached={"55K": 3000}, ane=["split"], rate=0)
    rows = fields(mac.run("--yes", "--only", "glimmer").stdout)
    sizes = {r["size"]: r for r in rows if "size" in r}
    assert [r["read_s"] == "-" for r in sizes.values()] == [False, True, False]
    assert sizes["55K"]["cached"] == "3000" and sizes["55K"]["again_read_s"] == "-"
    # This engine reports no rate of its own.
    assert {r["write_by"] for r in sizes.values()} == {"client"}


# How the server ends, and what ps says meanwhile.
CTRL_C = {
    "once": (1, {}),
    "twice, TERM is ignored": (2, {"stubborn": True}),
    "ps fails": (1, {"blind": True}),
    "ps fails, twice, TERM is ignored": (2, {"blind": True, "stubborn": True}),
}


@pytest.mark.parametrize("case", CTRL_C)
def test_ctrl_c(mac: Mac, case: str) -> None:
    """Sent to the whole process group, as a terminal does."""
    times, cfg = CTRL_C[case]
    mac.engine(act={"55K": "hold"}, child=True, **cfg)
    p = mac.start("--yes", "--only", "thinkingcap")
    mac.wait_for("holding")
    t0 = time.monotonic()
    os.killpg(p.pid, signal.SIGINT)
    if times == 2:  # without the second one this waits 40 s
        mac.wait_for("termed")
        assert p.poll() is None
        os.killpg(p.pid, signal.SIGINT)
    out, err = p.communicate(timeout=30)
    assert time.monotonic() - t0 < 15
    assert p.returncode == 130, err
    rows = fields(out)
    assert [r["stop"] for r in rows if "model" in r] == ["interrupted"]
    assert len([r for r in rows if "size" in r]) == 1
    mac.assert_unloaded()
    assert "WARNING" not in err


@pytest.mark.parametrize("number", [signal.SIGTERM, signal.SIGHUP])
def test_other_signals_unload_too(mac: Mac, number: int) -> None:
    mac.engine(act={"55K": "hold"}, child=True)
    p = mac.start("--yes", "--only", "thinkingcap")
    mac.wait_for("holding")
    p.send_signal(number)
    out, err = p.communicate(timeout=30)
    assert p.returncode == 130 and fields(out)[1]["stop"] == "interrupted", err
    mac.assert_unloaded()


@pytest.mark.parametrize("when", ["download", "load"])
def test_ctrl_c_before_the_first_read(mac: Mac, when: str) -> None:
    if when == "download":
        mac.set(curl_mode="hold")
    else:
        mac.engine(slow_load=True)
    p = mac.start("--yes", "--only", "thinkingcap")
    mac.wait_for("holding")
    os.killpg(p.pid, signal.SIGINT)
    out, err = p.communicate(timeout=30)
    assert p.returncode == 130, err
    mac.assert_unloaded()
    if when == "download":  # what was read stays for the next run
        assert out == "" and next(mac.root.rglob("*.part")).stat().st_size > 0
    else:
        assert fields(out)[1]["stop"] == "interrupted"
    assert mac.run("--remove").returncode == 0


# --- whose process is it ---
@pytest.fixture
def sleeper():
    p = subprocess.Popen(["/bin/sleep", "120"], start_new_session=True)
    yield p
    p.kill()
    p.wait()


def test_only_its_own_processes_get_a_signal(sleeper, monkeypatch) -> None:
    """The server has ended; a child of it may still run in a group of its own."""
    sc = load_script()
    engine = object.__new__(sc.Engine)
    engine.proc = subprocess.Popen(["/usr/bin/true"], start_new_session=True)
    engine.proc.wait()
    pid, start = sleeper.pid, sc.processes()[sleeper.pid][1]
    engine.tree = {pid: start}
    assert engine.left() == ([pid], [pid])
    engine.tree = {pid: "Thu Jan 1 00:00:00 1970"}  # the pid was given to another one
    assert engine.left() == ([], [])
    monkeypatch.setattr(sc, "processes", dict)  # ps fails: it may run, no signal to it
    assert engine.left() == ([pid], [])


@pytest.mark.parametrize("whose", ["ours", "another", "unknown"])
def test_stop_kills_only_what_is_surely_ours(
    sleeper, monkeypatch, tmp_path, capsys, whose: str
) -> None:
    sc = load_script()
    monkeypatch.setattr(sc, "STOP_WAIT_S", 0.3)
    monkeypatch.setattr(sc, "KILL_WAIT_S", 3 if whose == "ours" else 0.5)
    engine = object.__new__(sc.Engine)
    engine.proc = subprocess.Popen(["/usr/bin/true"], start_new_session=True)
    engine.proc.wait()
    engine.run_dir = tmp_path / "run"
    engine.run_dir.mkdir()
    start = sc.processes()[sleeper.pid][1]
    engine.tree = {sleeper.pid: "x" if whose == "another" else start}
    if whose == "unknown":
        monkeypatch.setattr(sc, "processes", dict)
    sc.Engine.active = engine
    # Collects the child as launchd does for an orphan.
    threading.Thread(target=sleeper.wait, daemon=True).start()
    engine.stop()
    assert alive(sleeper.pid) == (whose != "ours")
    # Never "stopped" while something may still run.
    assert engine.run_dir.exists() == sc.Engine.stuck == (whose == "unknown")
    assert ("WARNING" in capsys.readouterr().err) == (whose == "unknown")


def test_tools_do_not_get_the_ctrl_c_of_the_terminal() -> None:
    sc = load_script()
    assert int(sc.run("sh", "-c", "ps -o pgid= -p $$")) != os.getpgrp()


def test_a_server_that_does_not_end_is_a_failure(mac: Mac) -> None:
    """The numbers are fine, but the memory is still in use."""
    mac.engine(stubborn=True, ane=["split"])
    text = mac.script.read_text()
    for name, old, new in (("STOP_WAIT_S", 40, 1), ("KILL_WAIT_S", 10, 0)):
        assert text.count(f"\n{name} = {old}\n") == 1
        text = text.replace(f"\n{name} = {old}\n", f"\n{name} = {new}\n")
    mac.script.write_text(text)
    res = mac.run("--yes", "--only", "glimmer")
    (pid,) = json.loads((mac.state / "pids").read_text())  # the fixture ends it
    assert alive(pid) and res.returncode == 1, res.stderr
    assert fields(res.stdout)[1]["stop"] == "none"
    assert saved_stop(mac, "glimmer") == "none"
    (line,) = stops(res)
    assert line.endswith(f"still runs. Stop it with: kill {pid}")


LEFT = {
    "it runs": "kill {pid}",
    "pid of another": None,
    "ps fails": "ps -p {pid}",
    "no start time": "ps -p {pid}",
}


@pytest.mark.parametrize("case", LEFT)
def test_a_server_an_earlier_run_left(mac: Mac, sleeper, case: str) -> None:
    sc = load_script()
    sc.make_folder(mac.root)
    start = sc.processes()[sleeper.pid][1]
    start = {"pid of another": "Thu Jan 1 00:00:00 1970", "no start time": None}.get(
        case, start
    )
    (mac.root / "run").mkdir()
    (mac.root / "run" / "server.json").write_text(
        json.dumps({"pid": sleeper.pid, "start": start})
    )
    if case == "ps fails":
        (mac.state / "ps_blind").touch()
    for args in (("--dry-run",), ("--remove",)):
        res = mac.run(*args)
        if want := LEFT[case]:
            assert res.returncode == 1 and len(stops(res)) == 1
            assert stops(res)[0].endswith(want.format(pid=sleeper.pid))
        else:
            assert res.returncode == 0, res.stderr
    assert sleeper.poll() is None
    assert mac.root.exists() == (LEFT[case] is not None)


def test_two_at_once(mac: Mac) -> None:
    mac.engine(act={"55K": "hold"})
    p = mac.start("--yes", "--only", "thinkingcap")
    mac.wait_for("holding")
    other = subprocess.run(
        mac.argv("--yes", port=free_port()),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert (
        other.returncode == 1
        and "another speed check is using this folder" in other.stderr
    )
    gone = mac.run("--remove")
    assert gone.returncode == 1 and mac.root.exists()
    (mac.state / "release").touch()
    out, err = p.communicate(timeout=60)
    assert p.returncode == 0, err
    assert len([r for r in fields(out) if "size" in r]) == 3


# --- Neural Engine and table cache ---
NEURAL = {
    "on": ({"ane": ["split"]}, "on:0.56", "no", 1),
    # A new calibration cannot change these two, so they cost no second load.
    "off": ({"ane": ["off"]}, "off", "no", 1),
    "unsupported": ({"ane": ["unsupported"]}, "off:unsupported", "no", 1),
    "refused": ({"ane": ["refused"]}, "refused", "no_help", 2),
    "no gain": ({"ane": ["no_gain"]}, "no_gain", "no_help", 2),
    "unavailable": ({"ane": ["unavailable"]}, "unavailable", "no_help", 2),
    "helped": ({"ane": ["no_gain", "split"]}, "on:0.56", "helped", 2),
    "no such flag": ({"ane": ["no_gain"]}, "no_gain", "no_flag", 1),
    "does not load again": (
        {"ane": ["no_gain"], "fail_loads": [1]},
        *("no_gain", "failed", 3),
    ),
    "ends in the new warm-up": (
        {"ane": ["no_gain"], "act": {"warm-up-1": "die"}, "act_load": 1},
        *("no_gain", "failed", 3),
    ),
    # Set up only after the first long read, or the second.
    "pending, then on": ({"ane": ["pending>split"]}, "on:0.56", "no", 1),
    "pending twice, then on": ({"ane": ["pending>pending>split"]}, "on:0.56", "no", 1),
    "pending, then off": ({"ane": ["pending>no_gain"]}, "no_gain", "no_help", 2),
    "stays pending": ({"ane": ["pending"]}, "pending", "no", 1),
    "helped, after pending": (
        {"ane": ["no_gain", "pending>split"]},
        *("on:0.56", "helped", 2),
    ),
    "on, then off during the reads": (
        {"ane": ["no_gain", "split>split>split>no_gain"]},
        *("no_gain", "no_help", 2),
    ),
    "undecided": ({"ane": ["no_gain", "pending"]}, "pending", "undecided", 2),
}


@pytest.mark.parametrize("case", NEURAL)
def test_neural_engine(mac: Mac, case: str) -> None:
    cfg, neural, again, loads = NEURAL[case]
    mac.engine(**cfg)
    if case == "no such flag":
        mac.set(help="  --port PORT\n")
    row = fields(mac.run("--yes", "--only", "glimmer").stdout)[1]
    assert (row["neural"], row["recalibrated"], row["stop"]) == (neural, again, "none")
    argvs = mac.lines("loads")
    assert len(argvs) == loads
    assert sum("--recalibrate-ane" in a for a in argvs) == (
        0 if again in ("no", "no_flag") else 1
    )
    # The engine decides after one full chunk of 2048 tokens.
    warm = [r["tokens"] for r in mac.lines("requests") if "warm-up" in r["label"]]
    assert min(warm) > 2 * 2048
    # The setup must not land in a timed read.
    timed = [r["ane"] for r in mac.lines("requests") if "warm-up" not in r["label"]]
    assert len(timed) == 6 and ("pending" in timed) == (neural == "pending")


def test_table_cache_failure_keeps_the_series(mac: Mac) -> None:
    mac.engine(fail_loads=[1])
    res = mac.run("--yes", "--only", "thinkingcap")
    assert res.returncode == 0, res.stderr
    rows = fields(res.stdout)
    assert len([r for r in rows if "size" in r]) == 3 and rows[1]["stop"] == "none"
    assert [(r["table_cache"], r["stop"]) for r in rows if "table_cache" in r] == [
        ("off", "the_engine_ended_by_itself"),
        ("on", "none"),
    ]


# --- the remove option ---
def test_remove_deletes_only_its_folder(mac: Mac) -> None:
    before = snapshot(mac.home)
    mac.engine(fail_loads=[0])
    mac.run("--yes", "--only", "thinkingcap", "--keep-log")
    for d in (mac.root, mac.root / "files"):
        (d / ".DS_Store").write_text("Finder")
    foreign = mac.root / "files" / "thinkingcap" / f"{USER}.txt"
    foreign.write_text("keep")
    had = snapshot(mac.home)
    res = mac.run("--remove")
    assert res.returncode == 1 and "1 files in it were not put there" in stops(res)[0]
    assert USER not in res.stderr and snapshot(mac.home) == had
    foreign.unlink()
    # Left from another pinned list: still ours.
    (mac.root / "files/thinkingcap/blobs" / ("a" * 64)).write_text("old")
    (mac.root / "files/thinkingcap/blobs" / ("b" * 64 + ".part")).write_text("old")
    (mac.root / "files/thinkingcap/model/old.gguf").symlink_to("../blobs/" + "a" * 64)
    res = mac.run("--remove")
    assert res.returncode == 0
    assert re.search(
        r"Deleting ~/.cache/qwen4-speed-check: \d+ files, [\d.]+ GiB", res.stderr
    )
    assert not mac.root.exists() and mac.root.parent.exists()
    assert snapshot(mac.home) == before


def test_remove_keeps_the_model_of_an_installed_setup(mac: Mac) -> None:
    mac.engine(fail_loads=[0])
    mac.run("--yes", "--only", "thinkingcap")
    start = mac.home / ".local/bin/qwen4-splash-start"
    text = start.read_text().replace("local-llm-lab/models", ".cache/qwen4-speed-check")
    start.write_text(text)
    before = snapshot(mac.home)
    res = mac.run("--remove")
    assert res.returncode == 1 and "nothing was deleted" in stops(res)[0]
    assert snapshot(mac.home) == before


@pytest.mark.parametrize("what", ["real file", "other link"])
def test_a_folder_with_another_layout(mac: Mac, what: str) -> None:
    sc = load_script()
    sc.make_folder(mac.root)
    path = sc.place(mac.root, sc.files_of(["thinkingcap"])[0])
    path.parent.mkdir(parents=True)
    outside = mac.home / "mine.gguf"
    outside.write_text("keep")
    if what == "real file":
        path.write_text("made by an older version")
    else:
        path.symlink_to(outside)
    res = mac.run("--yes", "--only", "thinkingcap")
    assert res.returncode == 1 and len(stops(res)) == 1
    assert stops(res)[0].endswith("Delete the folder with --remove first.")
    assert not mac.lines("curl")
    assert mac.run("--remove").returncode == 0
    assert not mac.root.exists() and outside.read_text() == "keep"


def test_an_interrupt_leaves_no_folder_without_a_marker(tmp_path, monkeypatch) -> None:
    sc = load_script()
    write = Path.write_text

    def interrupted_write(path: Path, text: str) -> int:
        sc.SIGNALS.on()
        return write(path, text)

    monkeypatch.setattr(Path, "write_text", interrupted_write)
    with pytest.raises(sc.Interrupted):
        sc.make_folder(tmp_path / "x")
    assert sc.is_ours(tmp_path / "x")


def test_shown_hides_the_home_folder_behind_a_link(tmp_path, monkeypatch) -> None:
    sc = load_script()
    real = tmp_path / USER
    real.mkdir()
    (tmp_path / "link").symlink_to(real)
    monkeypatch.setenv("HOME", str(real))
    assert sc.shown(tmp_path / "link" / "a" / "b") == "~/a/b"
    monkeypatch.setenv("HOME", str(tmp_path / "link"))
    assert sc.shown(real / "a") == "~/a"


@pytest.mark.parametrize(
    "case", ["other folder", "extra file", "link", "missing", "home"]
)
def test_remove_refuses_other_paths(mac: Mac, case: str) -> None:
    sc = load_script()
    target = mac.home / "folder"
    if case in ("other folder", "extra file", "link"):
        target.mkdir()
        (target / "mine.txt").write_text("keep")
    if case == "extra file":
        (target / sc.MARKER).write_text(sc.MARKER_TEXT)
    if case == "link":
        (target / "mine.txt").unlink()
        (target / sc.MARKER).write_text(sc.MARKER_TEXT)
        (mac.home / "link").symlink_to(target)
        target = mac.home / "link"
    if case == "home":
        target = mac.home
    before = snapshot(mac.home)
    res = mac.run("--remove", "--dir", str(target))
    assert res.returncode == 1 and "nothing was deleted" in stops(res)[0]
    assert snapshot(mac.home) == before
