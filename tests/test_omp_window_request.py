"""The omp window sends the model the same request as "omp-qwen4 -p", but for what omp has no setting for.

This needs a real omp: put the PATH that finds omp and bun in QWEN4_TEST_OMP_PATH. The installed
omp-qwen4 runs in a terminal of its own and as "-p", with the same files, the same three messages and
a stand-in model server on loopback. The second answer reports a full conversation, so omp shrinks
it before the third message. QWEN4_TEST_WINDOW_OUT names a folder for the recorded requests.
"""

from __future__ import annotations

import difflib
import fcntl
import hashlib
import json
import os
import pty
import re
import select
import signal
import struct
import subprocess
import sys
import termios
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_candidate_setup import Laptop, both, laptop  # noqa: E402, F401

REAL_OMP_PATH = os.environ.get("QWEN4_TEST_OMP_PATH", "")
pytestmark = pytest.mark.skipif(not REAL_OMP_PATH, reason="needs QWEN4_TEST_OMP_PATH")

MESSAGES = ["first question", "second question", "third question"]
STEPS = ["first", "second", "after a shrink"]
LIMIT_S = 120
# It only notes what omp does, so the test knows when the window is ready for the next message.
WATCH = """import { appendFileSync } from "node:fs";
export default function watch(omp) {
	for (const name of ["session_start", "agent_end", "session_compact"])
		omp.on(name, () => appendFileSync(process.env.WATCH_LOG, `${name}\\n`));
}
"""


class Model(ThreadingHTTPServer):
    """Answers every request with text and keeps the request bodies."""

    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), Answer)
        self.bodies: list[dict] = []
        threading.Thread(target=self.serve_forever, daemon=True).start()


class Answer(BaseHTTPRequestHandler):
    server: Model

    def log_message(self, *args: object) -> None:
        pass

    def do_GET(self) -> None:
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.bodies.append(body)
        full = asked(body) == MESSAGES[1]
        # omp keeps the newest 20,000 tokens, so there must be more to shorten.
        # Not the same words again and again: omp would cut that off as a loop.
        text = " ".join(hashlib.sha256(b"%d" % n).hexdigest() for n in range(1500)) if full else "ok"
        used = 200_000 if full else 5_000
        usage = {"prompt_tokens": used, "completion_tokens": 9, "total_tokens": used + 9}
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for choices, more in (
            ([{"index": 0, "delta": {"role": "assistant", "content": text}}], {}),
            ([{"index": 0, "delta": {}, "finish_reason": "stop"}], {}),
            ([], {"usage": usage}),
        ):
            chunk = {"id": "c", "object": "chat.completion.chunk", "created": 1}
            chunk.update(model=body["model"], choices=choices, **more)
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")


def text_of(message: dict) -> str:
    content = message.get("content") or ""
    if isinstance(content, str):
        return content
    return "\n".join(part.get("text", "") for part in content)


def asked(body: dict) -> str:
    """The message of ours that this request ends with, if it does."""
    last = body["messages"][-1]
    end = text_of(last).rstrip() if last["role"] == "user" else ""
    return next((m for m in MESSAGES if end.endswith(m)), "")


def wait_for(ready: Callable[[], bool], what: str, screen: bytearray) -> None:
    end = time.monotonic() + LIMIT_S
    while not ready():
        assert time.monotonic() < end, f"no {what}: {bytes(screen[-3000:])!r}"
        time.sleep(0.1)


def in_print_mode(launcher: Path, env: dict[str, str], cwd: Path) -> None:
    """As the setup was tested."""
    args = ["-p", "--mode", "json", "--auto-approve", *MESSAGES]
    cmd = [str(launcher), "--extension", env["WATCH_TS"], *args]
    res = subprocess.run(
        cmd, env=env, cwd=cwd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=LIMIT_S
    )
    assert res.returncode == 0, res.stderr


def in_the_window(launcher: Path, env: dict[str, str], cwd: Path) -> None:
    """As a person does it: start it with no arguments and type."""
    log = Path(env["WATCH_LOG"])
    seen = lambda name: log.read_text().split().count(name)  # noqa: E731
    screen = bytearray()
    main, side = pty.openpty()
    fcntl.ioctl(side, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 120, 0, 0))
    job = subprocess.Popen(
        [str(launcher), "--extension", env["WATCH_TS"]],
        # A shell setting that wins over local.yml in omp; the launcher has to stop it.
        env={**env, "PI_INTENT_TRACING": "1"},
        cwd=cwd,
        stdin=side,
        stdout=side,
        stderr=side,
        start_new_session=True,
        preexec_fn=lambda: fcntl.ioctl(0, termios.TIOCSCTTY, 0),
    )
    os.close(side)

    def drain() -> None:
        while True:
            try:
                if select.select([main], [], [], 1)[0]:
                    screen.extend(os.read(main, 65536))
            except (OSError, ValueError):
                return

    threading.Thread(target=drain, daemon=True).start()
    try:
        # The launcher's own check starts omp too, but without the extension.
        wait_for(lambda: seen("session_start") == 1, "window", screen)
        for n, message in enumerate(MESSAGES, 1):
            time.sleep(1)  # the prompt line takes keys again
            os.write(main, message.encode())
            time.sleep(0.3)  # not one paste with the Enter key
            os.write(main, b"\r")
            wait_for(lambda n=n: seen("agent_end") >= n, f"answer {n}", screen)
            if n == 2:
                wait_for(lambda: seen("session_compact") == 1, "shrink", screen)
    finally:
        if job.poll() is None:
            os.killpg(job.pid, signal.SIGKILL)
        job.wait()
        os.close(main)


def requests_of(
    run: Callable[..., None], laptop: Laptop, tmp: Path, name: str  # noqa: F811
) -> tuple[list[dict], list[dict]]:
    """The three requests to compare, and all of them."""
    server = Model()
    log, watch = tmp / f"{name}.log", tmp / "watch.ts"
    log.write_text("")
    watch.write_text(WATCH)
    work = tmp / "project"
    work.mkdir(exist_ok=True)
    env = {
        "HOME": str(laptop.home),
        "PATH": f"{REAL_OMP_PATH}:/usr/bin:/bin",
        "TMPDIR": str(tmp),
        "TERM": "xterm-256color",
        "LANG": "en_US.UTF-8",
        "SPLASH_URL": f"http://127.0.0.1:{server.server_address[1]}",
        "WATCH_LOG": str(log),
        "WATCH_TS": str(watch),
    }
    try:
        run(laptop.home / ".local/bin/omp-qwen4", env, work)
    finally:
        server.shutdown()
        server.server_close()
        if out := os.environ.get("QWEN4_TEST_WINDOW_OUT"):
            (Path(out) / f"{name}.json").write_text(json.dumps(server.bodies, indent=1))
    ours = [b for b in server.bodies if asked(b)]
    assert [asked(b) for b in ours] == MESSAGES, name
    return ours, server.bodies


# What omp 19.8.9 changes in the window and has no setting for, by the start of each line. "system" is
# the system prompt, the other names are tools.
KNOWN = {
    "system": [
        "- Final chat MAY use LaTeX",
        # Blocks.
        "- Structure: multi-part answer?",
        *("  - `note`", "  - `details`", "  - `tabs`", "  - `columns`", "  - `cards`", "  - `steps`"),
        *("  - `stats`", "  - `tree`", "- Code references as", "- Subagent or background job in prose:"),
        # Only the window can change omp's own settings, after a question.
        "- cfg://: omp settings",
        # With the ask tool omp says "ask before", without it "never".
        *("- Ask before destructive commands", "- NEVER run destructive git commands"),
    ],
    "bash": ["- `o2ctl services"],
    # The window ends its turn where "omp -p" has to wait for a background job.
    "wait": [
        *("- A wait returned with nothing new", "Need a shell child's result"),
        *("- Nothing left but an expected result", "Results and messages auto-deliver"),
    ],
}


def unexpected(where: str, tested: str, ours: str) -> list[str]:
    """The lines that differ and are not known, apart from ask in a list of tool names."""
    ours = re.sub(r"(?<=, )ask, (?=\w+, )", "", ours)
    lines = difflib.ndiff(tested.split("\n"), ours.split("\n"))
    known = tuple(KNOWN.get(where, ["(none)"]))
    return [x for x in lines if x[0] in "+-" and x[2:].strip() and not x[2:].startswith(known)]


def test_window_and_print_mode_send_the_same(laptop: Laptop, tmp_path: Path) -> None:  # noqa: F811
    assert laptop.sh("--profile", "glimmer").returncode == 0
    window, every = requests_of(in_the_window, laptop, tmp_path, "window")
    printed, every_printed = requests_of(in_print_mode, laptop, tmp_path, "print")
    # No title request or other extra one.
    assert len(every) == len(every_printed)
    # The third request has the summary in place of the first answer.
    assert "<summary>" in text_of(window[2]["messages"][1])
    for step, ours, tested in zip(STEPS, window, printed):
        rest = [
            {k: v for k, v in b.items() if k not in ("messages", "tools")}
            for b in (ours, tested)
        ]
        assert rest[0] == rest[1], step
        assert ours["messages"][1:] == tested["messages"][1:], step
        system = [text_of(b["messages"][0]) for b in (tested, ours)]
        assert unexpected("system", *system) == [], step

        tools = [{t["function"]["name"]: t["function"] for t in b["tools"]} for b in (tested, ours)]
        assert tools[1].pop("ask"), step
        assert list(tools[0]) == list(tools[1]), step
        for name in tools[0]:
            texts = [t[name].pop("description") for t in tools]
            assert unexpected(name, *texts) == [], (step, name)
        assert tools[0] == tools[1], step
