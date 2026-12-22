"""omp-qwen4 must never hang silently and never fall through to a cloud model.

The generated launcher, extension and overlay run as installed, against a stub
`omp` (a Node or Bun script with omp's own rules for request slots, stdin and
model choice) and a stub model server on loopback. To run the same end-to-end
tests against a real omp, put the PATH that finds omp and bun in
QWEN4_TEST_OMP_PATH.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import IO

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_setup_qwen4_local import (  # noqa: E402
    _make_fake_env,
    _patched_script,
    _run,
    _write_exe,
)
from test_setup_qwen4_work_laptop import _place_weights  # noqa: E402

REAL_OMP_PATH = os.environ.get("QWEN4_TEST_OMP_PATH", "")
JS = shutil.which("node") or shutil.which("bun")
HANG_S = 20

MODEL = "splash/local/qwen4-35b-a3b"

# omp's request-slot gate: a request of a provider with a limit waits for a
# slot. omp's own call goes through it, and so does pi-ai's streamSimple, which
# the extension of earlier versions called from inside omp's call.
FAKE_PI_AI = """
const running = {};
const waiting = [];
export async function gate(model, options, run) {
  const limit = options.maxInFlightRequests?.[model.provider];
  if (limit === undefined) return run();
  while ((running[model.provider] ?? 0) >= limit) await new Promise(r => waiting.push(r));
  running[model.provider] = (running[model.provider] ?? 0) + 1;
  // omp works between its two slots, so other requests take theirs meanwhile.
  try { await new Promise(r => setTimeout(r, 20)); return await run(); }
  finally { running[model.provider]--; waiting.splice(0).forEach(r => r()); }
}
export function streamSimple(model, context, options) {
  return gate(model, options, async () => {
    const compat = model.compat ?? {};
    let body = { model: model.id, messages: context.messages, max_tokens: model.maxTokens, ...compat.extraBody };
    if (compat.thinkingFormat === "openai") body.reasoning_effort = options.reasoning ?? "none";
    else body.enable_thinking = options.reasoning !== undefined;
    body = options.onPayload?.(body) ?? body;
    const headers = { "Content-Type": "application/json", ...options.headers };
    if (compat.sessionHeader) headers[compat.sessionHeader] = options.sessionId;
    const res = await fetch(`${model.baseUrl}/chat/completions`, { method: "POST", headers, body: JSON.stringify(body) });
    return res.text();
  });
}
"""

STUB_OMP = """
import fs from "node:fs";
import { pathToFileURL } from "node:url";
import { gate, streamSimple } from "@oh-my-pi/pi-ai";
const args = process.argv.slice(2);
const last = f => (args.lastIndexOf(f) < 0 ? undefined : args[args.lastIndexOf(f) + 1]);
const providers = {};
if (last("--extension")) try {
  const ext = await import(pathToFileURL(last("--extension")).href);
  ext.default({ registerProvider: (name, config) => { providers[name] = config; } });
} catch (e) { console.error(`Failed to load extension: ${e.message}`); }
const models = Object.entries(providers).flatMap(([provider, p]) => p.models.map(m => ({ ...m, provider, api: p.api, baseUrl: p.baseUrl })));
if (args[0] === "models") {
  console.log(JSON.stringify({ models: models.map(m => ({ provider: m.provider, id: m.id })) }));
  process.exit(0);
}
let piped = "";
if (!process.stdin.isTTY) for await (const chunk of process.stdin) piped += chunk;
const overlay = fs.readFileSync(last("--config"), "utf8");
const ref = last("--model") ?? /\\n  default: (.*):\\w+\\n/.exec(overlay)[1];
const m = models.find(x => `${x.provider}/${x.id}` === ref);
if (!m) {
  if (last("--model")) { console.error(`Model "${ref}" not found`); process.exit(1); }
  console.log("CLOUD FALLTHROUGH");
  process.exit(0);
}
console.error("Working...");
// omp's own config first, then the overlay, which wins.
const limits = {};
for (const text of [`${process.env.HOME}/.omp/agent/config.yml`].filter(fs.existsSync).map(f => fs.readFileSync(f, "utf8")).concat(overlay)) {
  const found = /maxInFlightRequests:\\n    (\\w+): (\\d+)/.exec(text);
  if (found) limits[found[1]] = Number(found[2]);
}
const level = last("--thinking");
const options = { maxInFlightRequests: limits, sessionId: "s-1", headers: {}, reasoning: level === "off" ? undefined : level };
const context = { messages: [{ role: "user", content: piped + (last("-p") ?? "") }] };
const own = providers[m.provider].streamSimple;
const turn = () => (own ? gate(m, options, () => own(m, context, options)) : streamSimple(m, context, options));
const keepAlive = setInterval(() => {}, 1000);
await Promise.all(Array.from({ length: Number(process.env.STUB_TURNS ?? 1) }, turn));
clearInterval(keepAlive);
console.log("ok");
"""


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 64  # the default of 5 resets parallel connections
    posts: list[tuple[dict[str, str], dict]]


class _Handler(BaseHTTPRequestHandler):
    server: _Server

    def log_message(self, *args: object) -> None:
        pass

    def do_GET(self) -> None:
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.posts.append(
            ({k.lower(): v for k, v in self.headers.items()}, body)
        )
        time.sleep(0.2)  # parallel requests overlap
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for delta, finish in (({"role": "assistant", "content": "ok"}, None), ({}, "stop")):
            chunk = {
                "id": "c1",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "local/qwen4-35b-a3b",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")


@pytest.fixture
def server():
    srv = _Server(("127.0.0.1", 0), _Handler)
    srv.posts = []
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


@pytest.fixture(params=["stub", "real"] if REAL_OMP_PATH else ["stub"])
def omp(request: pytest.FixtureRequest) -> str:
    if request.param == "stub" and JS is None:
        pytest.skip("the stub omp needs node or bun")
    return request.param


def _install(
    tmp_path: Path, profile: str, omp: str, *args: str
) -> tuple[dict[str, str], Path]:
    """Run the installer in a throwaway HOME; return the launcher's env and path."""
    env, home, _ = _make_fake_env(tmp_path, ram_gib=48, has_splash=True)
    res = _run(["--profile", profile, "--skip-download", *args], env)
    assert res.returncode == 0, res.stderr
    fake_bin = tmp_path / "fakebin"
    (fake_bin / "curl").unlink()  # the launcher uses the system curl
    if omp == "real":
        env["PATH"] = f"{REAL_OMP_PATH}:/usr/bin:/bin"
    elif omp == "stub":
        # The stub and the extension share one fake pi-ai, so one gate, as in omp.
        ext_dir = home / ".config" / "qwen4-splash" / "omp"
        pkg = fake_bin / "node_modules" / "@oh-my-pi" / "pi-ai"
        pkg.mkdir(parents=True)
        (pkg / "package.json").write_text('{"type":"module","main":"index.js"}')
        (pkg / "index.js").write_text(FAKE_PI_AI)
        (ext_dir / "node_modules").symlink_to(fake_bin / "node_modules")
        (ext_dir / "package.json").write_text('{"type":"module"}')
        (fake_bin / "omp.mjs").write_text(STUB_OMP)
        _write_exe(
            fake_bin / "omp",
            f'#!/usr/bin/env bash\nexec "{JS}" "{fake_bin}/omp.mjs" "$@"\n',
        )
    env["TERM"] = "dumb"
    return env, home / ".local" / "bin" / "omp-qwen4"


def _launch(
    launcher: Path, env: dict[str, str], *args: str, stdin: object = subprocess.DEVNULL
) -> tuple[int | str, str, str]:
    """Run the launcher in its own group; "HANG" if it is not done in time."""
    p = subprocess.Popen(
        [str(launcher), *args],
        env=env,
        cwd=launcher.parent,
        stdin=stdin,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    held, p.stdin = p.stdin, None  # communicate() would close an open pipe
    try:
        out, err = p.communicate(timeout=HANG_S)
        return p.returncode, out, err
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        out, err = p.communicate()
        return "HANG", out, err
    finally:
        if held is not None:
            held.close()


# For a one-line omp: answer the launcher's model check.
LISTS_MODEL = """if [[ "$1" == models ]]; then echo '{"id":"local/qwen4-35b-a3b"}'; exit 0; fi
"""


def _finished_pipe(text: str) -> IO[str]:
    """The read end of a pipe whose writer is done, as in `echo text | omp-qwen4`."""
    r, w = os.pipe()
    os.write(w, text.encode())
    os.close(w)
    return os.fdopen(r)


def _overlay(launcher: Path) -> Path:
    return launcher.parents[2] / ".config" / "qwen4-splash" / "omp" / "local.yml"


def _url(server: _Server) -> dict[str, str]:
    return {"SPLASH_URL": f"http://127.0.0.1:{server.server_address[1]}"}


@pytest.mark.parametrize("profile", ["36gb", "36gb-tight", "48gb"])
def test_one_prompt_is_answered(
    tmp_path: Path, server: _Server, omp: str, profile: str
) -> None:
    """Broke on 36gb: a limit of 1, and each request asked for two slots."""
    env, launcher = _install(tmp_path, profile, omp)
    rc, out, err = _launch(launcher, {**env, **_url(server)}, "-p", "Reply with ok")
    assert (rc, out.strip()) == (0, "ok"), err
    assert len(server.posts) == 1
    headers, body = server.posts[0]
    assert body["model"] == "local/qwen4-35b-a3b"
    assert body["preserve_thinking"] is True
    assert body["max_tokens"] == (65536 if profile == "48gb" else 32768)
    assert headers["session_id"]


@pytest.mark.parametrize("profile", ["36gb", "36gb-tight", "48gb"])
def test_limit_in_the_users_own_omp_config_does_not_block(
    tmp_path: Path, server: _Server, omp: str, profile: str
) -> None:
    env, launcher = _install(tmp_path, profile, omp)
    own = launcher.parents[2] / ".omp" / "agent" / "config.yml"
    own.parent.mkdir(parents=True)
    own.write_text("providers:\n  maxInFlightRequests:\n    splash: 1\n")
    rc, _, err = _launch(launcher, {**env, **_url(server)}, "-p", "hi")
    assert rc == 0, err
    assert len(server.posts) == 1


def test_limit_of_one_in_a_profile_json_does_not_block(
    tmp_path: Path, server: _Server, omp: str
) -> None:
    pj = tmp_path / "profile.json"
    pj.write_text(json.dumps({"omp": {"maxInFlightRequests": 1}}))
    env, launcher = _install(tmp_path, "36gb-tight", omp, "--profile-json", str(pj))
    assert "maxInFlightRequests" not in _overlay(launcher).read_text()
    rc, _, err = _launch(launcher, {**env, **_url(server)}, "-p", "hi")
    assert rc == 0, err


@pytest.mark.skipif(JS is None, reason="the stub omp needs node or bun")
@pytest.mark.parametrize("profile", ["36gb", "36gb-tight", "48gb"])
def test_parallel_requests_above_the_old_limit_all_finish(
    tmp_path: Path, server: _Server, profile: str
) -> None:
    """The old limits were 1 and 4; 4 also blocked once 4 requests overlapped."""
    env, launcher = _install(tmp_path, profile, "stub")
    rc, _, err = _launch(
        launcher, {**env, **_url(server), "STUB_TURNS": "9"}, "-p", "hi"
    )
    assert rc == 0, err
    assert len(server.posts) == 9


def test_open_stdin_pipe_does_not_block(
    tmp_path: Path, server: _Server, omp: str
) -> None:
    env, launcher = _install(tmp_path, "36gb", omp)
    rc, out, err = _launch(
        launcher, {**env, **_url(server)}, "-p", "hi", stdin=subprocess.PIPE
    )
    assert (rc, out.strip()) == (0, "ok"), err
    assert "ignores piped input" in err
    assert "QWEN4_STDIN=1" in err


def test_piped_prompt_is_sent_on_request(
    tmp_path: Path, server: _Server, omp: str
) -> None:
    env, launcher = _install(tmp_path, "36gb", omp)
    env.update(_url(server), QWEN4_STDIN="1")
    with _finished_pipe("CANARY-PIPED") as stdin:
        rc, _, err = _launch(launcher, env, "-p", "hi", stdin=stdin)
    assert rc == 0, err
    assert "CANARY-PIPED" in json.dumps(server.posts[0][1])


def test_prompt_from_a_file_is_sent(
    tmp_path: Path, server: _Server, omp: str
) -> None:
    env, launcher = _install(tmp_path, "36gb", omp)
    text = tmp_path / "prompt.txt"
    text.write_text("CANARY-FILE\n")
    with text.open() as stdin:
        rc, _, err = _launch(launcher, {**env, **_url(server)}, "-p", stdin=stdin)
    assert rc == 0, err
    assert "ignores piped input" not in err
    assert "CANARY-FILE" in json.dumps(server.posts[0][1])


@pytest.mark.parametrize(
    ("args", "kept"),
    [
        (["--mode", "rpc"], True),
        (["--mode=rpc-ui"], True),
        (["--mode", "acp"], True),
        (["acp"], True),
        (["--mode", "json", "hi"], False),
        (["-p", "explain --mode=rpc"], False),
        ([], False),
    ],
)
def test_only_protocol_modes_keep_stdin(
    tmp_path: Path, server: _Server, args: list[str], kept: bool
) -> None:
    env, launcher = _install(tmp_path, "36gb", "none")
    _write_exe(tmp_path / "fakebin" / "omp", f"#!/usr/bin/env bash\n{LISTS_MODEL}cat\n")
    with _finished_pipe("FRAME") as stdin:
        rc, out, _ = _launch(launcher, {**env, **_url(server)}, *args, stdin=stdin)
    assert (rc, out) == (0, "FRAME" if kept else "")


def test_no_server_is_an_error_at_once(tmp_path: Path, omp: str) -> None:
    env, launcher = _install(tmp_path, "36gb", omp)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{s.getsockname()[1]}"
    t0 = time.monotonic()  # the port is closed again: connections are refused
    rc, out, err = _launch(launcher, {**env, "SPLASH_URL": url}, "-p", "hi")
    assert rc == 1, err
    assert time.monotonic() - t0 < 10
    assert f"No model server answers at {url}" in err
    assert "qwen4-splash-start" in err
    assert "Working..." not in err
    assert out == ""


@pytest.mark.parametrize(
    "url", ["http://example.invalid", "http://127.0.0.1:1@example.invalid", "https://x"]
)
def test_other_hosts_are_refused(tmp_path: Path, url: str) -> None:
    env, launcher = _install(tmp_path, "36gb", "none")
    _write_exe(tmp_path / "fakebin" / "omp", "#!/usr/bin/env bash\necho RAN\n")
    rc, out, err = _launch(launcher, {**env, "SPLASH_URL": url}, "-p", "hi")
    assert (rc, out) == (1, "")
    assert "SPLASH_URL must be http://127.0.0.1:<port>" in err


def test_extension_that_does_not_load_never_reaches_a_cloud_model(
    tmp_path: Path, server: _Server, omp: str
) -> None:
    """The proxy is a closed port, so a real omp cannot send anything either."""
    env, launcher = _install(tmp_path, "36gb", omp)
    _overlay(launcher).with_name("local-splash.ts").write_text(
        'throw new Error("BROKEN");\n'
    )
    env.update(
        _url(server),
        OPENAI_API_KEY="not-a-key",
        HTTPS_PROXY="http://127.0.0.1:9",
        HTTP_PROXY="http://127.0.0.1:9",
    )
    rc, out, err = _launch(launcher, env, "-p", "hi")
    assert rc == 1, out + err
    assert "[ERROR] omp cannot use the local model: Failed to load" in err
    assert "--update-profile" in err
    assert "openai" not in (out + err).lower()
    assert "CLOUD" not in out


@pytest.mark.parametrize(
    "args",
    [
        ["--model", "openai/gpt-x"],
        ["--model=openai/gpt-x"],
        ["-m", "opus"],
        ["-p", "hi", "--smol", "openai/gpt-x"],
        ["--models", f"{MODEL},openai/gpt-x"],
        ["--model", "local/splash_35b"],
        ["--provider", "openai"],
    ],
)
def test_other_models_are_refused(tmp_path: Path, args: list[str]) -> None:
    env, launcher = _install(tmp_path, "36gb", "none")
    _write_exe(tmp_path / "fakebin" / "omp", "#!/usr/bin/env bash\necho RAN\n")
    rc, out, err = _launch(launcher, env, *args)
    assert (rc, out) == (2, "")
    assert f"uses only {MODEL}, not" in err
    assert "plain omp" in err


@pytest.mark.parametrize(
    ("profile", "context"), [("36gb", 262144), ("36gb-tight", 262144), ("48gb", 524288)]
)
def test_silent_server_ends_with_an_error(
    tmp_path: Path, server: _Server, profile: str, context: int
) -> None:
    env, launcher = _install(tmp_path, profile, "none")
    yml = _overlay(launcher).read_text()
    assert re.search(r"^retry:\n  maxRetries: 1\n  modelFallback: false$", yml, re.M)
    # Reading a full context at 700 tok/s must fit, with room.
    limit = int(re.search(r"streamFirstEventTimeoutSeconds: (\d+)", yml).group(1))
    assert context / 700 * 1.15 < limit <= 900
    _write_exe(tmp_path / "fakebin" / "omp", f"#!/usr/bin/env bash\n{LISTS_MODEL}")
    _, _, err = _launch(launcher, {**env, **_url(server)}, "-p", "hi")
    assert f"sends nothing for {limit} s" in err
    assert "splash.log" in err and "~/.omp/logs" in err
    # omp accepts only xhigh or max here and warns about anything else.
    assert "autoThinkingMaxEffort" not in yml


def _with_old_limit(yml: Path) -> str:
    """The generated overlay as an earlier version wrote it, with the limit."""
    new = yml.read_text()
    line = "  streamIdleTimeoutSeconds: 180\n"
    assert line in new
    old = new.replace(line, f"{line}  maxInFlightRequests:\n    local: 1\n")
    old = old.replace(MODEL, "local/splash_35b")
    yml.write_text(old)
    return old


@pytest.mark.parametrize("update", [False, True], ids=["re-run", "update-profile"])
def test_setup_replaces_our_old_overlay(tmp_path: Path, update: bool) -> None:
    env, home, _ = _make_fake_env(tmp_path, ram_gib=36, has_splash=True)
    _place_weights(home)
    script = _patched_script(tmp_path)
    first = ["--profile", "36gb", "--skip-download"]
    assert _run(first, env, script=script).returncode == 0
    yml = _overlay(home / ".local" / "bin" / "omp-qwen4")
    new = yml.read_text()
    old = _with_old_limit(yml)
    ext = yml.with_name("local-splash.ts")
    new_ext = ext.read_text()
    old_ext = new_ext.replace('registerProvider("splash"', 'registerProvider("local"')
    ext.write_text(old_ext)
    res = _run(["--update-profile"] if update else first, env, script=script)
    assert res.returncode == 0, res.stderr
    assert (yml.read_text(), ext.read_text()) == (new, new_ext)
    backups = home / ".local" / "state" / "qwen4-splash" / "backups"
    assert [b.read_text() for b in backups.glob("local.yml.bak.*")] == [old]
    assert [b.read_text() for b in backups.glob("local-splash.ts.bak.*")] == [old_ext]
    summary = res.stdout.split("Replaced (old copies are in", 1)[1]
    assert f"{yml}: the old request limit" in summary
    assert f"{ext}: the old extension" in summary


@pytest.mark.parametrize("update", [False, True], ids=["re-run", "update-profile"])
def test_setup_prints_the_fix_for_an_edited_overlay(
    tmp_path: Path, update: bool
) -> None:
    env, home, _ = _make_fake_env(tmp_path, ram_gib=36, has_splash=True)
    _place_weights(home)
    script = _patched_script(tmp_path)
    first = ["--profile", "36gb", "--skip-download"]
    assert _run(first, env, script=script).returncode == 0
    yml = _overlay(home / ".local" / "bin" / "omp-qwen4")
    new = yml.read_text().replace("Generated by setup-qwen4-local.sh", "Mine")
    yml.write_text(new)
    old = _with_old_limit(yml)
    res = _run(["--update-profile"] if update else first, env, script=script)
    assert res.returncode == 0, res.stderr
    assert yml.read_text() == old
    # Until then the launcher stops instead of starting with half of each version.
    rc, _, err = _launch(home / ".local" / "bin" / "omp-qwen4", env, "-p", "hi")
    assert rc == 1
    assert "still names the old model local/splash_35b" in err
    fix = [x for x in res.stderr.splitlines() if x.startswith("  sed -i.bak ")]
    assert len(fix) == 1, res.stderr
    subprocess.run(["/bin/bash", "-c", fix[0]], check=True, timeout=10)
    assert yml.read_text() == new
    assert Path(f"{yml}.bak").read_text() == old


def test_no_sed_line_for_a_limit_in_another_shape(tmp_path: Path) -> None:
    env, home, _ = _make_fake_env(tmp_path, ram_gib=36, has_splash=True)
    yml = _overlay(home / ".local" / "bin" / "omp-qwen4")
    yml.parent.mkdir(parents=True)
    mine = "providers:\n  maxInFlightRequests: {local: 1}\nother: true\n"
    yml.write_text(mine)
    res = _run(["--profile", "36gb", "--skip-download"], env)
    assert res.returncode == 0, res.stderr
    assert yml.read_text() == mine
    assert "/d'" not in res.stderr
    assert "Remove its maxInFlightRequests entry" in res.stderr


def test_model_check_that_never_ends_is_stopped(
    tmp_path: Path, server: _Server
) -> None:
    """An extension whose load never ends hung omp without a word."""
    env, launcher = _install(tmp_path, "36gb", "none")
    launcher.write_text(launcher.read_text().replace("CHECK_S=30", "CHECK_S=1"))
    pid = tmp_path / "pid"
    _write_exe(
        tmp_path / "fakebin" / "omp",
        f'#!/usr/bin/env bash\necho $$ > "{pid}"\nexec sleep 300\n',
    )
    rc, out, err = _launch(launcher, {**env, **_url(server)}, "-p", "hi")
    assert (rc, out) == (1, "")
    assert "omp did not list its models within 1 s" in err
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid.read_text()), 0)


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_stop_during_the_model_check_leaves_nothing(
    tmp_path: Path, server: _Server, sig: signal.Signals
) -> None:
    env, launcher = _install(tmp_path, "36gb", "none")
    env["TMPDIR"] = str(tmp_path / "tmp")
    (tmp_path / "tmp").mkdir()
    pid = tmp_path / "pid"
    _write_exe(
        tmp_path / "fakebin" / "omp",
        f'#!/usr/bin/env bash\necho $$ > "{pid}.new"\nmv "{pid}.new" "{pid}"\nexec sleep 300\n',
    )
    p = subprocess.Popen(
        [str(launcher), "-p", "hi"],
        env={**env, **_url(server)},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        # A test run started with & ignores SIGINT, and children inherit that.
        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL),
    )
    try:
        end = time.monotonic() + HANG_S
        while not pid.exists():
            assert time.monotonic() < end
            time.sleep(0.05)
        os.kill(p.pid, sig)
        assert p.wait(HANG_S) == 128 + sig
        with pytest.raises(ProcessLookupError):
            os.kill(int(pid.read_text()), 0)
        assert not list((tmp_path / "tmp").iterdir())
    finally:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()


@pytest.mark.parametrize(
    ("args", "seen"),
    [
        (["models"], ["models", "--extension"]),
        (["fix the config"], ["launch", "--thinking"]),
        (["-p", "config"], ["launch", "--thinking"]),
        (["launch", "hi"], ["launch", "--thinking"]),
        (["acp"], ["acp", "--thinking"]),
        (["--version"], ["--version"]),
    ],
)
def test_no_command_runs_without_the_local_model(
    tmp_path: Path, server: _Server, args: list[str], seen: list[str]
) -> None:
    """omp ignores flags before `commit` and others: they used your own model."""
    env, launcher = _install(tmp_path, "36gb", "none")
    log = tmp_path / "args"
    _write_exe(
        tmp_path / "fakebin" / "omp",
        f'#!/usr/bin/env bash\nprintf \'%s\\n\' "$@" > "{log}"\n{LISTS_MODEL}',
    )
    rc, _, err = _launch(launcher, {**env, **_url(server)}, *args)
    assert rc == 0, err
    got = log.read_text().splitlines()
    assert got[: len(seen)] == seen
    if args != ["--version"]:
        assert got[got.index("--extension") + 1].endswith("/omp/local-splash.ts")
    if seen[0] in ("launch", "acp"):
        assert got[got.index("--model") + 1] == MODEL


@pytest.mark.parametrize("command", ["config", "update", "commit", "session", "q"])
def test_other_omp_commands_are_refused(tmp_path: Path, command: str) -> None:
    """They must not run with the user's own model, nor become a prompt."""
    env, launcher = _install(tmp_path, "36gb", "none")
    _write_exe(tmp_path / "fakebin" / "omp", "#!/usr/bin/env bash\necho RAN\n")
    rc, out, err = _launch(launcher, env, command, "list")
    assert (rc, out) == (2, "")
    assert f'"{command}" is an omp command: run plain omp for that' in err
