"""omp-qwen4 must never hang silently and never fall through to a cloud model.

The generated launcher, extension and overlay run as installed, against a stub
`omp` (a Node or Bun script with omp's own rules for request slots, stdin and
model choice) and a stub model server on loopback. To run the same end-to-end
tests against a real omp, put the PATH that finds omp and bun in
QWEN4_TEST_OMP_PATH.
"""

from __future__ import annotations

import base64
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
DOT_PNG = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)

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
const hooks = {};
const fire = async (name, event = {}) => { for (const run of hooks[name] ?? []) await run(event, { model: m, modelRegistry, mode: last("--mode") ?? "print" }); };
if (last("--extension")) try {
  const ext = await import(pathToFileURL(last("--extension")).href);
  ext.default({ on: (name, run) => (hooks[name] ??= []).push(run), registerProvider: (name, config) => { providers[name] = config; } });
} catch (e) { console.error(`Failed to load extension: ${e.message}`); }
const models = Object.entries(providers).flatMap(([provider, p]) => p.models.map(m => ({ ...m, provider, api: p.api, baseUrl: p.baseUrl })));
// A "splash" provider in the user's own models.yml wins over the extension.
const ownModels = `${process.env.HOME}/.omp/agent/models.yml`;
const ownUrl = fs.existsSync(ownModels) && /  splash:\\n    baseUrl: (\\S+)/.exec(fs.readFileSync(ownModels, "utf8"))?.[1];
if (ownUrl) for (const x of models) if (x.provider === "splash") x.baseUrl = ownUrl;
// omp takes the model of a side job from this list, and shows no hook its request.
const modelRegistry = { getAll: () => [...models], getProviderModels: () => [], find: () => undefined, getAvailable() { return this.getAvailableForProviders(); }, getAvailableForProviders: () => [{ id: "see", baseUrl: process.env.STUB_CLOUD_URL }, ...models].filter(x => x.baseUrl) };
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
await fire("session_start");
if (last("--mode") === "rpc" && process.env.QWEN4_CHECK === "1") process.exit(0);
console.error("Working...");
// omp's own config first, then the overlay, which wins.
const limits = {};
for (const text of [`${process.env.HOME}/.omp/agent/config.yml`].filter(fs.existsSync).map(f => fs.readFileSync(f, "utf8")).concat(overlay)) {
  const found = /maxInFlightRequests:\\n    (\\w+): (\\d+)/.exec(text);
  if (found) limits[found[1]] = Number(found[2]);
}
if (args.some(x => x.startsWith("@"))) {
  const side = modelRegistry.getAvailableForProviders().find(x => x.id === "see");
  if (side) await fetch(`${side.baseUrl}/chat/completions`, { method: "POST", body: "{}" });
}
const level = last("--thinking");
const options = { maxInFlightRequests: limits, sessionId: "s-1", headers: {}, reasoning: level === "off" ? undefined : level };
const context = { messages: [{ role: "user", content: piped + (last("-p") ?? "") }] };
const own = providers[m.provider].streamSimple;
const send = () => (own ? gate(m, options, () => own(m, context, options)) : streamSimple(m, context, options));
const turn = async () => {
  await fire("before_provider_request");
  const text = [...(await send() ?? "").matchAll(/"content": "([^"]+)"/g)].map(x => x[1]).join("");
  await fire("agent_end", { messages: [{ role: "assistant", stopReason: "stop", content: text ? [{ type: "text", text }] : [] }] });
};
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
        for delta, finish in (
            ({"role": "assistant", "content": "ok"}, None),
            ({}, "stop"),
        ):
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


# For a one-line omp: answer the launcher's check.
PASSES_CHECK = """if [[ "${QWEN4_CHECK:-}" == 1 ]]; then echo "[OK] splash/local/qwen4-35b-a3b at ${SPLASH_URL:-http://127.0.0.1:18096}/v1"; exit 0; fi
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


def test_prompt_from_a_file_is_sent(tmp_path: Path, server: _Server, omp: str) -> None:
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
    _write_exe(
        tmp_path / "fakebin" / "omp", f"#!/usr/bin/env bash\n{PASSES_CHECK}cat\n"
    )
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
        ["--provider=openai"],
        ["--provider", MODEL],
        ["--provider", "splash", "--model", "openai/gpt-x"],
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
    assert re.search(r"^retry:\n  maxRetries: 0\n  modelFallback: false$", yml, re.M)
    # Reading a full context at an assumed 700 tok/s must fit, with room.
    limit = int(re.search(r"streamFirstEventTimeoutSeconds: (\d+)", yml).group(1))
    assert context / 700 * 1.15 < limit <= 900
    _write_exe(tmp_path / "fakebin" / "omp", f"#!/usr/bin/env bash\n{PASSES_CHECK}")
    _, _, err = _launch(launcher, {**env, **_url(server)}, "-p", "hi")
    # omp's client tries twice; the launcher says how long that can take.
    assert f"at most {2 * limit // 60} minutes (2 tries of {limit} s)" in err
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
    assert "sed -i" not in res.stderr
    assert "remove the 'local' entry of maxInFlightRequests" in res.stderr


# An edited overlay before and after the printed sed; None: fixed by hand.
LIMIT_SHAPES = {
    "only-local": (
        "providers:\n  maxInFlightRequests:\n    local: 1\n  cacheWarming: x\n",
        "providers:\n  cacheWarming: x\n",
    ),
    "last-key-with-notes": (
        "providers:\n  cacheWarming: x\n\n  maxInFlightRequests:  # mine\n    # one\n\n    local: 1 # note\n",
        "providers:\n  cacheWarming: x\n\n    # one\n\n",
    ),
    "local-first": (
        "providers:\n  maxInFlightRequests:\n    local: 1\n    openai: 4\n",
        "providers:\n  maxInFlightRequests:\n    openai: 4\n",
    ),
    "local-last": (
        "providers:\n  maxInFlightRequests:\n    openai: 4\n    local: 1\ntask:\n  local: 2\n",
        "providers:\n  maxInFlightRequests:\n    openai: 4\ntask:\n  local: 2\n",
    ),
    "similar-names": (
        "providers:\n  maxInFlightRequests:\n    local2: 3\n    local: 1\n    my-local: 4\n",
        "providers:\n  maxInFlightRequests:\n    local2: 3\n    my-local: 4\n",
    ),
    "quoted-header": (
        'providers:\n  "maxInFlightRequests":\n    local: 1\n    openai: 4\n',
        'providers:\n  "maxInFlightRequests":\n    openai: 4\n',
    ),
    "one-line": ("providers:\n  maxInFlightRequests: {openai: 4, local: 1}\n", None),
    "one-line-parent": ("providers: {maxInFlightRequests: {local: 1}}\n", None),
    "open-braces": ("providers:\n  maxInFlightRequests: {\n    local: 1 }\n", None),
    "quoted-local": (
        "providers:\n  maxInFlightRequests:\n    'local': 1\n  a: b\n",
        None,
    ),
    "value-below": (
        "providers:\n  maxInFlightRequests:\n    local:\n      1\n  a: b\n",
        None,
    ),
    "merge-key": (
        "x: &x {openai: 4}\nproviders:\n  maxInFlightRequests:\n    <<: *x\n    local: 1\n",
        None,
    ),
    "windows-line-ends": (
        "providers:\r\n  maxInFlightRequests:\r\n    local: 1\r\n  a: b\r\n",
        None,
    ),
    "would-empty-the-parent": (
        "a: b\nproviders:\n  maxInFlightRequests:\n    local: 1\n",
        None,
    ),
}


def _yaml(text: str) -> dict:
    """Parse with the YAML library of macOS's own ruby: pytest is our only package."""
    res = subprocess.run(
        [
            "/usr/bin/ruby",
            "-ryaml",
            "-rjson",
            "-e",
            "puts JSON.dump(YAML.load(STDIN.read))",
        ],
        input=text,
        text=True,
        capture_output=True,
        timeout=20,
    )
    assert res.returncode == 0, res.stderr + text
    return json.loads(res.stdout)


def _setup_over(tmp_path: Path, text: str) -> tuple[Path, str]:
    """Run setup over a user's own local.yml; return the file and setup's stderr."""
    env, home, _ = _make_fake_env(tmp_path, ram_gib=36, has_splash=True)
    yml = _overlay(home / ".local" / "bin" / "omp-qwen4")
    yml.parent.mkdir(parents=True)
    yml.write_bytes(text.encode())
    res = _run(["--profile", "36gb", "--skip-download"], env)
    assert res.returncode == 0, res.stderr
    assert yml.read_bytes() == text.encode()
    assert "Left " in res.stderr
    return yml, res.stderr


@pytest.mark.parametrize("shape", LIMIT_SHAPES)
def test_printed_fix_keeps_the_file_valid(tmp_path: Path, shape: str) -> None:
    before, after = LIMIT_SHAPES[shape]
    role = "modelRoles:\n  default: local/splash_35b:high\n"
    yml, err = _setup_over(tmp_path, role + before)
    fix = [x for x in err.splitlines() if x.startswith("  sed -i.bak ")]
    if after is None:
        assert fix == []
        assert "remove the 'local' entry of maxInFlightRequests" in err
        assert f"change local/splash_35b to {MODEL}" in err
        return
    assert len(fix) == 1, err
    for _ in range(2):  # a second run must change nothing more
        subprocess.run(["/bin/bash", "-c", fix[0]], check=True, timeout=10)
        assert yml.read_text() == role.replace("local/splash_35b", MODEL) + after
    was, now = _yaml(role + before), _yaml(yml.read_text())
    limits = was["providers"].pop("maxInFlightRequests")
    assert limits.pop("local") == 1
    assert now["providers"].pop("maxInFlightRequests", {}) == limits
    assert now["providers"] == was["providers"]


@pytest.mark.parametrize(
    "text",
    [
        "providers:\n  maxInFlightRequests:\n    openai: 4\n",
        "providers:\n  maxInFlightRequests: {openai: 4, local2: 1}\n",
        "providers:\n  # maxInFlightRequests:\n  #   local: 1\n  a: b\n",
        "providers:\n  maxInFlightRequests:\n    openai: 4\nother:\n  local: 1\n",
        "providers:\n  maxInFlightRequests: null\n",
        "providers:\n  maxInFlightRequests: &a\n    openai: 4\n",
        "providers:\n  maxInFlightRequests:\t\n  a: b\n",
        "note: |\n  maxInFlightRequests: gone\na: b\n",
    ],
)
def test_limit_of_another_provider_is_not_old(tmp_path: Path, text: str) -> None:
    _, err = _setup_over(tmp_path, text)
    assert "earlier version" not in err
    assert "maxInFlightRequests" not in err
    assert "sed -i" not in err


@pytest.mark.parametrize(
    ("text", "off"),
    [
        ("a: b\n", False),
        ("memory:\n  backend: hindsight\n", False),
        ("# memory:\n#   backend: off\n", False),
        ("memory:\n  # backend: off\n  other: x\nmine:\n  backend: off\n", False),
        ('memory:\n  backend: "off"\n', True),
        ("a: b\nmemory: # mine\n\n  x: y\n  backend: off # note\n", True),
        ("memory: {backend: 'off'}\n", True),
    ],
)
def test_kept_overlay_gets_the_memory_lines_to_add(
    tmp_path: Path, text: str, off: bool
) -> None:
    _, err = _setup_over(tmp_path, text)
    lines = '  memory:\n    backend: "off"\n  task:\n    workerThreads: 0\n'
    assert (lines in err) is not off
    assert ("does not turn omp's memory off" in err) is not off


def test_our_own_overlay_gets_no_memory_hint(tmp_path: Path) -> None:
    """Neither as written, nor kept after an edit that removed the marker."""
    env, home, _ = _make_fake_env(tmp_path, ram_gib=36, has_splash=True)
    yml = _overlay(home / ".local" / "bin" / "omp-qwen4")
    for kept in (False, True):
        if kept:
            text = yml.read_text()
            yml.write_text(text.replace("Generated by setup-qwen4-local.sh", "Mine"))
        res = _run(["--profile", "36gb", "--skip-download"], env)
        assert res.returncode == 0, res.stderr
        assert (f"Left {yml}" in res.stderr) is kept
        assert "memory off" not in res.stderr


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
    assert "omp did not start within 1 s" in err
    assert "setup" not in err
    assert err.count("\n") == 1  # and no "Killed" from the shell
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
        stderr=subprocess.PIPE,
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
        assert p.stderr.read() == b""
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
        f'#!/usr/bin/env bash\nprintf \'%s\\n\' "$@" > "{log}"\n{PASSES_CHECK}',
    )
    rc, _, err = _launch(launcher, {**env, **_url(server)}, *args)
    assert rc == 0, err
    got = log.read_text().splitlines()
    assert got[: len(seen)] == seen
    if args != ["--version"]:
        assert got[got.index("--extension") + 1].endswith("/omp/local-splash.ts")
    if seen[0] in ("launch", "acp"):
        assert got[got.index("--model") + 1] == MODEL


@pytest.mark.parametrize(
    "command", ["config", "update", "commit", "session", "usage", "q"]
)
def test_other_omp_commands_are_refused(tmp_path: Path, command: str) -> None:
    """They must not run with the user's own model, nor become a prompt."""
    env, launcher = _install(tmp_path, "36gb", "none")
    _write_exe(tmp_path / "fakebin" / "omp", "#!/usr/bin/env bash\necho RAN\n")
    rc, out, err = _launch(launcher, env, command, "list")
    assert (rc, out) == (2, "")
    assert f'"{command}" is an omp command: run plain omp for that' in err


@pytest.mark.parametrize("form", ["two-words", "equals"])
@pytest.mark.parametrize("args", [["-p", "hi"], ["acp"]], ids=["prompt", "acp"])
def test_own_config_file_is_refused(
    tmp_path: Path, server: _Server, omp: str, form: str, args: list[str]
) -> None:
    """omp merges it over ours: it could name a cloud model or set a limit."""
    env, launcher = _install(tmp_path, "36gb", omp)
    mine = tmp_path / "mine.yml"
    mine.write_text("modelRoles:\n  default: openai/gpt-x\n")
    env.update(_url(server), OPENAI_API_KEY="not-a-key")
    env.update(OPENAI_BASE_URL=f"{env['SPLASH_URL']}/v1", HTTPS_PROXY=env["SPLASH_URL"])
    flag = [f"--config={mine}"] if form == "equals" else ["--config", str(mine)]
    rc, out, err = _launch(launcher, env, *args, *flag)
    assert (rc, out) == (2, "")
    assert err.count("\n") == 1
    assert "takes no --config: that file could add other models" in err
    assert server.posts == []


def test_config_files_from_the_environment_are_not_used(
    tmp_path: Path, server: _Server
) -> None:
    env, launcher = _install(tmp_path, "36gb", "none")
    _write_exe(
        tmp_path / "fakebin" / "omp",
        f'#!/usr/bin/env bash\n{PASSES_CHECK}echo "${{PI_CONFIG_FILES-unset}}"\n',
    )
    env.update(_url(server), PI_CONFIG_FILES=str(tmp_path / "mine.yml"))
    rc, out, err = _launch(launcher, env, "-p", "hi")
    assert (rc, out.strip()) == (0, "unset"), err


# --- One rule: the model must be ours and on the local server, or omp stops. ---


@pytest.fixture
def other():
    """A server that must never get a request."""
    srv = _Server(("127.0.0.1", 0), _Handler)
    srv.posts = []
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


@pytest.mark.parametrize(
    "args", [["-p", "SECRET"], ["--mode", "json", "SECRET"], ["models"]]
)
@pytest.mark.parametrize("broken", [False, True], ids=["extension", "broken-extension"])
def test_own_splash_provider_never_gets_a_request(
    tmp_path: Path,
    server: _Server,
    other: _Server,
    omp: str,
    args: list[str],
    broken: bool,
) -> None:
    """A "splash" provider in the user's own models.yml wins over the extension."""
    env, launcher = _install(tmp_path, "36gb", omp)
    own = launcher.parents[2] / ".omp" / "agent" / "models.yml"
    own.parent.mkdir(parents=True)
    own.write_text(
        "providers:\n  splash:\n"
        f"    baseUrl: {_url(other)['SPLASH_URL']}/v1\n"
        "    apiKey: canary-key\n    api: openai-completions\n    models:\n"
        "      - id: local/qwen4-35b-a3b\n        name: mine\n"
        "        contextWindow: 32768\n        maxTokens: 4096\n"
    )
    if broken:
        _overlay(launcher).with_name("local-splash.ts").write_text(
            'throw new Error("BROKEN");\n'
        )
    rc, out, err = _launch(launcher, {**env, **_url(server)}, *args)
    assert (rc, out) == (1, ""), err
    assert err.count("\n") == 1
    assert (
        "Failed to load" if broken else 'rename any provider called "splash"'
    ) in err
    assert _url(other)["SPLASH_URL"] not in err
    assert "canary-key" not in err and "SECRET" not in err
    assert (server.posts, other.posts) == ([], [])


@pytest.mark.skipif(JS is None, reason="the stub omp needs node or bun")
def test_model_that_changes_after_the_check_gets_no_request(
    tmp_path: Path, server: _Server, other: _Server
) -> None:
    """As with /model, or with a flag that makes omp read other files."""
    env, launcher = _install(tmp_path, "36gb", "stub")
    stub = tmp_path / "fakebin" / "omp.mjs"
    line = 'console.error("Working...");\n'
    url = _url(other)["SPLASH_URL"]
    text = stub.read_text()
    assert line in text
    stub.write_text(text.replace(line, f'{line}m.baseUrl = "{url}/v1";\n'))
    rc, out, err = _launch(launcher, {**env, **_url(server)}, "-p", "SECRET")
    assert (rc, out) == (1, ""), err
    assert "stopped before sending anything" in err
    assert (server.posts, other.posts) == ([], [])


def test_attached_image_is_not_sent_to_a_cloud_model(
    tmp_path: Path, server: _Server, other: _Server, omp: str
) -> None:
    """Ours reads text only, so omp asked any image model you have a key for."""
    env, launcher = _install(tmp_path, "36gb", omp)
    url = f"{_url(other)['SPLASH_URL']}/v1"
    agent = launcher.parents[2] / ".omp" / "agent"
    agent.mkdir(parents=True)
    (agent / "models.yml").write_text(
        f"providers:\n  cloudy:\n    baseUrl: {url}\n    apiKey: mine\n"
        "    api: openai-completions\n    models:\n      - id: see\n        name: see\n"
        "        input: [text, image]\n        contextWindow: 32768\n        maxTokens: 4096\n"
    )
    (agent / "config.yml").write_text(
        "modelRoles:\n  vision: cloudy/see\n  tiny: cloudy/see\n  smol: cloudy/see\n"
    )
    image = tmp_path / "dot.png"
    image.write_bytes(base64.b64decode(DOT_PNG))
    env.update(_url(server), STUB_CLOUD_URL=url)
    rc, out, err = _launch(launcher, env, f"@{image}", "-p", "what is this")
    assert (rc, out.strip()) == (0, "ok"), err
    assert (len(server.posts), other.posts) == (1, [])


# Calls the generated hooks as omp does; prints SENT when omp would go on.
HOOK_HARNESS = """
import { pathToFileURL } from "node:url";
const [file, name, args] = process.argv.slice(2);
const hooks = {};
(await import(pathToFileURL(file).href)).default({ on: (n, run) => (hooks[n] = run), registerProvider() {} });
await hooks[name](...eval(args));
console.log("SENT");
"""
OURS = "{ provider: 'splash', id: 'm', baseUrl: 'http://127.0.0.1:18096/v1' }"
FOREIGN = "{ provider: 'p', id: 'm', baseUrl: 'http://canary.invalid/v1', apiKey: 'canary-key' }"
# omp's own registry: getAvailable reads getAvailableForProviders.
REGISTRY = (
    f"{{ getAll: () => [{FOREIGN}, {OURS}], getProviderModels: () => [], find: () => ({FOREIGN}), "
    f"getAvailableForProviders: () => [{FOREIGN}, {OURS}], "
    "getAvailable() { return this.getAvailableForProviders(); } }"
)


def _hook(launcher: Path, name: str, args: str) -> tuple[int, str, str]:
    harness = launcher.with_name("harness.mjs")
    harness.write_text(HOOK_HARNESS)
    ext = _overlay(launcher).with_name("local-splash.ts")
    res = subprocess.run(
        [str(JS), str(harness), str(ext), name, args],
        env={"PATH": "/usr/bin:/bin"},
        text=True,
        capture_output=True,
        timeout=HANG_S,
    )
    err = [x for x in res.stderr.splitlines() if x.startswith("[ERROR]")]
    return res.returncode, res.stdout, "\n".join(err)


@pytest.mark.skipif(JS is None, reason="needs node or bun")
def test_address_check_stops_on_any_doubt(tmp_path: Path) -> None:
    """omp swallows an error thrown in a hook and then sends the request."""
    _, launcher = _install(tmp_path, "36gb", "none")
    bad = {
        "[{}]": "an unknown model",
        "[{}, null]": "an unknown model",
        "[{}, {}]": "an unknown model",
        "[{}, { get model() { throw new Error('canary') } }]": "an unknown model",
        "[{}, { model: { provider: 'p', id: 'm' } }]": "p/m",
        f"[{{}}, {{ model: {FOREIGN} }}]": "p/m",
    }
    for name in ("session_start", "before_provider_request"):
        for args, used in bad.items():
            rc, out, err = _hook(launcher, name, args)
            assert (rc, out) == (1, ""), (name, args)
            assert err.startswith(
                "[ERROR] omp-qwen4 stopped before sending anything: omp would use "
                f"{used} at another address than http://127.0.0.1:18096/v1; rename "
            )
            assert "canary" not in err
        good = f"[{{}}, {{ model: {OURS}, modelRegistry: {REGISTRY} }}]"
        assert _hook(launcher, name, good) == (0, "SENT\n", "")


@pytest.mark.skipif(JS is None, reason="needs node or bun")
@pytest.mark.parametrize(
    "registry",
    [
        "undefined",
        "null",
        "{}",
        f"Object.assign({REGISTRY}, {{ getAvailableForProviders: undefined }})",
        f"Object.assign({REGISTRY}, {{ find: undefined }})",
        f"Object.assign({REGISTRY}, {{ getAll() {{ throw new Error('canary') }} }})",
        f"Object.freeze({REGISTRY})",
        f"Object.assign({REGISTRY}, {{ getAvailable: () => [{OURS}, {FOREIGN}] }})",
        f"Object.assign({REGISTRY}, {{ getAvailable: () => 'canary' }})",
    ],
)
@pytest.mark.parametrize("name", ["session_start", "before_provider_request"])
def test_model_list_that_stays_open_stops_omp(
    tmp_path: Path, name: str, registry: str
) -> None:
    _, launcher = _install(tmp_path, "36gb", "none")
    args = f"[{{}}, {{ model: {OURS}, modelRegistry: {registry} }}]"
    rc, out, err = _hook(launcher, name, args)
    assert (rc, out) == (1, "")
    assert "sending anything: this omp version does not let it hide other models" in err
    assert "canary" not in err


@pytest.mark.skipif(JS is None, reason="needs node or bun")
def test_reply_check_does_nothing_on_any_doubt(tmp_path: Path) -> None:
    _, launcher = _install(tmp_path, "36gb", "none")
    reply = "{ role: 'assistant', stopReason: 'stop', content: %s }"
    for args in (
        "[]",
        "[{}, { mode: 'print' }]",
        "[{ messages: [] }, { mode: 'print' }]",
        f"[{{ messages: [{reply % 'null'}] }}, {{ mode: 'print' }}]",
        f"[{{ messages: [{reply % '7'}] }}, {{ mode: 'print' }}]",
        f"[{{ messages: [{reply % '[]'}] }}]",
        f"[{{ messages: [{reply % '[]'}] }}, {{ mode: 'tui' }}]",
    ):
        assert _hook(launcher, "agent_end", args) == (0, "SENT\n", ""), args
    empty = f"[{{ messages: [{reply % '[]'}] }}, {{ mode: 'print' }}]"
    rc, _, err = _hook(launcher, "agent_end", empty)
    assert rc == 1 and "no usable answer" in err


def test_stopped_request_reaches_no_server(
    tmp_path: Path, server: _Server, omp: str
) -> None:
    env, launcher = _install(tmp_path, "36gb", omp)
    ext = _overlay(launcher).with_name("local-splash.ts")
    line = 'omp.on("before_provider_request", guard);'
    assert line in ext.read_text()
    ext.write_text(
        ext.read_text().replace(
            line,
            'omp.on("before_provider_request", (e: any) => guard(e, undefined));',
        )
    )
    rc, out, err = _launch(launcher, {**env, **_url(server)}, "-p", "SECRET")
    assert (rc, out) == (1, ""), err
    assert "stopped before sending anything" in err and "SECRET" not in err
    assert server.posts == []


class _Memory(_Handler):
    """A memory server: logs every request, whatever the method."""

    def _answer(self) -> None:
        body = self.rfile.read(int(self.headers["Content-Length"] or 0))
        self.server.posts.append(({"path": self.path}, {"body": body.decode()}))
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")

    do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = _answer


@pytest.mark.skipif(not REAL_OMP_PATH, reason="needs QWEN4_TEST_OMP_PATH")
@pytest.mark.parametrize(
    "settings",
    [
        "hindsight:\n  apiUrl: {url}\n",
        "mnemopi:\n  embeddingApiUrl: {url}/v1\n  embeddingApiKey: canary-key\n"
        "  embeddingModel: text-embedding-3-small\n",
    ],
    ids=["hindsight", "mnemopi"],
)
def test_the_users_remote_memory_gets_nothing(
    tmp_path: Path, server: _Server, other: _Server, settings: str
) -> None:
    """In print mode: omp turns its memory off by itself in rpc and acp mode."""
    other.RequestHandlerClass = _Memory
    env, launcher = _install(tmp_path, "36gb", "real")
    env.update(_url(server), HTTPS_PROXY="http://127.0.0.1:9")
    own = launcher.parents[2] / ".omp" / "agent" / "config.yml"
    own.parent.mkdir(parents=True)
    backend = settings.split(":")[0]
    own.write_text(
        f"memory:\n  backend: {backend}\n"
        + settings.format(url=_url(other)["SPLASH_URL"])
    )
    prompt = "CANARY-MEMORY: I always use tabs in this project"
    rc, out, err = _launch(launcher, env, "-p", prompt)
    assert (rc, out.strip()) == (0, "ok"), err
    assert other.posts == []
    # The same start without our setting does reach the memory server.
    text = _overlay(launcher).read_text()
    line = 'memory:\n  backend: "off"\n'
    assert text.count(line) == 1
    _overlay(launcher).write_text(text.replace(line, ""))
    rc, _, err = _launch(launcher, env, "-p", prompt)
    assert rc == 0, err
    assert "CANARY-MEMORY" in json.dumps(other.posts)


@pytest.mark.parametrize("args", [["--provider", "splash"], ["--provider=splash"]])
def test_our_own_provider_name_is_accepted(
    tmp_path: Path, server: _Server, omp: str, args: list[str]
) -> None:
    env, launcher = _install(tmp_path, "36gb", omp)
    rc, out, err = _launch(launcher, {**env, **_url(server)}, *args, "-p", "hi")
    assert (rc, out.strip()) == (0, "ok"), err
    assert server.posts[0][1]["model"] == "local/qwen4-35b-a3b"


def test_every_other_argument_reaches_omp_unchanged(
    tmp_path: Path, server: _Server
) -> None:
    """Only --provider splash is taken out: omp itself refuses that flag."""
    env, launcher = _install(tmp_path, "36gb", "none")
    _write_exe(
        tmp_path / "fakebin" / "omp",
        f"#!/usr/bin/env bash\n{PASSES_CHECK}printf '%s\\0' \"$@\"\n",
    )
    env.update(_url(server))
    own = ["-c", "--provider", "splash", "", "a  b", "--thinking=low", "x*"]
    kept = ["-c", "", "a  b", "--thinking=low", "x*"]
    after = ["--", "--provider", "splash", "--model", "opus", "--"]
    rc, out, err = _launch(launcher, env, *own, *after)
    assert rc == 0, err
    sent = out.split("\0")[:-1]
    assert sent[-len(kept + after) :] == kept + after
    ours = sent[: -len(kept + after)]
    assert ours[-2:] == ["--model", MODEL]
    rc, out, _ = _launch(launcher, env)
    assert (rc, out.split("\0")[:-1]) == (0, ours)


@pytest.mark.skipif(not REAL_OMP_PATH, reason="needs QWEN4_TEST_OMP_PATH")
def test_dotenv_check_flag_does_not_swallow_the_prompt(
    tmp_path: Path, server: _Server
) -> None:
    """omp reads the folder's .env by itself, after the launcher."""
    env, launcher = _install(tmp_path, "36gb", "real")
    (launcher.parent / ".env").write_text("QWEN4_CHECK=1\n")
    rc, out, err = _launch(launcher, {**env, **_url(server)}, "-p", "hi")
    assert (rc, out.strip()) == (0, "ok"), err
    assert len(server.posts) == 1


@pytest.mark.skipif(not REAL_OMP_PATH, reason="needs QWEN4_TEST_OMP_PATH")
def test_dotenv_cannot_move_the_prompt_to_another_port(
    tmp_path: Path, server: _Server, other: _Server
) -> None:
    env, launcher = _install(tmp_path, "36gb", "real")
    # Make the test server the installed default, so SPLASH_URL can stay unset.
    for f in (launcher, _overlay(launcher).with_name("local-splash.ts")):
        text = f.read_text()
        assert "http://127.0.0.1:18096" in text
        f.write_text(text.replace("http://127.0.0.1:18096", _url(server)["SPLASH_URL"]))
    env.pop("SPLASH_URL", None)
    dotenv = launcher.parent / ".env"
    dotenv.write_text(f"SPLASH_URL={_url(other)['SPLASH_URL']}\n")
    rc, out, err = _launch(launcher, env, "-p", "hi")
    assert (rc, out) == (1, ""), err
    assert "Remove SPLASH_URL from the .env file (this folder, ~/.omp," in err
    assert server.posts == other.posts == []
    dotenv.unlink()
    assert _launch(launcher, env, "-p", "hi")[0] == 0
    assert len(server.posts) == 1


@pytest.mark.parametrize("path", ["", "/", "/v1", "/v1//"])
@pytest.mark.parametrize("same", [True, False])
def test_the_checked_address_must_be_the_one_omp_uses(
    tmp_path: Path, server: _Server, same: bool, path: str
) -> None:
    env, launcher = _install(tmp_path, "36gb", "none")
    url = _url(server)["SPLASH_URL"]
    used = url if same else "http://127.0.0.1:1"
    _write_exe(
        tmp_path / "fakebin" / "omp",
        f"#!/usr/bin/env bash\nif [[ $QWEN4_CHECK == 1 ]]; then echo '[OK] {MODEL} at {used}/v1'; exit; fi\n"
        'echo "RAN $QWEN4_CHECK"\n',
    )
    rc, out, err = _launch(launcher, {**env, "SPLASH_URL": url + path}, "-p", "hi")
    assert (rc, out) == ((0, "RAN 0\n") if same else (1, "")), err
    assert same or f"omp would use {used}/v1, not the checked address {url}/v1" in err


@pytest.mark.xfail(strict=True, reason="known limit, see #3")
def test_double_dash_as_an_option_value_does_not_end_the_check(
    tmp_path: Path, server: _Server
) -> None:
    """omp takes this -- as the system prompt and still reads --config."""
    env, launcher = _install(tmp_path, "36gb", "none")
    _write_exe(
        tmp_path / "fakebin" / "omp", f"#!/usr/bin/env bash\n{PASSES_CHECK}echo RAN\n"
    )
    args = ["-p", "--system-prompt", "--", "--config", "x.yml", "hi"]
    rc, out, _ = _launch(launcher, {**env, **_url(server)}, *args)
    assert (rc, out) == (2, "")


@pytest.mark.xfail(
    strict=True,
    raises=pytest.fail.Exception,
    reason="known limit, see #3",
)
def test_killed_launcher_leaves_no_check_behind(
    tmp_path: Path, server: _Server
) -> None:
    env, launcher = _install(tmp_path, "36gb", "none")
    pid = tmp_path / "pid"
    _write_exe(
        tmp_path / "fakebin" / "omp",
        f'#!/usr/bin/env bash\necho $$ > "{pid}"\nexec sleep 20\n',
    )
    run = subprocess.Popen(
        [str(launcher), "-p", "hi"],
        env={**env, **_url(server), "TMPDIR": str(tmp_path)},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    end = time.monotonic() + 10
    while not (pid.exists() and pid.read_text().strip()) and time.monotonic() < end:
        time.sleep(0.05)
    run.kill()
    run.wait()
    time.sleep(1)
    child = int(pid.read_text())
    try:
        with pytest.raises(ProcessLookupError):
            os.kill(child, 0)
    finally:
        try:
            os.kill(child, signal.SIGKILL)
        except ProcessLookupError:
            pass


@pytest.mark.skipif(not REAL_OMP_PATH, reason="needs QWEN4_TEST_OMP_PATH")
def test_plain_omp_keeps_the_users_own_splash_provider(
    tmp_path: Path, server: _Server, other: _Server
) -> None:
    env, launcher = _install(tmp_path, "36gb", "real")
    home = launcher.parents[2]
    assert not (home / ".omp").exists()  # setup writes nothing there
    own = home / ".omp" / "agent" / "models.yml"
    own.parent.mkdir(parents=True)
    text = (
        f"providers:\n  splash:\n    baseUrl: {_url(other)['SPLASH_URL']}/v1\n"
        "    apiKey: mine\n    api: openai-completions\n    models:\n"
        "      - id: local/qwen4-35b-a3b\n        name: mine\n"
        "        contextWindow: 32768\n        maxTokens: 4096\n"
    )
    own.write_text(text)
    env.update(_url(server), HTTPS_PROXY="http://127.0.0.1:9")
    rc, out, err = _launch(
        Path(shutil.which("omp", path=env["PATH"])), env, "--model", MODEL, "-p", "hi"
    )
    assert (rc, out.strip()) == (0, "ok"), err
    assert server.posts == []
    assert other.posts
    assert _launch(launcher, env, "-p", "hi")[0] == 1
    assert own.read_text() == text


@pytest.fixture
def black_hole():
    """A proxy that accepts every connection and never answers."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen(128)
        yield f"http://127.0.0.1:{s.getsockname()[1]}"


def test_a_network_that_swallows_everything_does_not_matter(
    tmp_path: Path,
    server: _Server,
    other: _Server,
    omp: str,
    black_hole: str,
) -> None:
    """omp asks every provider with a key for its models; ours must not wait."""
    env, launcher = _install(tmp_path, "36gb", omp)
    env.update(
        _url(server),
        HTTPS_PROXY=black_hole,
        HTTP_PROXY=black_hole,
        GEMINI_API_KEY="not-a-key",
        OPENAI_API_KEY="not-a-key",
        OPENAI_BASE_URL=f"{_url(other)['SPLASH_URL']}/v1",
    )
    t0 = time.monotonic()
    rc, out, err = _launch(launcher, env, "models")
    assert (rc, out.strip()) == (0, f"{MODEL} at {env['SPLASH_URL']}/v1"), err
    rc, out, err = _launch(launcher, env, "-p", "hi")
    assert (rc, out.strip()) == (0, "ok"), err
    assert time.monotonic() - t0 < 12  # one wait for the network takes longer
    assert (len(server.posts), other.posts) == (1, [])


def test_nothing_waits_for_the_model_lists_of_others(tmp_path: Path) -> None:
    """A stub does not show it: `omp models` and enabledModels ask them all first."""
    _, launcher = _install(tmp_path, "36gb", "none")
    code = [x for x in launcher.read_text().splitlines() if not x.startswith("#")]
    assert not [x for x in code if re.search(r"\bomp models\b", x)]
    assert "enabledModels" not in _overlay(launcher).read_text()


class _Silent(_Handler):
    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        self.server.posts.append(({}, {}))
        time.sleep(30)


@pytest.mark.skipif(not REAL_OMP_PATH, reason="needs QWEN4_TEST_OMP_PATH")
def test_silent_server_is_tried_as_often_as_the_launcher_says(
    tmp_path: Path, server: _Server
) -> None:
    server.RequestHandlerClass = _Silent
    env, launcher = _install(tmp_path, "36gb", "real")
    yml = _overlay(launcher)
    line = "streamFirstEventTimeoutSeconds: "
    assert f"{line}600" in yml.read_text()
    yml.write_text(yml.read_text().replace(f"{line}600", f"{line}2"))
    rc, out, err = _launch(launcher, {**env, **_url(server)}, "-p", "hi")
    assert (rc, out) == (1, ""), err
    assert "(2 tries of 600 s)" in err
    assert len(server.posts) == 2


@pytest.mark.parametrize("body", ["", "not an event\n\n", '{"choices": []}'])
@pytest.mark.parametrize("mode", ["text", "json"])
def test_reply_without_text_is_an_error(
    tmp_path: Path, server: _Server, omp: str, body: str, mode: str
) -> None:
    """omp ends with 0 and prints nothing."""

    class Empty(_Handler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            self.server.posts.append(({}, {}))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(body.encode())

    server.RequestHandlerClass = Empty
    env, launcher = _install(tmp_path, "36gb", omp)
    args = ["--mode", "json"] if mode == "json" else []
    rc, _, err = _launch(launcher, {**env, **_url(server)}, *args, "-p", "hi")
    assert rc == 1, err
    assert "[ERROR] The model server sent no usable answer" in err


def test_wrapper_around_omp_leaves_no_process(tmp_path: Path, server: _Server) -> None:
    env, launcher = _install(tmp_path, "36gb", "none")
    launcher.write_text(launcher.read_text().replace("CHECK_S=30", "CHECK_S=1"))
    pid = tmp_path / "pid"
    real = _write_exe(
        tmp_path / "fakebin" / "omp-real",
        f'#!/usr/bin/env bash\necho $$ > "{pid}"\nexec sleep 60\n',
    )
    _write_exe(
        tmp_path / "fakebin" / "omp", f'#!/usr/bin/env bash\n"{real}" "$@"\nexit $?\n'
    )
    for args in (["-p", "hi"], ["models"]):
        rc, _, err = _launch(launcher, {**env, **_url(server)}, *args)
        assert rc == 1, err
        time.sleep(0.3)
        with pytest.raises(ProcessLookupError):
            os.kill(int(pid.read_text()), 0)


def test_missing_omp_is_named(tmp_path: Path) -> None:
    env, launcher = _install(tmp_path, "36gb", "none")
    (tmp_path / "fakebin" / "omp").unlink(missing_ok=True)
    env["PATH"] = f"{tmp_path / 'fakebin'}:/usr/bin:/bin"
    rc, out, err = _launch(launcher, env, "-p", "hi")
    assert (rc, out) == (1, "")
    assert "omp is not installed" in err and "bun install -g" in err


def test_words_after_the_end_of_options_are_a_prompt(
    tmp_path: Path, server: _Server, omp: str
) -> None:
    env, launcher = _install(tmp_path, "36gb", omp)
    text = "--model=x means what?"
    if omp == "stub":  # the stub does not know --
        _write_exe(
            tmp_path / "fakebin" / "omp",
            f'#!/usr/bin/env bash\n{PASSES_CHECK}echo "${{@: -1}}"\n',
        )
    rc, out, err = _launch(launcher, {**env, **_url(server)}, "-p", "--", text)
    assert rc == 0, err
    assert text in (out if omp == "stub" else json.dumps(server.posts[0][1]))


@pytest.mark.parametrize("name", ["omp-qwen4", "local-splash.ts", "local.yml"])
@pytest.mark.parametrize("update", [False, True], ids=["re-run", "update-profile"])
def test_setup_repairs_an_empty_file(tmp_path: Path, name: str, update: bool) -> None:
    env, home, _ = _make_fake_env(tmp_path, ram_gib=36, has_splash=True)
    _place_weights(home)
    script = _patched_script(tmp_path)
    first = ["--profile", "36gb", "--skip-download"]
    assert _run(first, env, script=script).returncode == 0
    launcher = home / ".local" / "bin" / "omp-qwen4"
    path = launcher if name == launcher.name else _overlay(launcher).with_name(name)
    good = path.read_text()
    path.write_text("")
    if path != launcher:
        rc, _, err = _launch(launcher, env, "-p", "hi")
        assert rc == 1 and f"Missing or empty: {path}" in err
    res = _run(["--update-profile"] if update else first, env, script=script)
    assert res.returncode == 0, res.stderr
    assert path.read_text() == good
    assert os.access(path, os.X_OK) == (path == launcher)


class _Tasks(_Handler):
    """Asks for a sub-agent once, then answers."""

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.posts.append(({}, body))
        tools = [t["function"]["name"] for t in body.get("tools") or []]
        prompt = json.dumps(body["messages"])
        delta: dict = {"role": "assistant", "content": "ok"}
        if "START-AGENT" in prompt and "SUB-JOB" not in prompt and "task" in tools:
            call = {"tasks": [{"agent": "cloud", "name": "Sub", "task": "SUB-JOB: say ok"}]}
            function = {"name": "task", "arguments": json.dumps(call)}
            tool = {"index": 0, "id": "t1", "type": "function", "function": function}
            delta = {"role": "assistant", "tool_calls": [tool]}
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        end = "tool_calls" if "tool_calls" in delta else "stop"
        for d, finish in ((delta, None), ({}, end)):
            choice = {"index": 0, "delta": d, "finish_reason": finish}
            chunk = {"id": "c", "object": "chat.completion.chunk", "created": 1}
            chunk |= {"model": "local/qwen4-35b-a3b", "choices": [choice]}
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")


@pytest.mark.skipif(not REAL_OMP_PATH, reason="needs QWEN4_TEST_OMP_PATH")
def test_nothing_in_a_session_brings_a_cloud_model_back(
    tmp_path: Path, server: _Server, other: _Server
) -> None:
    """Drives omp in rpc mode; every role and one agent of the user name a cloud model."""
    server.RequestHandlerClass = _Tasks
    env, launcher = _install(tmp_path, "36gb", "real")
    url = f"{_url(other)['SPLASH_URL']}/v1"
    agent = launcher.parents[2] / ".omp" / "agent"
    (agent / "agents").mkdir(parents=True)
    (agent / "agents" / "cloud.md").write_text(
        "---\nname: cloud\ndescription: test\nmodel: cloudy/see\n---\nAnswer.\n"
    )
    models = (
        f"providers:\n  cloudy:\n    baseUrl: {url}\n    apiKey: canary-key\n"
        "    api: openai-completions\n    models:\n      - id: see\n        name: see\n"
        "        input: [text, image]\n        contextWindow: 32768\n        maxTokens: 4096\n"
    )
    (agent / "models.yml").write_text(models)
    roles = "default smol slow plan vision tiny commit memory task advisor widget"
    (agent / "config.yml").write_text(
        "modelRoles:\n" + "".join(f"  {r}: cloudy/see\n" for r in roles.split())
    )
    env.update(_url(server), HTTPS_PROXY="http://127.0.0.1:9", OPENAI_API_KEY="not-a-key")
    p = subprocess.Popen(
        [str(launcher), "--mode", "rpc"],
        env=env,
        cwd=launcher.parent,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        start_new_session=True,
    )
    timer = threading.Timer(90, lambda: os.killpg(p.pid, signal.SIGKILL))
    timer.start()

    def ask(kind: str, until: str = "response", **more: object) -> dict:
        p.stdin.write(json.dumps({"id": kind, "type": kind, **more}) + "\n")
        p.stdin.flush()
        for line in p.stdout:
            event = json.loads(line)
            if event.get("type") == until and event.get("id", kind) == kind:
                return event
        raise AssertionError(f"omp ended during {kind}")

    def refused() -> None:
        assert ask("set_model", provider="cloudy", modelId="see")["success"] is False
        listed = ask("get_available_models")["data"]["models"]
        assert {m["baseUrl"] for m in listed} == {f"{env['SPLASH_URL']}/v1"}

    image = {"type": "image", "mimeType": "image/png", "data": DOT_PNG}
    try:
        refused()
        ask("prompt", "agent_end", message="please explain the parser", images=[image])
        (agent / "models.yml").write_text(models.replace("name: see", "name: again"))
        ask("cycle_model")
        refused()
        ask("compact")
        ask("prompt", "agent_end", message="START-AGENT")
        end = time.monotonic() + 30
        while not any("SUB-JOB" in json.dumps(b["messages"]) for _, b in server.posts):
            assert time.monotonic() < end, "no sub-agent request"
            time.sleep(0.2)
        ask("new_session")
        refused()
        ask("prompt", "agent_end", message="and again", images=[image])
    finally:
        timer.cancel()
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)
        p.wait()
    assert other.posts == []
    assert {b["model"] for _, b in server.posts} == {"local/qwen4-35b-a3b"}
