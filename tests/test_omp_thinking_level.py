"""The thinking level and top_k that omp was given reach the model server."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_setup_qwen4_local import (  # noqa: E402
    _make_fake_env,
    _run,
    _write_exe,
)

from test_omp_launcher_no_hang import (  # noqa: E402, F401
    MODEL,
    _install,
    _launch,
    _Server,
    _url,
    omp,
    server,
)


@pytest.mark.parametrize(
    ("profile", "level", "effort"),
    [
        ("36gb-tight", None, "high"),  # the default level
        ("36gb-tight", "low", "low"),
        ("36gb-tight", "high", "high"),
        ("36gb-tight", "off", "none"),
        ("48gb", "xhigh", "xhigh"),
    ],
)
def test_level_and_top_k_are_sent(
    tmp_path: Path,
    server: _Server,  # noqa: F811
    omp: str,  # noqa: F811
    profile: str,
    level: str | None,
    effort: str,
) -> None:
    env, launcher = _install(tmp_path, profile, omp)
    args = ["--thinking", level] if level else []
    rc, _, err = _launch(launcher, {**env, **_url(server)}, *args, "-p", "hi")
    assert rc == 0, err
    assert len(server.posts) == 1
    _, body = server.posts[0]
    assert body["reasoning_effort"] == effort
    assert body["top_k"] == 20
    assert "enable_thinking" not in body


# Every omp flag that takes a model, and -m.
MODEL_FLAGS = [
    "--model",
    "-m",
    "--models",
    "--smol",
    "--slow",
    "--plan",
    "--prewalk-into",
    "--plan-yolo-into",
]


@pytest.fixture(scope="module")
def refusing(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, str], Path]:
    """A 36gb install whose omp only says that it ran."""
    tmp = tmp_path_factory.mktemp("levels")
    env, launcher = _install(tmp, "36gb", "none")
    _write_exe(tmp / "fakebin" / "omp", "#!/usr/bin/env bash\necho RAN\n")
    return env, launcher


@pytest.mark.parametrize("level", ["medium", "minimal", "max", "persistent", "", "HIGH", "xhigh", "XHIGH"])
@pytest.mark.parametrize("form", ["two-words", "equals"])
@pytest.mark.parametrize("flag", ["--thinking", *MODEL_FLAGS])
def test_levels_the_model_does_not_have_are_refused(
    refusing: tuple[dict[str, str], Path], flag: str, form: str, level: str
) -> None:
    value = level if flag == "--thinking" else f"{MODEL}:{level}"
    args = [f"{flag}={value}"] if form == "equals" else [flag, value]
    rc, out, err = _launch(refusing[1], refusing[0], "-p", "hi", *args)
    assert (rc, out) == (2, "")
    assert err.count("\n") == 1
    assert f'No thinking level "{level}" here. Use low, high or off' in err
    assert "xhigh needs max_tokens >= 65536; this install has 32768" in err


@pytest.mark.parametrize("profile", ["36gb", "36gb-tight", "48gb"])
@pytest.mark.parametrize("level", ["medium", "minimal"])
def test_setup_refuses_them_as_the_default(
    tmp_path: Path, profile: str, level: str
) -> None:
    env, home, _ = _make_fake_env(tmp_path, ram_gib=48, has_splash=True)
    pj = tmp_path / "p.json"
    pj.write_text(json.dumps({"default_thinking_level": level}))
    res = _run(["--profile", profile, "--skip-download", "--profile-json", str(pj)], env)
    assert res.returncode != 0
    assert "must be low|high|xhigh" in res.stderr
    assert not (home / ".local" / "bin" / "omp-qwen4").exists()
