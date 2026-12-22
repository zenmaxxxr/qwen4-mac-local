"""The thinking level and top_k that omp was given reach the model server."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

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


@pytest.mark.parametrize(
    "args",
    [
        ["--thinking", "medium"],
        ["--thinking=medium"],
        ["--thinking", "MEDIUM"],
        ["--thinking", "minimal"],
        ["--model", f"{MODEL}:medium"],
    ],
)
def test_levels_the_model_does_not_have_are_refused(
    tmp_path: Path, args: list[str]
) -> None:
    env, launcher = _install(tmp_path, "36gb", "none")
    rc, _, err = _launch(launcher, env, *args, "-p", "hi")
    assert rc == 2
    assert "Use low or high" in err
