"""Isolated, zero-GPU tests for scripts/setup-qwen4-local.sh and docs/work-laptop-setup.md."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "setup-qwen4-local.sh"
DOC = REPO_ROOT / "docs" / "work-laptop-setup.md"
TEST_FILE = Path(__file__).resolve()

BASE_REPO = "mlx-community/Qwen4-35B-A3B-oQ4e-mtp"
DRAFT_REPO = "incoai/Qwen4-35B-A3B-DFlash2"
MANIFEST_BEGIN = "# BEGIN PINNED MODEL MANIFEST"
MANIFEST_END = "# END PINNED MODEL MANIFEST"

# Tiny stand-ins for the real weights. Tests that need the sha256 check to pass
# run a copy of the script whose manifest block lists these files instead; the
# production script has no switch to replace or skip its manifest.
FAKE_MODEL_FILES: dict[str, dict[str, bytes]] = {
    "base": {
        "config.json": b'{"model_type": "fake-qwen4"}\n',
        "tokenization_qwen4.py": b"# fake remote code\n",
        "model-00001-of-00001.safetensors": b"BASE-WEIGHTS-" * 64,
    },
    "draft": {
        "config.json": b'{"model_type": "fake-dflash2"}\n',
        "model.safetensors": b"DRAFT-WEIGHTS-" * 64,
    },
}


def _write_exe(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _manifest_rows(files: dict[str, dict[str, bytes]]) -> str:
    rows = []
    for tag, entries in files.items():
        for rel, data in sorted(entries.items()):
            rows.append(f"{tag}|{rel}|{len(data)}|{hashlib.sha256(data).hexdigest()}")
    return "\n".join(rows)


def _patched_script(
    tmp_path: Path, files: dict[str, dict[str, bytes]] | None = None
) -> Path:
    """Copy of the script whose sha256 manifest lists the tiny fake model files.

    If the script has no manifest block (the b61f13d base), the copy is unchanged.
    """
    text = SCRIPT.read_text(encoding="utf-8")
    if MANIFEST_BEGIN in text and MANIFEST_END in text:
        head, rest = text.split(MANIFEST_BEGIN, 1)
        _, tail = rest.split(MANIFEST_END, 1)
        block = (
            f"{MANIFEST_BEGIN}\nmodel_manifest() {{\n  cat <<'MANIFEST'\n"
            f"{_manifest_rows(files or FAKE_MODEL_FILES)}\nMANIFEST\n}}\n{MANIFEST_END}"
        )
        text = head + block + tail
    out = tmp_path / "patched-setup-qwen4-local.sh"
    out.write_text(text, encoding="utf-8")
    out.chmod(0o755)
    return out


def _write_model_fixtures(root: Path, files: dict[str, dict[str, bytes]]) -> Path:
    for tag, entries in files.items():
        for rel, data in entries.items():
            dest = root / tag / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
    return root


def _make_fake_env(
    tmp_path: Path,
    *,
    os_name: str = "Darwin",
    arch: str = "arm64",
    macos_ver: str = "26.1",
    ram_gib: int = 48,
    avail_ssd_gib: int = 120,
    vm_avail_gib: int = 30,
    swap_before_mb: float = 0.0,
    swap_after_mb: float = 0.0,
    has_splash: bool = False,
    splash_version: str = "Splash 1.9.1",
    curl_script: str | None = None,
    model_files: dict[str, dict[str, bytes]] | None = None,
    hf_exit: int = 0,
    hf_extra: str = "",
) -> tuple[dict[str, str], Path, Path]:
    """Build an isolated HOME + fake PATH environment with shims for OS/CLI tools."""
    fake_home = tmp_path / "home_unique_user_xyz"
    fake_home.mkdir(parents=True, exist_ok=True)
    fake_bin = tmp_path / "fakebin"
    fake_bin.mkdir(parents=True, exist_ok=True)
    log_file = tmp_path / "calls.log"
    log_file.write_text("", encoding="utf-8")

    # Ensure python3 points at the active interpreter (works cleanly on macOS and Linux CI)
    _write_exe(
        fake_bin / "python3", f'#!/usr/bin/env bash\nexec "{sys.executable}" "$@"\n'
    )

    _write_exe(
        fake_bin / "uname",
        f"""#!/usr/bin/env bash
case "${{1:-}}" in
  -s) printf '%s\\n' "{os_name}" ;;
  -m) printf '%s\\n' "{arch}" ;;
  *)  printf '%s %s\\n' "{os_name}" "{arch}" ;;
esac
""",
    )

    _write_exe(
        fake_bin / "sw_vers",
        f"""#!/usr/bin/env bash
if [[ "${{1:-}}" == "-productVersion" ]]; then
  printf '%s\\n' "{macos_ver}"
else
  printf 'ProductName:\\tmacOS\\nProductVersion:\\t%s\\n' "{macos_ver}"
fi
""",
    )

    ram_bytes = ram_gib * 1024 * 1024 * 1024
    swap_counter = tmp_path / "swap_count"
    swap_counter.write_text("0", encoding="utf-8")
    _write_exe(
        fake_bin / "sysctl",
        f"""#!/usr/bin/env bash
if [[ "${{1:-}}" == "-n" && "${{2:-}}" == "hw.memsize" ]]; then
  printf '%s\\n' "{ram_bytes}"
  exit 0
fi
if [[ "${{1:-}}" == "vm.swapusage" ]]; then
  c=$(cat "{swap_counter}")
  c=$((c + 1))
  printf '%s' "$c" > "{swap_counter}"
  if (( c == 1 )); then
    printf 'vm.swapusage: total = 1024.00M  used = {swap_before_mb:.2f}M  free = 1024.00M  (encrypted)\\n'
  else
    printf 'vm.swapusage: total = 1024.00M  used = {swap_after_mb:.2f}M  free = 1024.00M  (encrypted)\\n'
  fi
  exit 0
fi
exit 1
""",
    )

    avail_kb = avail_ssd_gib * 1024 * 1024
    _write_exe(
        fake_bin / "df",
        f"""#!/usr/bin/env bash
printf 'Filesystem 1024-blocks Used Available Capacity Mounted on\\n'
printf '/dev/disk3s1 500000000 100000000 %s 25%% /\\n' "{avail_kb}"
""",
    )

    # 16384-byte pages: 65536 pages = 1 GiB
    free_pages = vm_avail_gib * 65536
    _write_exe(
        fake_bin / "vm_stat",
        f"""#!/usr/bin/env bash
cat <<'VM'
Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                             {free_pages}.
Pages active:                           200000.
Pages inactive:                         0.
Pages speculative:                      0.
Pages purgeable:                        0.
VM
""",
    )

    _write_exe(
        fake_bin / "brew",
        f"""#!/usr/bin/env bash
printf 'brew %s\\n' "$*" >> "{log_file}"
if [[ "${{1:-}}" == "install" ]]; then
  cat > "{fake_bin}/splash" <<'SP'
#!/usr/bin/env bash
if [[ "${{1:-}}" == "--version" ]]; then
  printf '%s\\n' "{splash_version}"
fi
exit 0
SP
  chmod +x "{fake_bin}/splash"
fi
exit 0
""",
    )

    if has_splash:
        _write_exe(
            fake_bin / "splash",
            f"""#!/usr/bin/env bash
if [[ "${{1:-}}" == "--version" ]]; then
  printf '%s\\n' "{splash_version}"
  exit 0
fi
exit 0
""",
        )

    # Fake downloader: logs its args and the network env it was given, then
    # copies the tiny fixture model files into --local-dir.
    fixtures = _write_model_fixtures(
        tmp_path / "hf-fixtures", model_files or FAKE_MODEL_FILES
    )
    env_log = tmp_path / "hf-env.log"
    _write_exe(
        fake_bin / "hf",
        f"""#!/usr/bin/env bash
printf 'hf %s\\n' "$*" >> "{log_file}"
for v in HTTPS_PROXY https_proxy HTTP_PROXY NO_PROXY no_proxy SSL_CERT_FILE REQUESTS_CA_BUNDLE \\
         CURL_CA_BUNDLE HF_ENDPOINT HF_HUB_DISABLE_TELEMETRY HF_TOKEN; do
  if printenv "$v" >/dev/null 2>&1; then printf '%s=%s\\n' "$v" "$(printenv "$v")" >> "{env_log}"; fi
done
{hf_extra}
repo="${{2:-}}"
dest=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --local-dir) dest="$2"; shift 2 ;;
    *) shift ;;
  esac
done
case "$repo" in
  {BASE_REPO}) tag=base ;;
  {DRAFT_REPO}) tag=draft ;;
  *) echo "unexpected repo $repo" >&2; exit 3 ;;
esac
mkdir -p "$dest"
cp -R "{fixtures}/$tag/." "$dest/"
exit {hf_exit}
""",
    )

    if curl_script is not None:
        _write_exe(fake_bin / "curl", curl_script)
    else:
        _write_exe(
            fake_bin / "curl",
            f"""#!/usr/bin/env bash
printf 'curl %s\\n' "$*" >> "{log_file}"
exit 1
""",
        )

    env = {
        "HOME": str(fake_home),
        "PATH": f"{fake_bin}:/usr/bin:/bin",
        "TERM": "xterm-256color",
    }
    return env, fake_home, log_file


def _run(
    args: list[str],
    env: dict[str, str],
    *,
    cwd: Path | None = None,
    script: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(script or SCRIPT), *args],
        env=env,
        cwd=str(cwd) if cwd is not None else None,
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )


def test_script_syntax_and_executable() -> None:
    assert SCRIPT.exists()
    assert os.access(SCRIPT, os.X_OK), "setup-qwen4-local.sh must be executable"
    res = subprocess.run(
        ["bash", "-n", str(SCRIPT)], text=True, capture_output=True, check=False
    )
    assert res.returncode == 0, res.stderr


def test_help_and_bad_args(tmp_path: Path) -> None:
    env, _, _ = _make_fake_env(tmp_path)
    res = _run(["--help"], env)
    assert res.returncode == 0
    assert "mlx-community/Qwen4-35B-A3B-oQ4e-mtp" in res.stdout
    assert "incoai/Qwen4-35B-A3B-DFlash2" in res.stdout
    assert "--profile" in res.stdout
    assert "--profile-json" in res.stdout
    assert "--self-test" in res.stdout

    bad_flag = _run(["--not-a-real-flag"], env)
    assert bad_flag.returncode == 2

    bad_profile = _run(["--profile", "16gb"], env)
    assert bad_profile.returncode == 2


def test_model_dir_normalization_and_injection_rejection(tmp_path: Path) -> None:
    env, fake_home, _ = _make_fake_env(tmp_path, ram_gib=36)

    # Empty --model-dir fails
    r_empty = _run(["--model-dir=", "--dry-run"], env)
    assert r_empty.returncode != 0
    assert "empty" in r_empty.stderr.lower()

    # Shell injection characters rejected
    for bad in (
        "/tmp/a$(id)",
        "/tmp/foo}bar",
        '/tmp/foo"bar',
        "/tmp/foo`id`",
        "/tmp/a/../b",
    ):
        r_bad = _run(["--model-dir", bad, "--dry-run"], env)
        assert r_bad.returncode != 0, f"Expected failure for bad --model-dir={bad!r}"

    # Tilde expands to $HOME
    r_tilde = _run(["--model-dir=~/custom-models/", "--dry-run"], env)
    assert r_tilde.returncode == 0, r_tilde.stderr
    assert f"Model directory       : {fake_home}/custom-models\n" in r_tilde.stdout

    # Relative path becomes absolute against cwd
    r_rel = _run(["--model-dir", "rel-models/", "--dry-run"], env, cwd=tmp_path)
    assert r_rel.returncode == 0, r_rel.stderr
    assert f"Model directory       : {tmp_path}/rel-models\n" in r_rel.stdout


@pytest.mark.parametrize(
    ("ram_gib", "cli_profile", "expected_profile", "expected_ctx", "expected_inflight"),
    [
        (36, "auto", "36gb-tight", "262144", "4"),
        (36, "36gb", "36gb", "262144", "1"),
        (48, "auto", "48gb", "524288", "4"),
        (64, "36gb", "36gb", "262144", "1"),
        (48, "48gb", "48gb", "524288", "4"),
    ],
)
def test_dry_run_profiles(
    tmp_path: Path,
    ram_gib: int,
    cli_profile: str,
    expected_profile: str,
    expected_ctx: str,
    expected_inflight: str,
) -> None:
    env, fake_home, log_file = _make_fake_env(tmp_path, ram_gib=ram_gib)
    res = _run(["--profile", cli_profile, "--dry-run"], env)
    assert res.returncode == 0, res.stderr
    assert "DRY-RUN PLAN" in res.stdout
    assert f"Profile               : {expected_profile}" in res.stdout
    assert f"--max-context {expected_ctx}" in res.stdout
    assert f"--max-concurrent-requests {expected_inflight} " in res.stdout
    assert "maxInFlightRequests=none" in res.stdout
    assert "127.0.0.1:18096" in res.stdout
    assert "0.0.0.0" not in res.stdout
    # Dry-run must not write files or invoke brew/hf
    assert not (fake_home / ".local" / "bin" / "qwen4-splash-start").exists()
    assert not (fake_home / ".omp" / "agent" / "local.yml").exists()
    assert log_file.read_text(encoding="utf-8") == ""


def test_profile_json_override_and_validation(tmp_path: Path) -> None:
    env, fake_home, _ = _make_fake_env(tmp_path, ram_gib=36)
    profile_path = tmp_path / "winning_base_profile.json"
    profile_path.write_text(
        json.dumps(
            {
                "default_thinking_level": "low",
                "compaction": {"thresholdTokens": 90000, "keepRecentTokens": 16000},
                "sampling": {"temperature": 0.8, "top_p": 0.9, "top_k": 40},
                "port": 18100,
                "profiles": {
                    "36gb-tight": {
                        "max_context": 196608,
                        "max_in_flight_requests": 2,
                        "preserve_thinking": False,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    res = _run(
        ["--profile", "auto", "--profile-json", str(profile_path), "--dry-run"], env
    )
    assert res.returncode == 0, res.stderr
    assert "--max-context 196608" in res.stdout
    assert "--max-concurrent-requests 2 " in res.stdout
    assert "maxInFlightRequests=none" in res.stdout
    assert "defaultThinkingLevel=low" in res.stdout
    assert "compaction.thresholdTokens=90000" in res.stdout
    assert "keepRecentTokens=16000" in res.stdout
    assert "temperature=0.8, top_p=0.9, top_k=40" in res.stdout
    assert "http://127.0.0.1:18100" in res.stdout

    # Reject non-loopback host in profile JSON
    bad_host_json = tmp_path / "bad_host.json"
    bad_host_json.write_text(json.dumps({"host": "0.0.0.0"}), encoding="utf-8")
    res_bad = _run(["--profile-json", str(bad_host_json), "--dry-run"], env)
    assert res_bad.returncode != 0
    assert "loopback" in res_bad.stderr.lower()

    # Cross-field validation: max_tokens >= max_context
    bad_cross1 = tmp_path / "bad_cross1.json"
    bad_cross1.write_text(
        json.dumps({"max_context": 32768, "max_tokens": 32768}), encoding="utf-8"
    )
    r_c1 = _run(["--profile-json", str(bad_cross1), "--dry-run"], env)
    assert r_c1.returncode != 0
    assert "max_tokens" in r_c1.stderr

    # Cross-field validation: keep_recent_tokens >= compaction_threshold_tokens
    bad_cross2 = tmp_path / "bad_cross2.json"
    bad_cross2.write_text(
        json.dumps({"compaction_threshold_tokens": 20000, "keep_recent_tokens": 20000}),
        encoding="utf-8",
    )
    r_c2 = _run(["--profile-json", str(bad_cross2), "--dry-run"], env)
    assert r_c2.returncode != 0
    assert "keep_recent_tokens" in r_c2.stderr

    # Cross-field validation: compaction_threshold_tokens > max_context
    bad_cross3 = tmp_path / "bad_cross3.json"
    bad_cross3.write_text(
        json.dumps({"max_context": 65536, "compaction_threshold_tokens": 100000}),
        encoding="utf-8",
    )
    r_c3 = _run(["--profile-json", str(bad_cross3), "--dry-run"], env)
    assert r_c3.returncode != 0
    assert "compaction_threshold_tokens" in r_c3.stderr

    # Reject missing profile JSON
    res_missing = _run(
        ["--profile-json", str(tmp_path / "nope.json"), "--dry-run"], env
    )
    assert res_missing.returncode != 0
    assert not (fake_home / ".omp").exists()


@pytest.mark.parametrize(
    ("profile", "ram_gib", "expected_ctx", "expected_inflight", "expected_task_conc"),
    [
        ("36gb", 36, "262144", "1", "1"),
        ("48gb", 48, "524288", "4", "3"),
    ],
)
def test_full_mocked_install_and_generated_files(
    tmp_path: Path,
    profile: str,
    ram_gib: int,
    expected_ctx: str,
    expected_inflight: str,
    expected_task_conc: str,
) -> None:
    env, fake_home, log_file = _make_fake_env(
        tmp_path, ram_gib=ram_gib, has_splash=False
    )
    script = _patched_script(tmp_path)
    res = _run(["--profile", profile], env, script=script)
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert "sha256 OK" in res.stderr

    calls = log_file.read_text(encoding="utf-8")
    assert "brew install incoai/tap/splash" in calls
    assert (
        "hf download mlx-community/Qwen4-35B-A3B-oQ4e-mtp"
        " --revision b2ba2a33a33b9885ec2795ad418bcf54735499d1 --local-dir" in calls
    )
    assert (
        "hf download incoai/Qwen4-35B-A3B-DFlash2"
        " --revision c5a9152602aa9af9165e518f1df3aa09688217fe --local-dir" in calls
    )
    # Never downloads LoRAs or Glimmer
    assert "lora" not in calls.lower()
    assert "glimmer" not in calls.lower()

    start_sh = fake_home / ".local" / "bin" / "qwen4-splash-start"
    stop_sh = fake_home / ".local" / "bin" / "qwen4-splash-stop"
    omp_bin = fake_home / ".local" / "bin" / "omp-qwen4"
    ext_ts = fake_home / ".config" / "qwen4-splash" / "omp" / "local-splash.ts"
    local_yml = fake_home / ".config" / "qwen4-splash" / "omp" / "local.yml"

    for path in (start_sh, stop_sh, omp_bin, ext_ts, local_yml):
        assert path.exists(), f"Missing generated file: {path}"
    # Nothing is written under ~/.omp (other omp setups stay as they are)
    assert not (fake_home / ".omp").exists()

    for exe in (start_sh, stop_sh, omp_bin):
        assert os.access(exe, os.X_OK), f"Not executable: {exe}"
        syntax = subprocess.run(
            ["bash", "-n", str(exe)], text=True, capture_output=True, check=False
        )
        assert syntax.returncode == 0, f"bash -n failed for {exe}: {syntax.stderr}"

    start_txt = start_sh.read_text(encoding="utf-8")
    assert 'HOST="127.0.0.1"' in start_txt
    assert "0.0.0.0" not in start_txt
    assert "--noproxy '127.0.0.1,localhost'" in start_txt
    assert "--language-only" in start_txt
    # qwen4 v1 winning profile (2026-12-21; the paired bench kept it default)
    assert '--kv-format "int8"' in start_txt
    assert '--activations "auto"' in start_txt
    assert "--no-webui" in start_txt
    assert "--persistent-cache" in start_txt
    assert '--strict-thinking "auto"' in start_txt
    cache_disk, max_memory = ("12G", "25G") if profile == "36gb" else ("16G", "34G")
    assert f'--max-cache-disk "{cache_disk}"' in start_txt
    assert f'--max-memory "{max_memory}"' in start_txt
    assert f'--max-context "{expected_ctx}"' in start_txt
    assert f'--max-concurrent-requests "{expected_inflight}"' in start_txt
    assert '--model "local/qwen4-35b-a3b"' in start_txt
    assert "${HOME}/local-llm-lab/models" in start_txt

    ext_txt = ext_ts.read_text(encoding="utf-8")
    assert "http://127.0.0.1:18096/v1" in ext_txt
    assert 'registerProvider("splash"' in ext_txt
    assert 'id: "local/qwen4-35b-a3b"' in ext_txt
    assert "import " not in ext_txt.split("export default")[0].replace("imports", "")
    assert "streamSimple" not in ext_txt
    assert "const PRESERVE_THINKING = true;" in ext_txt
    assert "replayReasoningContent: PRESERVE_THINKING," in ext_txt
    assert f"contextWindow: {expected_ctx}" in ext_txt
    assert "0.0.0.0" not in ext_txt

    yml_txt = local_yml.read_text(encoding="utf-8")
    assert "default: splash/local/qwen4-35b-a3b:high" in yml_txt
    assert "defaultThinkingLevel: high" in yml_txt
    assert 'cacheWarming: "off"' in yml_txt
    assert "maxInFlightRequests" not in yml_txt
    assert f"maxConcurrency: {expected_task_conc}" in yml_txt
    assert "  workerThreads: 0\n" in yml_txt
    assert '\nmemory:\n  backend: "off"\n' in yml_txt
    assert "thresholdTokens: 100000" in yml_txt
    assert "keepRecentTokens: 20000" in yml_txt

    omp_txt = omp_bin.read_text(encoding="utf-8")
    assert "NO_PROXY=" in omp_txt
    assert "no_proxy=" in omp_txt
    assert 'QWEN4_OMP_DIR="${HOME}/.config/qwen4-splash/omp"' in omp_txt
    assert (
        'OMP_ARGS=(--thinking high --config "${QWEN4_OMP_DIR}/local.yml"'
        ' --extension "${QWEN4_OMP_DIR}/local-splash.ts")' in omp_txt
    )
    assert 'exec omp "${COMMAND}" "${OMP_ARGS[@]}" ${args[@]+"${args[@]}"}' in omp_txt

    # Ensure zero hardcoded personal usernames or host home paths in any generated file
    for path in (start_sh, stop_sh, omp_bin, ext_ts, local_yml):
        content = path.read_text(encoding="utf-8")
        assert str(fake_home) not in content, f"Hardcoded HOME path leaked into {path}"
        assert "home_unique_user_xyz" not in content, f"Username leaked into {path}"
        assert "/Users/" not in content, f"Hardcoded /Users/ path leaked into {path}"

    # Re-running with the same settings changes nothing and makes no backups
    backup_dir = fake_home / ".local" / "state" / "qwen4-splash" / "backups"
    res2 = _run(["--profile", profile, "--skip-download"], env, script=script)
    assert res2.returncode == 0, res2.stderr
    assert "Unchanged" in res2.stdout
    assert not list(backup_dir.glob("*.bak.*"))

    # Re-running with other settings backs up our old files before replacing them
    other = "48gb" if profile == "36gb" else "36gb"
    res3 = _run(["--profile", other, "--skip-download"], env, script=script)
    assert res3.returncode == 0, res3.stderr
    assert len(list(backup_dir.glob("local.yml.bak.*"))) == 1
    assert not list(ext_ts.parent.glob("*.bak.*"))
    assert not (fake_home / ".omp").exists()


def test_generated_start_stop_lifecycle(tmp_path: Path) -> None:
    """Exercise generated qwen4-splash-start and qwen4-splash-stop with fake splash + curl."""
    env, fake_home, _ = _make_fake_env(tmp_path, ram_gib=36, has_splash=True)
    res = _run(["--profile", "36gb", "--skip-download"], env)
    assert res.returncode == 0, res.stderr

    # Create fake model dirs and a fake splash that stays alive until SIGTERM
    base_dir = fake_home / "local-llm-lab" / "models" / "Qwen4-35B-A3B-oQ4e-mtp"
    draft_dir = fake_home / "local-llm-lab" / "models" / "Qwen4-35B-A3B-DFlash2"
    base_dir.mkdir(parents=True, exist_ok=True)
    draft_dir.mkdir(parents=True, exist_ok=True)

    fake_bin = tmp_path / "fakebin"
    # The fake server "listens" (marker file) only while it runs, so the
    # start script's check for another server on the port sees a free port.
    listening = tmp_path / "listening"
    _write_exe(
        fake_bin / "splash",
        f"""#!/usr/bin/env bash
if [[ "${{1:-}}" == "--version" ]]; then
  echo "Splash 1.9.1"
  exit 0
fi
trap 'rm -f "{listening}"; exit 0' TERM INT
touch "{listening}"
sleep 30 &
wait $!
""",
    )
    _write_exe(
        fake_bin / "curl",
        f"""#!/usr/bin/env bash
[[ -f "{listening}" ]] || exit 7
echo '{{"data":[{{"id":"local/qwen4-35b-a3b"}}]}}'
exit 0
""",
    )

    start_sh = fake_home / ".local" / "bin" / "qwen4-splash-start"
    stop_sh = fake_home / ".local" / "bin" / "qwen4-splash-stop"
    pid_file = fake_home / ".local" / "state" / "qwen4-splash" / "splash.pid"

    # 1. Start succeeds and records PID
    r_start = subprocess.run(
        [str(start_sh)], env=env, text=True, capture_output=True, timeout=15
    )
    assert r_start.returncode == 0, f"stdout={r_start.stdout}\nstderr={r_start.stderr}"
    assert "Splash ready" in r_start.stdout
    assert pid_file.exists()

    # 2. Second start detects already-running process
    r_again = subprocess.run(
        [str(start_sh)], env=env, text=True, capture_output=True, timeout=15
    )
    assert r_again.returncode == 0, r_again.stderr
    assert "already running" in r_again.stdout

    # 3. Stop cleanly terminates process and removes PID file
    r_stop = subprocess.run(
        [str(stop_sh)], env=env, text=True, capture_output=True, timeout=15
    )
    assert r_stop.returncode == 0, r_stop.stderr
    assert "stopped" in r_stop.stdout.lower()
    assert not pid_file.exists()

    # 4. Stale PID file is removed safely without error
    pid_file.write_text("999999\n", encoding="utf-8")
    r_stale = subprocess.run(
        [str(stop_sh)], env=env, text=True, capture_output=True, timeout=15
    )
    assert r_stale.returncode == 0
    assert not pid_file.exists()


def test_preflight_failures_version_and_headroom_warning(tmp_path: Path) -> None:
    # 1. RAM < 32 GiB fails clearly
    env_low_ram, _, _ = _make_fake_env(tmp_path / "lowram", ram_gib=24)
    res = _run(["--dry-run"], env_low_ram)
    assert res.returncode != 0
    assert "32 GiB" in res.stderr

    # 2. Free SSD < 45 GiB fails unless --skip-download
    env_low_ssd, _, _ = _make_fake_env(
        tmp_path / "lowssd", ram_gib=36, avail_ssd_gib=30
    )
    res_ssd = _run(["--dry-run"], env_low_ssd)
    assert res_ssd.returncode != 0
    assert "45 GiB" in res_ssd.stderr

    res_skip = _run(["--dry-run", "--skip-download"], env_low_ssd)
    assert res_skip.returncode == 0, res_skip.stderr

    # 3. macOS < 26 fails
    env_old_os, _, _ = _make_fake_env(tmp_path / "oldos", macos_ver="15.5")
    res_os = _run(["--dry-run"], env_old_os)
    assert res_os.returncode != 0
    assert "26" in res_os.stderr

    # 4. Non-arm64 fails
    env_x86, _, _ = _make_fake_env(tmp_path / "x86", arch="x86_64")
    res_arch = _run(["--dry-run"], env_x86)
    assert res_arch.returncode != 0
    assert "arm64" in res_arch.stderr

    # 5. Old Splash version (< 1.9.1) fails with upgrade hint
    env_old_splash, _, _ = _make_fake_env(
        tmp_path / "oldsplash",
        ram_gib=36,
        has_splash=True,
        splash_version="Splash 1.7.3",
    )
    res_ver = _run(["--skip-download"], env_old_splash)
    assert res_ver.returncode != 0
    assert "1.9.1" in res_ver.stderr

    # 6. 36 GB Mac with <24 GiB available warns clearly without failing
    env_tight, _, _ = _make_fake_env(tmp_path / "tight", ram_gib=36, vm_avail_gib=18)
    res_tight = _run(["--dry-run"], env_tight)
    assert res_tight.returncode == 0, res_tight.stderr
    assert "[WARN]" in res_tight.stderr
    assert "24 GiB" in res_tight.stderr


def _build_mock_curl(
    *,
    models_ok: bool = True,
    tool_ok: bool = True,
    python_code: str = "```python\ndef sum_even_squares(nums: list[int]) -> int:\n    return sum(x * x for x in nums if x % 2 == 0)\n```",
    expected_port: int = 18096,
) -> str:
    models_body = (
        json.dumps({"data": [{"id": "local/qwen4-35b-a3b"}]})
        if models_ok
        else json.dumps({"data": [{"id": "other/model"}]})
    )
    tool_body = (
        json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "add_numbers",
                                        "arguments": json.dumps({"a": 17, "b": 25}),
                                    },
                                }
                            ]
                        }
                    }
                ]
            }
        )
        if tool_ok
        else json.dumps({"choices": [{"message": {"content": "42"}}]})
    )
    py_body = json.dumps(
        {
            "choices": [{"message": {"content": python_code}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 48},
            "timings": {"prompt_per_second": 2450.5, "predicted_per_second": 148.2},
        }
    )

    return f"""#!/usr/bin/env bash
url=""
data=""
saw_noproxy=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --noproxy) saw_noproxy=1; shift 2 ;;
    -d|--data) data="$2"; shift 2 ;;
    http://*|https://*) url="$1"; shift ;;
    *) shift ;;
  esac
done

if (( saw_noproxy == 0 )); then
  echo "missing --noproxy flag" >&2
  exit 1
fi

if [[ "$url" != "http://127.0.0.1:{expected_port}/"* ]]; then
  echo "unexpected URL: $url" >&2
  exit 1
fi

if [[ "$url" == *"/v1/models" ]]; then
  cat <<'JSON'
{models_body}
JSON
  exit 0
fi

if [[ "$url" == *"/v1/chat/completions" ]]; then
  if [[ "$data" == *"add_numbers"* ]]; then
    cat <<'JSON'
{tool_body}
JSON
    exit 0
  fi
  cat <<'JSON'
{py_body}
JSON
  exit 0
fi

exit 1
"""


def test_self_test_pass_and_port_override(tmp_path: Path) -> None:
    env, _, _ = _make_fake_env(
        tmp_path / "default_port",
        swap_before_mb=12.0,
        swap_after_mb=12.0,
        curl_script=_build_mock_curl(models_ok=True, tool_ok=True, expected_port=18096),
    )
    res = _run(["--self-test"], env)
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert "1. /v1/models         : PASS" in res.stdout
    assert "2. Live tool-call     : PASS" in res.stdout
    assert "3. Python coding check: PASS" in res.stdout
    assert "2450.5 tok/s" in res.stdout
    assert "148.2 tok/s" in res.stdout
    assert "+0.00 MiB" in res.stdout
    assert "OVERALL               : PASS" in res.stdout

    # Honor QWEN4_SPLASH_PORT env override
    env_p, _, _ = _make_fake_env(
        tmp_path / "custom_port",
        curl_script=_build_mock_curl(models_ok=True, tool_ok=True, expected_port=18097),
    )
    env_p["QWEN4_SPLASH_PORT"] = "18097"
    res_p = _run(["--self-test"], env_p)
    assert res_p.returncode == 0, f"stdout={res_p.stdout}\nstderr={res_p.stderr}"
    assert "http://127.0.0.1:18097" in res_p.stdout


def test_self_test_fail_paths(tmp_path: Path) -> None:
    # 1. Wrong model in /v1/models
    env1, _, _ = _make_fake_env(
        tmp_path / "mfail", curl_script=_build_mock_curl(models_ok=False)
    )
    r1 = _run(["--self-test"], env1)
    assert r1.returncode == 1
    assert "1. /v1/models         : FAIL" in r1.stdout
    assert "OVERALL               : FAIL" in r1.stdout

    # 2. Missing tool_calls
    env2, _, _ = _make_fake_env(
        tmp_path / "tfail", curl_script=_build_mock_curl(tool_ok=False)
    )
    r2 = _run(["--self-test"], env2)
    assert r2.returncode == 1
    assert "2. Live tool-call     : FAIL" in r2.stdout
    assert "OVERALL               : FAIL" in r2.stdout

    # 3. Wrong Python implementation
    bad_code = "def sum_even_squares(nums):\n    return 0\n"
    env3, _, _ = _make_fake_env(
        tmp_path / "pfail", curl_script=_build_mock_curl(python_code=bad_code)
    )
    r3 = _run(["--self-test"], env3)
    assert r3.returncode == 1
    assert "3. Python coding check: FAIL" in r3.stdout
    assert "OVERALL               : FAIL" in r3.stdout

    # 4. Unsafe import in generated Python code must be rejected by AST guard
    unsafe_code = "import os\ndef sum_even_squares(nums):\n    return sum(x*x for x in nums if x%2==0)\n"
    env4, _, _ = _make_fake_env(
        tmp_path / "unsafe", curl_script=_build_mock_curl(python_code=unsafe_code)
    )
    r4 = _run(["--self-test"], env4)
    assert r4.returncode == 1
    assert "Disallowed AST node" in r4.stdout
    assert "OVERALL               : FAIL" in r4.stdout

    # 5. Infinite loop in generated Python code must time out cleanly instead of hanging
    loop_code = "def sum_even_squares(nums):\n    while True:\n        pass\n"
    env5, _, _ = _make_fake_env(
        tmp_path / "loop", curl_script=_build_mock_curl(python_code=loop_code)
    )
    r5 = _run(["--self-test"], env5)
    assert r5.returncode == 1
    assert "3. Python coding check: FAIL" in r5.stdout
    assert "Execution error" in r5.stdout
    assert "OVERALL               : FAIL" in r5.stdout


def test_deliverables_have_no_personal_data_or_open_bind() -> None:
    current_user = os.environ.get("USER", "")
    tailnet_re = re.compile(r"[A-Za-z0-9-]+\.ts" + r"\.net")
    email_re = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    for path in (SCRIPT, DOC, TEST_FILE):
        text = path.read_text(encoding="utf-8")
        assert not tailnet_re.search(text), f"Private tailnet hostname in {path}"
        assert not email_re.search(text), f"Email address found in {path}"
        if current_user:
            assert f"/home/{current_user}" not in text, (
                f"Personal /home path leaked in {path}"
            )
            assert f"/Users/{current_user}" not in text, (
                f"Personal /Users path leaked in {path}"
            )
    for path in (SCRIPT, DOC):
        text = path.read_text(encoding="utf-8")
        assert "/Users/" not in text, f"Personal /Users/ path in {path}"
        assert "0.0.0.0" not in text, f"Open bind 0.0.0.0 found in {path}"
    assert 'HOST="127.0.0.1"' in SCRIPT.read_text(encoding="utf-8")
