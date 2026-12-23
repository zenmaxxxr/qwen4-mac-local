#!/usr/bin/env bash
# One command for a 36 GB Apple-silicon Mac: update this repo, install one
# candidate setup, run a short check and print one table to paste back.
#
#   bash ~/qwen4-mac-local/scripts/laptop-setup.sh          the default
#   bash ~/qwen4-mac-local/scripts/laptop-setup.sh <name>   the one you name
#
# It works with your own user only, on 127.0.0.1 only, and stops only the model
# server it started. See docs/candidate-setup.md. Runs on /bin/bash 3.2.
set -euo pipefail
# No compiled Python files in HOME. "python3 -I" ignores this, so it needs -B too.
export PYTHONDONTWRITEBYTECODE=1

usage() {
  cat <<'EOF'
Usage: laptop-setup.sh [glimmer|thinkingcap] [OPTIONS]

Without a name it installs the default and says which one that is. The default
stops, before it installs, when a measured read speed is low for it.

  --dry-run          Show what the install would do; change nothing
  --check-only       No update and no install: only the check
  --no-update        Do not update this repo first
  --read-speed <n>   Cold read speed in tokens per second, measured by you
  --speed-file <path>
                     A result file of speed-check.py that is not in its own folder
  --measure          Run the speed check before the install (30 minutes or
                       more, on mains power), and set the limits from it. It
                       needs Splash 1.9.1 to be there. If it stops, nothing
                       is installed
  --other-version    With --measure: measure with the Splash version that is
                       there, also when it is not 1.9.1
  --skip-agent       Leave the small coding task out of the check
  -h, --help         Show this help
EOF
}

die() { printf '[ERROR] %s\n' "$*" >&2; exit 1; }
bad_usage() { printf '[ERROR] %s\n' "$*" >&2; usage >&2; exit 2; }
step() { printf '\n== %s ==\n' "$*" >&2; }

# Fast-forward only, no questions, no weaker TLS. Without a network, or with
# local changes in the way, the copy that is here is used, and that is said.
update_repo() {
  local repo="$1" url
  # This variable would win over the option below.
  unset GIT_SSL_NO_VERIFY
  # So would a setting for one address, such as http.https://example.com/.sslVerify.
  url="$(git -C "${repo}" ls-remote --get-url 2>/dev/null || true)"
  if [[ "${url}" == *"://"* ]] \
    && [[ "$(git -C "${repo}" -c http.sslVerify=true config --type=bool --get-urlmatch http.sslVerify "${url}" 2>/dev/null || true)" != true ]]; then
    printf '[WARN] The git settings switch the TLS check off for the address of this repo, so the update was left out. Going on with the copy that is here.\n' >&2
    return 1
  fi
  if ! GIT_TERMINAL_PROMPT=0 git -C "${repo}" -c http.sslVerify=true -c http.lowSpeedLimit=1000 -c http.lowSpeedTime=30 pull --ff-only --quiet; then
    printf '[WARN] The update did not work. Going on with the copy that is here.\n' >&2
    return 1
  fi
}

# Why the install does not go on after a speed check that stopped.
after_a_stop() {
  local here="$1" name="$2" other script
  if python3 -I -B "${here}/candidate_setup.py" fit "${name}"; then
    printf 'After you fixed the reason, run the same command again. You can also leave out --measure: the setup then installs with limits from an assumed speed.'
    return 0
  fi
  for other in glimmer thinkingcap; do
    [[ "${other}" == "${name}" ]] || break
  done
  printf -v script '%q' "${here}/laptop-setup.sh"
  printf '%s does not fit beside what is open: close apps and run the same command again, or install the other one: bash %s %s' "${name}" "${script}" "${other}"
}

# Everything is in one function, so an update that replaces this file while it
# runs cannot change what bash reads next.
main() {
  local here repo name="" dry=0 check_only=0 update=1 measure=0 other_version=0 speed="" file="" agent=1
  local original=("$@")
  here="$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
  repo="$(dirname "${here}")"
  while [[ $# -gt 0 ]]; do
    case "$1" in
      glimmer|thinkingcap)
        [[ -z "${name}" ]] || bad_usage "Give one setup name."
        name="$1"
        ;;
      --dry-run) dry=1 ;;
      --check-only) check_only=1 ;;
      --no-update) update=0 ;;
      --measure) measure=1 ;;
      --other-version) other_version=1 ;;
      --skip-agent) agent=0 ;;
      --read-speed)
        [[ $# -ge 2 ]] || bad_usage "--read-speed needs a number."
        speed="$2"
        shift
        ;;
      --read-speed=*) speed="${1#*=}" ;;
      --speed-file)
        [[ $# -ge 2 && -n "$2" ]] || bad_usage "--speed-file needs a file path."
        file="$2"
        shift
        ;;
      --speed-file=*)
        file="${1#*=}"
        [[ -n "${file}" ]] || bad_usage "--speed-file needs a file path."
        ;;
      -h|--help) usage; exit 0 ;;
      *) bad_usage "Unknown argument. Give one name or none, and options from the list." ;;
    esac
    shift
  done
  if (( check_only == 1 )) && { (( dry == 1 || measure == 1 )) || [[ -n "${speed}${file}" ]]; }; then
    bad_usage "--check-only does not go with --dry-run, --measure, --read-speed or --speed-file."
  fi
  if (( measure == 1 )) && { (( dry == 1 )) || [[ -n "${speed}${file}" ]]; }; then
    bad_usage "--measure does not go with --dry-run, --read-speed or --speed-file."
  fi
  if (( other_version == 1 && measure == 0 )); then
    bad_usage "--other-version goes only with --measure."
  fi

  if (( dry == 0 && check_only == 0 && update == 1 )) && [[ "${LAPTOP_SETUP_UPDATED:-0}" != 1 ]]; then
    step "Update"
    local before after
    before="$(git -C "${repo}" rev-parse HEAD 2>/dev/null || true)"
    if update_repo "${repo}"; then
      after="$(git -C "${repo}" rev-parse HEAD 2>/dev/null || true)"
      if [[ "${before}" != "${after}" ]]; then
        # The new version goes on from here. bash 3.2 stops at an empty list without the ${...+}.
        LAPTOP_SETUP_UPDATED=1 exec bash "${here}/laptop-setup.sh" ${original[@]+"${original[@]}"}
      fi
      printf '[INFO] Up to date.\n' >&2
    fi
  fi

  # Not before the update, which can change the default.
  local setup=(bash "${here}/setup-qwen4-local.sh")
  if [[ -n "${name}" ]]; then
    setup+=(--profile "${name}")
  else
    setup+=(--default-candidate)
    name="$(python3 -I -B "${here}/candidate_setup.py" default)" || die "Cannot read the default setup (it needs python3)."
    printf '[INFO] No name was given, so this is the default: %s\n' "${name}" >&2
  fi
  if [[ -n "${speed}" ]]; then
    setup+=("--read-speed=${speed}")
  fi
  if [[ -n "${file}" ]]; then
    setup+=("--speed-file=${file}")
  fi
  if (( dry == 1 )); then
    exec "${setup[@]}" --install-omp --dry-run
  fi

  if (( check_only == 0 )); then
    # Before a long download: the check at the end needs the port and the memory.
    python3 -I -B "${here}/candidate_check.py" "${name}" --only-look || die "Nothing was installed."

    if (( measure == 1 )); then
      # What would stop the install is said before the long run, not after it. An old
      # result of the speed check plays no part: it is measured again now.
      "${setup[@]}" --install-omp --dry-run --ignore-result >/dev/null || die "Nothing was measured and nothing was installed."
      # First: it looks at power, memory and the Splash version before it downloads, and
      # an old result that says "did not fit" would stop the install. The install then
      # finds the files and the new result by itself.
      step "Measure the read speed"
      local speed_check=(python3 -I -B "${here}/speed-check.py" --only "${name}" --yes)
      if (( other_version == 1 )); then
        speed_check+=(--other-version)
      fi
      "${speed_check[@]}" || die "The speed check stopped (see above). Nothing was installed. $(after_a_stop "${here}" "${name}")"
    fi

    step "Install ${name}"
    "${setup[@]}" --install-omp || die "The install stopped (see above)."
  fi

  step "Check ${name}"
  local check=(python3 -I -B "${here}/candidate_check.py" "${name}")
  if (( agent == 0 )); then
    check+=(--skip-agent)
  fi
  exec "${check[@]}"
}

main "$@"
