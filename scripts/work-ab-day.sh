#!/bin/bash
# One comparison with one command: stops your own model server, runs work-ab.py, and starts your server
# again. Also after Ctrl-C, a closed window, an error, or when work-ab.py was killed. Options go to `work-ab.py run`.
set -u
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
start="${HOME}/.local/bin/qwen4-splash-start"
stop="${HOME}/.local/bin/qwen4-splash-stop"

ab() { python3 -I -B "${here}/work-ab.py" "$@"; }

for arg in "$@"; do
  case "${arg}" in
    --dry-run | -h | --help)
      ab run "$@"
      exit
      ;;
  esac
done
if [[ ! -x "${start}" || ! -x "${stop}" ]]; then
  echo "STOP: no installed model server was found. Use this instead: python3 -I -B scripts/work-ab.py run" >&2
  exit 1
fi

# First the test server of a killed run has to go: two servers do not fit in memory.
back() {
  # The window may be closed: go on without it. Only HUP is ignored outright, because a server that is
  # started here would inherit that, and it has to obey TERM.
  trap '' HUP
  trap : INT TERM
  echo "The run is over." >&2 2>/dev/null || exec >/dev/null 2>&1
  if ab recover; then
    echo "Starting your own model server again." >&2
    "${start}" >&2 || echo "It did not start. Try: qwen4-splash-start" >&2
  else
    echo "Your own model server is off. When the test server is gone, run: qwen4-splash-start" >&2
  fi
}
trap back EXIT
# work-ab.py gets Ctrl-C or the closed window too, and ends by itself. After a TERM to this script alone,
# the server starts when the run is over.
trap : INT HUP TERM

"${stop}" >&2 || exit 1
ab run "$@"
exit $?
