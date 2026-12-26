#!/usr/bin/env bash
#
# Set up gen-ImageEnhancer on Linux (Ubuntu/Debian): finds Python, then runs
# setup_wizard.py, which creates ./venv, installs requirements.txt, asks for
# the settings (conf.env) and downloads the AI models. It is a desktop app, so
# no service or shortcut is installed; start it with venv/bin/python main.py.
#
# Run it from the project folder as your normal user, not with sudo
# (it asks for sudo itself, only for the steps that need it):
#
#   ./install.sh                # set up / update
#   ./install.sh --help         # all options
#
# Safe to run again: your current settings are offered as the defaults.
#
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

if [[ $EUID -eq 0 && -n "${SUDO_USER:-}" ]]; then
    echo "Error: run this as your normal user, without sudo: ./install.sh" >&2
    exit 1
fi

# Newest supported first; keep in sync with MIN_PYTHON / MAX_PYTHON in setup_wizard.py.
PY="${PYTHON:-}"
if [[ -z "$PY" ]]; then
    for candidate in python3.14 python3.13 python3.12 python3.11 python3; do
        if command -v "$candidate" >/dev/null 2>&1; then
            PY="$candidate"
            break
        fi
    done
fi
if [[ -z "$PY" ]]; then
    echo "Error: Python 3 was not found. Install it with:" >&2
    echo "  sudo apt install python3 python3-venv" >&2
    exit 1
fi

exec "$PY" setup_wizard.py "$@"
