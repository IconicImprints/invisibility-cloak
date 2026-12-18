#!/bin/bash
APP_DIR="$(cd -- "$(dirname -- "$0")" && pwd)" || exit 1
cd -- "$APP_DIR" || exit 1
if [ ! -x .venv/bin/python ]; then
    echo "Run the setup instructions in README.md first."
    read -r -p "Press Return to close..."
    exit 1
fi
.venv/bin/python -u invisibility_cloak.py "$@"
status=$?
if [ "$status" -ne 0 ]; then
    read -r -p "Press Return to close..."
fi
exit "$status"
