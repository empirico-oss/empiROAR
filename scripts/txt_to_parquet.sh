#!/bin/bash

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$( cd "$SCRIPT_DIR/.." && pwd )"
VENV="$PROJECT_ROOT/jupyterlab-env"

if [ -z "$1" ]; then
    echo "Usage: $0 <input_txt_file>"
    exit 1
fi

PYTHON_BIN="python3"

if [ -d "$VENV" ] && [ -f "$VENV/bin/python3" ]; then
    echo "Using virtual environment at $VENV"
    PYTHON_BIN="$VENV/bin/python3"
else
    echo "Using system python3"
fi

"$PYTHON_BIN" "$SCRIPT_DIR/txt_to_parquet.py" "$@"

