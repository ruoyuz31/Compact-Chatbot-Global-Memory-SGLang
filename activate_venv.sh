#!/bin/bash

# Quick activation script for the virtual environment
# Usage: source activate_venv.sh

VENV_PATH=".venv"

if [ ! -d "$VENV_PATH" ]; then
    echo "❌ Virtual environment not found at $VENV_PATH"
    echo "Run ./setup_venv.sh first to create it"
    return 1
fi

echo "Activating virtual environment..."
source "$VENV_PATH/bin/activate"

echo "✅ Virtual environment activated!"
echo "Python: $(which python)"
echo "To deactivate, run: deactivate"
