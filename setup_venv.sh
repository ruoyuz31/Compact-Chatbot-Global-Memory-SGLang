#!/bin/bash

# Setup UV Virtual Environment for Qwen3-OmniRAG
# This script creates and configures a virtual environment using uv

set -e  # Exit on error

echo "=========================================="
echo "Setting up UV Virtual Environment"
echo "=========================================="

# Install uv if not already installed
if ! command -v uv &> /dev/null; then
    echo "📦 Installing uv..."
    pip install uv
else
    echo "✓ uv is already installed"
fi

# Create virtual environment
VENV_PATH=".venv"

if [ -d "$VENV_PATH" ]; then
    echo "⚠️  Virtual environment already exists at $VENV_PATH"
    read -p "Do you want to recreate it? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "🗑️  Removing existing virtual environment..."
        rm -rf "$VENV_PATH"
    else
        echo "Using existing virtual environment"
        exit 0
    fi
fi

echo "🔨 Creating virtual environment with uv..."
uv venv "$VENV_PATH"

echo "✓ Virtual environment created at $VENV_PATH"

# Activate virtual environment
echo ""
echo "=========================================="
echo "Installing SGLang and dependencies..."
echo "=========================================="

# Use uv to install packages in the venv
# We use the cu124/torch2.5 wheels which are highly optimized for A100/H100
uv pip install --python "$VENV_PATH/bin/python" "sglang[all]>=0.5.3rc0" --find-links https://flashinfer.ai

echo ""
echo "=========================================="
echo "✅ Setup Complete!"
echo "=========================================="
echo ""
echo "To activate the virtual environment, run:"
echo "  source .venv/bin/activate"
echo ""
echo "Or for fish shell:"
echo "  source .venv/bin/activate.fish"
echo ""
echo "To use in Jupyter, the kernel will automatically use"
echo "the Python interpreter from .venv/bin/python"
echo "=========================================="
