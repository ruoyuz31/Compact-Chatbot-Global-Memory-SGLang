#!/bin/bash

# Git Configuration Script
# This script configures git username and email for the Qwen3-OmniRAG project

echo "Configuring Git settings..."
echo "========================================"

# Configure git username
git config --global user.name "ruoyuz31"
echo "✓ Username set to: ruoyuz31"

# Configure git email
git config --global user.email "ruoyuz95@gmail.com"
echo "✓ Email set to: ruoyuz95@gmail.com"

echo "========================================"
echo "Git configuration complete!"
echo ""

# Display current configuration
echo "Current Git Configuration:"
echo "Username: $(git config --global user.name)"
echo "Email: $(git config --global user.email)"
