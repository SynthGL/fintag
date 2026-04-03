#!/bin/bash
# Run this when WiFi is back to check training, download model, and benchmark.
# Usage: bash hackathon/recover_and_benchmark.sh

set -e

echo "=========================================="
echo "  AccountantGPT Recovery & Benchmark"
echo "  $(date)"
echo "=========================================="

# Step 1: Check connectivity
echo ""
echo "--- Step 1: Checking connectivity ---"
if ! ping -c 1 -W 3 modal.com >/dev/null 2>&1; then
    echo "ERROR: No network. Try again when WiFi is stable."
    exit 1
fi
echo "  Network OK"

# Step 2: Check what's on the Modal volume
echo ""
echo "--- Step 2: Checking Modal volume ---"
VOLUME_CONTENTS=$(~/.local/bin/modal volume ls hackathon-models /accountant-gpt-qwen7b-combined/ 2>&1)
echo "  Volume contents:"
echo "$VOLUME_CONTENTS" | sed 's/^/    /'

# Determine best available model
BEST=""
for candidate in final checkpoint-600 checkpoint-400 checkpoint-200; do
    if echo "$VOLUME_CONTENTS" | grep -q "$candidate"; then
        BEST=$candidate
        break
    fi
done

if [ -z "$BEST" ]; then
    echo "  WARNING: No model found on volume. Using local checkpoint-200."
    BEST="local-ckpt200"
else
    echo "  Best available: $BEST"

    # Step 3: Download the best model
    echo ""
    echo "--- Step 3: Downloading $BEST ---"
    DEST="hackathon/models/qwen7b-combined-${BEST}"
    mkdir -p "$DEST"
    ~/.local/bin/modal volume get hackathon-models \
        "accountant-gpt-qwen7b-combined/${BEST}" \
        "$DEST/" 2>&1
    echo "  Downloaded to $DEST"
fi

# Step 4: Run benchmark on Modal
echo ""
echo "--- Step 4: Running CPA benchmark ---"
echo "  Launching on Modal GPU (A10G)..."
echo "  This compares fine-tuned vs base model on 100 CPA questions."
echo ""

~/.local/bin/modal run --detach hackathon/modal_benchmark.py --n 100 --compare-base

echo ""
echo "=========================================="
echo "  Recovery complete!"
echo "  Benchmark running on Modal (check output above)"
echo "=========================================="
