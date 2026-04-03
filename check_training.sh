#!/bin/bash
# Training status checker for hackathon
# Run: bash hackathon/check_training.sh

echo "=========================================="
echo "  AccountantGPT Training Status"
echo "  $(date)"
echo "=========================================="

echo ""
echo "--- LAMBDA A10 (CPA-only, Qwen2.5-7B) ---"
LAMBDA_LOG=$(ssh -o ConnectTimeout=5 ubuntu@150.136.43.209 "tail -3 ~/training_cpa.log" 2>/dev/null)
if [ $? -eq 0 ]; then
    # Extract step info from progress bar
    STEP=$(echo "$LAMBDA_LOG" | grep -oP '\d+/4719' | tail -1)
    LOSS=$(echo "$LAMBDA_LOG" | grep -oP "'loss': [\d.]+" | tail -1)
    echo "  Step: ${STEP:-unknown}"
    echo "  ${LOSS:-Loss: waiting for first log...}"
    echo "  Instance: 150.136.43.209 (A10 24GB, \$0.86/hr)"
else
    echo "  ERROR: Cannot connect to Lambda instance"
fi

echo ""
echo "--- MODAL A100 (Combined, Qwen2.5-7B) ---"
MODAL_STATUS=$(~/.local/bin/modal app list 2>&1 | head -5 | grep "ephemeral\|running")
if [ -n "$MODAL_STATUS" ]; then
    echo "  Status: RUNNING"
    echo "  App: ap-QGHuR0DsOuE0HMMaIxzqOT"
    echo "  GPU: A100 40GB (\$1.48/hr)"
else
    echo "  Status: STOPPED (check Modal dashboard)"
fi

echo ""
echo "--- COST ESTIMATE ---"
HOURS_ELAPSED=$(python3 -c "from datetime import datetime; start=datetime(2026,4,3,7,56); now=datetime.now(); print(f'{(now-start).total_seconds()/3600:.1f}')")
LAMBDA_COST=$(python3 -c "print(f'\${float(\"$HOURS_ELAPSED\") * 0.86:.2f}')")
MODAL_COST=$(python3 -c "print(f'\${float(\"$HOURS_ELAPSED\") * 1.48:.2f}')")
echo "  Lambda: ~${LAMBDA_COST} (${HOURS_ELAPSED}h @ \$0.86/hr)"
echo "  Modal:  ~${MODAL_COST} (${HOURS_ELAPSED}h @ \$1.48/hr)"
echo "  Total:  ~\$(python3 -c \"print(f'{float(\"$HOURS_ELAPSED\") * 2.34:.2f}')\")"
echo ""
echo "=========================================="
