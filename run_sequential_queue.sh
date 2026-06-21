#!/usr/bin/env bash
# Sequential experiment queue — conservative CPU schedule.
#
# Rules:
#   • 3-min cool between every run
#   • 10-min cool between experiments
#   • One process at a time — no parallelism
#
# Usage:
#   bash run_sequential_queue.sh [--skip-break]

LOG="logs/queue.log"
mkdir -p logs

ts()  { date '+%Y-%m-%d %H:%M:%S'; }
log() { echo "[$(ts)] $*" | tee -a "$LOG"; }

cool() {
    local secs="${1:-180}"
    log "  Cooling ${secs}s..."
    sleep "$secs"
    log "  Done."
}

SKIP_BREAK="${1:-}"
cd "$(dirname "$0")"

log "======================================================="
log "  Queue (conservative) started"
log "  Schedule: dose → dcrit → second_task → grad_norms → ib_ratio → lora_audit"
log "  Inter-run cool: 180s  |  Inter-experiment cool: 600s"
log "======================================================="

# -----------------------------------------------------------------------
# Optional initial break
# -----------------------------------------------------------------------
if [[ "$SKIP_BREAK" != "--skip-break" ]]; then
    RESUME_TIME=$(python3 -c "
from datetime import datetime, timedelta
print((datetime.now()+timedelta(hours=2)).strftime('%Y-%m-%d %H:%M:%S'))")
    log "2-hour CPU cool-down. Will resume at $RESUME_TIME."
    sleep 7200
    log "Break complete. Resuming."
fi

# -----------------------------------------------------------------------
# Step 0 — Pretrained model rank analysis (no training, SVD only)
#   Extended to OPT, GPT-Neo, BLOOM, Falcon, SmolLM — ~5 min total
# -----------------------------------------------------------------------
log ""
log "== Step 0/6 — Pretrained Model Rank Analysis (extended families) =="
python analyze_pretrained_ranks.py --family extended --skip-cache \
    >> logs/pretrained_ranks.log 2>&1
log "  Pretrained rank analysis complete."
python generate_full_report.py >> logs/report.log 2>&1 && log "  RESULTS.md updated."
cool 120

# -----------------------------------------------------------------------
# Step 1 — W_O Dose-Response (21 runs @ 20k steps, 3/21 done)
# -----------------------------------------------------------------------
log ""
log "== Step 1/6 — W_O Dose-Response (21 runs @ 20k steps) =="
python experiment_wo_causal.py --exp dose --launch-dose --resume \
    >> logs/dose_response.log 2>&1
log "  Dose-response complete."
python generate_full_report.py >> logs/report.log 2>&1 && log "  RESULTS.md updated."
cool 600

# -----------------------------------------------------------------------
# Step 2 — D_crit Fine Sweep (80 runs @ 30k steps)
# -----------------------------------------------------------------------
log ""
log "== Step 2/6 — D_crit Fine Sweep (80 runs @ 30k steps) =="
python run_dcrit_solid.py --exp fine_sweep --resume --cooling 180 \
    >> logs/dcrit_fine_sweep.log 2>&1
log "  D_crit fine sweep complete."
python generate_full_report.py >> logs/report.log 2>&1 && log "  RESULTS.md updated."
cool 600

# -----------------------------------------------------------------------
# Step 3 — Second Task Validation (42 runs @ 30k steps)
# -----------------------------------------------------------------------
log ""
log "== Step 3/6 — Second Task (42 runs @ 30k steps) =="
python run_second_task.py --resume --cooling 180 \
    >> logs/second_task.log 2>&1
log "  Second task complete."
python generate_full_report.py >> logs/report.log 2>&1 && log "  RESULTS.md updated."
cool 600

# -----------------------------------------------------------------------
# Step 4 — Gradient Norm Analysis (1 training run, 8k steps, CPU)
# -----------------------------------------------------------------------
log ""
log "== Step 4/6 — Gradient Norm Analysis (8k steps) =="
python analyze_gradient_norms.py --steps 8000 --seed 0 \
    >> logs/grad_norms.log 2>&1
log "  Gradient norm analysis complete."
cool 300

# -----------------------------------------------------------------------
# Step 5 — IB Ratio Correlation (pure analysis, no training)
# -----------------------------------------------------------------------
log ""
log "== Step 5/6 — IB Ratio Correlation (analysis only) =="
python analyze_ib_ratio.py >> logs/ib_ratio.log 2>&1
log "  IB ratio analysis complete."
cool 60

# -----------------------------------------------------------------------
# Step 6 — LoRA Rank Audit (synthetic GPT-2 LoRA, 3x150 steps)
# -----------------------------------------------------------------------
log ""
log "== Step 6/6 — LoRA Rank Audit (3 synthetic adapters) =="
python analyze_lora_ranks.py >> logs/lora_audit.log 2>&1
log "  LoRA audit complete."
cool 120

# -----------------------------------------------------------------------
# Final: run analysis on training experiments
# -----------------------------------------------------------------------
log ""
log "== Final analysis pass =="

python experiment_wo_causal.py --exp dose \
    >> logs/dose_analysis.log 2>&1 && log "  Dose-response plots done."

python -c "
import json
from run_dcrit_solid import analyse_fine_sweep
r = json.load(open('runs/dcrit_solid/fine_sweep_results.json'))
analyse_fine_sweep(r)
" >> logs/dcrit_analysis.log 2>&1 && log "  D_crit analysis done."

python -c "
import json
from run_second_task import analyse
r = json.load(open('runs/second_task/second_task_results.json'))
analyse(r)
" >> logs/second_task_analysis.log 2>&1 && log "  Second task analysis done."

python generate_full_report.py >> logs/report.log 2>&1 && log "  RESULTS.md updated (final)."

log ""
log "======================================================="
log "  ALL DONE."
log "======================================================="
