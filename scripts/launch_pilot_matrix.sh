#!/bin/bash
# Run inside the user's existing Slurm allocation; never replace another server.
set -eu
cd "$(dirname "$0")/.."
: "${SLURM_JOB_ID:?Run this launcher inside your allocated PCAD job}"
pilot_run=${1:-runs/pilot-matrix-qwen-001}
pilot_server=${2:-runs/server-pilot-matrix-qwen-001}
pilot_scratch=${SCRATCH:-/scratch/$USER}
pilot_client="$pilot_scratch/slr-client-venv/bin/python"
pilot_engine="$pilot_scratch/profolaf_venv/bin/python"
if [ ! -x "$pilot_engine" ]; then
    pilot_engine="$pilot_scratch/slr-vllm-venv/bin/python"
fi
test -x "$pilot_client"
test -x "$pilot_engine"
command -v setsid >/dev/null
test -f "$pilot_run/manifest.json"
test ! -e "$pilot_server"
if curl --connect-timeout 2 --max-time 3 --silent --fail http://127.0.0.1:8000/health >/dev/null; then
    echo 'A model server already occupies port 8000; preserved without changes.' >&2
    exit 1
fi
pilot_gpu_pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
if [ -n "$pilot_gpu_pids" ]; then
    echo 'GPU has active compute processes; preserved without changes.' >&2
    exit 1
fi
export HF_HOME="$pilot_scratch/huggingface"
export PYTHONPATH="$PWD/src"
setsid "$pilot_engine" scripts/serve_pilot.py --config "$pilot_run/config.json" --log-dir "$pilot_server" &
pilot_server_pid=$!
trap 'kill -TERM -- "-$pilot_server_pid" 2>/dev/null || true; wait "$pilot_server_pid" 2>/dev/null || true' EXIT
pilot_ready=0
for ((pilot_attempt=1;pilot_attempt<=120;pilot_attempt++)); do
    if curl --connect-timeout 2 --max-time 3 --silent --fail http://127.0.0.1:8000/health >/dev/null; then
        pilot_ready=1
        break
    fi
    if ! kill -0 "$pilot_server_pid" 2>/dev/null; then
        echo 'Pilot server exited before becoming ready.' >&2
        exit 1
    fi
    sleep 5
done
if [ "$pilot_ready" -ne 1 ]; then
    echo 'Pilot server did not become ready within ten minutes.' >&2
    exit 1
fi
"$pilot_client" scripts/run_pilot_matrix.py --run-dir "$pilot_run" --resume --server-log-dir "$pilot_server"
