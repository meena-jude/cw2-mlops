#!/usr/bin/env bash
# Wait for an Azure ML job (command, pipeline or batch scoring) to finish.
#   bash scripts/wait_job.sh <job name> [timeout minutes, default 60]
# Exits 0 on Completed, 1 on Failed/Canceled/NotResponding or timeout.
set -euo pipefail
JOB="$1"
LIMIT=$(( ${2:-60} * 60 ))
START=$(date +%s)
while true; do
  STATUS=$(az ml job show -n "$JOB" --query status -o tsv)
  echo "$(date -u +%H:%M:%S) $JOB $STATUS"
  case "$STATUS" in
    Completed) exit 0 ;;
    Failed|Canceled|NotResponding)
      echo "::error::Azure ML job $JOB ended as $STATUS (open it in Studio for the logs)"
      exit 1 ;;
  esac
  if (( $(date +%s) - START > LIMIT )); then
    echo "::error::Azure ML job $JOB still $STATUS after ${2:-60} min"
    exit 1
  fi
  sleep 30
done
