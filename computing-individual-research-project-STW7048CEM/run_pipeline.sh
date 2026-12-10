#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Run the whole analysis end to end against the selected estate.
#
#   ./run_pipeline.sh              synthetic estate (the default, and what the
#                                  thesis is built on)
#   MSC_DATA_SOURCE=real ./run_pipeline.sh
#                                  the real estate - permission was withdrawn,
#                                  so this must NOT be used for submission
#
# Every stage is idempotent: re-running rebuilds from the parquet source.
# Generate that source first with:  python -m src.synth.generate
# ---------------------------------------------------------------------------
set -uo pipefail
cd "$(dirname "$0")"
. .venv/bin/activate

export MSC_DATA_SOURCE="${MSC_DATA_SOURCE:-synthetic}"
echo "=============================================================="
echo " estate: $MSC_DATA_SOURCE"
python -c "from src.config import DB_PATH, SOURCE_DIR; print(f'  database : {DB_PATH}'); print(f'  source   : {SOURCE_DIR}')"
echo "=============================================================="
if [ "$MSC_DATA_SOURCE" = "real" ]; then
  echo
  echo "  WARNING: the employer withdrew permission for this estate."
  echo "  Results from it must not appear in the submitted thesis."
  echo
fi

fail=0
stage () {   # stage <label> <module>
  printf '\n--- %s ---\n' "$1"
  if python -m "$2"; then
    printf '    [ok] %s\n' "$1"
  else
    printf '    [FAILED] %s\n' "$1"; fail=1
  fi
}

stage "ingest"                      src.ingest
stage "reconcile"                   src.reconcile
stage "two-axis decomposition"      src.features.two_axis
stage "deterministic waste audit"   src.waste.rules
stage "unsupervised discovery"      src.waste.discover
# The forecast backtest runs at the daily level only.  The hourly level is
# 12,480 points with a seasonal period of 24; the classical models fail to
# converge on it and the backtest does not complete in a usable time.  That
# scope limit is reported in the thesis rather than hidden here.
printf '\n--- forecast evaluation (daily level) ---\n'
if python -m src.forecast.evaluate --quick; then
  printf '    [ok] forecast evaluation\n'
else
  printf '    [FAILED] forecast evaluation\n'; fail=1
fi
stage "figures"                     src.viz

printf '\n--- tests ---\n'
python -m pytest -q || fail=1

printf '\n==============================================================\n'
if [ "$fail" = 0 ]; then
  echo " pipeline completed cleanly"
else
  echo " PIPELINE HAD FAILURES - see the [FAILED] lines above"
fi
echo "=============================================================="
exit "$fail"
