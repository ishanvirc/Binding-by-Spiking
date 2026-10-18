#!/usr/bin/env bash
# length sweep under the A3 repair (control gain x2.606 at every locus, default threshold); the census
# scores the rate arm before the spiking arm on the same scenes. DRYRUN=1 prints the plan, PYTHON and OUT
# override. shipped runs: results/length_sweep_to150_A3/
set -u
cd "$(dirname "$0")/.." || exit 1
PY=${PYTHON:-python}
OUT=${OUT:-.scratch_tmp/length_sweep_to150_A3}
EVAL=results
DRY=${DRYRUN:-0}
LOG=$OUT/driver.log
if [ "$DRY" = 1 ]; then LOG=/dev/null; else mkdir -p "$OUT"; fi
say() { echo "$(date -u '+%F %T UTC') $*" | tee -a "$LOG"; }

run_job() {   # name length seeds cap
  local NAME=$1 L=$2 S=$3 CAP=$4
  if [ "$DRY" = 1 ]; then echo "PLAN $NAME: --seeds $S --lengths $L --settle_tmax $CAP --length_repair A3 --out $OUT/$NAME.json"; return 0; fi
  if [ -e "$OUT/$NAME.json" ]; then
    say "EXISTS $NAME.json, not rerun"
  else
    say "START $NAME (length $L, seeds $S, cap $CAP, repair A3)"
    "$PY" -u src/mvbasnn/experiments/spike_op_census.py --mode real --seeds "$S" --n 200 --device cuda --length_sweep --lengths "$L" --settle_tmax "$CAP" --length_repair A3 --out "$OUT/$NAME.json" > "$OUT/$NAME.log" 2>&1
    local rc=$?; say "END $NAME exit $rc"
    [ $rc -eq 0 ] || { say "ABORT: $NAME exited $rc"; exit 5; }
  fi
}

run_job len150_L030_cap2400 30 0,1,2,3,4 2400
for L in 150 60 90 120; do
  for s in 0 1 2 3 4; do
    N=$(printf 'len150_L%03d_s%d_cap2400' "$L" "$s")
    run_job "$N" "$L" "$s" 2400
  done
done
for L in 3 5 7 10 14 18; do
  N=$(printf 'len150_L%03d_cap240' "$L")
  run_job "$N" "$L" 0,1,2,3,4 240
done
run_job len150_L024_cap480 24 0,1,2,3,4 480
say "ALL JOBS DONE"
