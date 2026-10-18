#!/usr/bin/env bash
# matched curve-length comparison, both carriers in the same jobs on the same scenes.
# part 1, 66x66: 100 misleading scenes per length (scene seed 9000+L), arms rate/A2/A3, adaptive and at a
#   fixed budget = ceil(median over seeds of the per-seed median iterations), which gives rate 116.
# part 2, 36x36: the A3 sweep's held-out scenes rescored per scene, must match length_sweep_to150_A3/.
# the rate arm is gated against GPU reruns of length_extrapolation.py; a failed gate stops the driver,
# existing outputs are only gated. DRYRUN=1 prints the plan, PYTHON and OUT override.
# shipped runs: results/matched_length/
set -u
cd "$(dirname "$0")/.." || exit 1
PY=${PYTHON:-python}
OUT=${OUT:-.scratch_tmp/matched_length}
EVAL=results
G=analysis/length/matched_length_gate.py
CENSUS=src/mvbasnn/experiments/spike_op_census.py
NEC=src/mvbasnn/spiking_port/length_extrapolation.py
A3REF=$EVAL/length_sweep_to150_A3
CEIL66=4800
P1="--grid 66 --scenes misleading --n 100 --per_scene --length_repair A2,A3"
P2="--n 200 --per_scene --settle_tmax 2400 --length_repair A3"
DRY=${DRYRUN:-0}
LOG=$OUT/driver.log
if [ "$DRY" = 1 ]; then LOG=/dev/null; else mkdir -p "$OUT"; fi
say() { echo "$(date -u '+%F %T UTC') $*" | tee -a "$LOG"; }

ref_job() {   # name, then extra flags of the length-extrapolation script
  local NAME=$1; shift
  local ARGS="--stage B --grid 66 --lengths 30,60,90,120,150 --seeds 0,1,2 --n_each 100 --device cuda"
  [ $# -gt 0 ] && ARGS="$ARGS $*"
  if [ "$DRY" = 1 ]; then echo "PLAN $NAME: length_extrapolation.py $ARGS"; return 0; fi
  if [ -e "$OUT/$NAME.json" ]; then say "EXISTS $NAME.json, not rerun"; return 0; fi
  say "START $NAME ($ARGS)"
  local t0; t0=$(date +%s)
  "$PY" -u $NEC $ARGS --out "$OUT/$NAME.json" > "$OUT/$NAME.log" 2>&1
  local rc=$?; say "END $NAME exit $rc ($(( $(date +%s) - t0 )) s)"
  [ $rc -eq 0 ] || { say "ABORT: $NAME exited $rc"; exit 5; }
}

run_job() {   # name, then the census arguments after --mode real --device cuda --length_sweep
  local NAME=$1; shift
  if [ "$DRY" = 1 ]; then echo "PLAN $NAME: $*"; return 0; fi
  if [ -e "$OUT/$NAME.json" ]; then say "EXISTS $NAME.json, not rerun"; return 0; fi
  say "START $NAME ($*)"
  local t0; t0=$(date +%s)
  "$PY" -u $CENSUS --mode real --device cuda --length_sweep "$@" --out "$OUT/$NAME.json" > "$OUT/$NAME.log" 2>&1
  local rc=$?; say "END $NAME exit $rc ($(( $(date +%s) - t0 )) s)"
  [ $rc -eq 0 ] || { say "ABORT: $NAME exited $rc"; exit 5; }
}

gate() {   # name, then the gate arguments
  local NAME=$1; shift
  if [ "$DRY" = 1 ]; then echo "GATE-PLAN $NAME: $*"; return 0; fi
  "$PY" $G "$@" >> "$LOG" 2>&1
  local g=$?; say "GATE $NAME exit $g"
  [ $g -eq 0 ] || { say "STOPPED at $NAME: gate exit $g (1 invalid, 2 needs inspection, 3 rate arm differs from the reference)"; exit $((10 + g)); }
}

# GPU reference runs
ref_job nec_cuda_adaptive
ref_job nec_cuda_capped116 --fixed_iters 116
NEC_AD=$OUT/nec_cuda_adaptive.json
NEC_CP=$OUT/nec_cuda_capped116.json

# part 1. length 30, seeds 0-2, adaptive; this job also sets the caps
run_job p1_ad_L030_s012 $P1 --seeds 0,1,2 --lengths 30 --settle_tmax $CEIL66
gate    p1_ad_L030_s012 part1 "$OUT/p1_ad_L030_s012.json" --seeds 0,1,2 --length 30 --budget adaptive \
        --ceiling $CEIL66 --ref "$NEC_AD"
if [ "$DRY" = 1 ]; then
  echo "GATE-PLAN caps: caps $OUT/p1_ad_L030_s012.json --out $OUT/caps.txt"
  CAPS="rate=116,A2=312,A3=308"      # what the cap rule gave in our run
else
  "$PY" $G caps "$OUT/p1_ad_L030_s012.json" --out "$OUT/caps.txt" >> "$LOG" 2>&1 || { say "ABORT: cap rule"; exit 25; }
  CAPS=$(cat "$OUT/caps.txt")
fi
say "fixed budget: $CAPS"

# fixed budget, one job per seed over all five lengths
for s in 0 1 2 3 4; do
  run_job "p1_cap_s${s}" $P1 --seeds "$s" --lengths 30,60,90,120,150 --length_cap "$CAPS"
  gate    "p1_cap_s${s}" part1 "$OUT/p1_cap_s${s}.json" --seeds "$s" --length 30,60,90,120,150 --budget capped \
          --caps "$CAPS" --ref "$NEC_CP"
done

# adaptive: length 150 per seed, length 30 for seeds 3 and 4, then 60, 90, 120
for s in 0 1 2 3 4; do
  run_job "p1_ad_L150_s${s}" $P1 --seeds "$s" --lengths 150 --settle_tmax $CEIL66
  gate    "p1_ad_L150_s${s}" part1 "$OUT/p1_ad_L150_s${s}.json" --seeds "$s" --length 150 --budget adaptive \
          --ceiling $CEIL66 --ref "$NEC_AD"
done
run_job p1_ad_L030_s34 $P1 --seeds 3,4 --lengths 30 --settle_tmax $CEIL66
gate    p1_ad_L030_s34 part1 "$OUT/p1_ad_L030_s34.json" --seeds 3,4 --length 30 --budget adaptive \
        --ceiling $CEIL66 --ref "$NEC_AD"
for L in 60 90 120; do
  for s in 0 1 2 3 4; do
    N=$(printf 'p1_ad_L%03d_s%d' "$L" "$s")
    run_job "$N" $P1 --seeds "$s" --lengths "$L" --settle_tmax $CEIL66
    gate    "$N" part1 "$OUT/$N.json" --seeds "$s" --length "$L" --budget adaptive \
            --ceiling $CEIL66 --ref "$NEC_AD"
  done
done

# part 2: the A3 sweep to 150, rescored per scene
run_job p2_L030_cap2400 $P2 --seeds 0,1,2,3,4 --lengths 30
gate    p2_L030_cap2400 part2 "$OUT/p2_L030_cap2400.json" --seeds 0,1,2,3,4 --length 30 --cap 2400 --repairs A3 \
        --ref-a3 $A3REF/len150_L030_cap2400.json
for L in 150 60 90 120; do
  for s in 0 1 2 3 4; do
    N=$(printf 'p2_L%03d_s%d_cap2400' "$L" "$s")
    REF=$(printf 'len150_L%03d_s%d_cap2400.json' "$L" "$s")
    run_job "$N" $P2 --seeds "$s" --lengths "$L"
    gate    "$N" part2 "$OUT/$N.json" --seeds "$s" --length "$L" --cap 2400 --repairs A3 \
            --ref-a3 "$A3REF/$REF"
  done
done
say "ALL JOBS DONE"
