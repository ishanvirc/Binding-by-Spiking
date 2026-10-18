# Spiking curve-tracing loop

Code, checkpoints and result records for the article. The model is the curve-tracing loop of Mollard et al. (2026),
a VIP/SOM/pyramidal disinhibition loop, put on top of a spiking front end. Its pyramidal units can run as rate units
or as spiking (LIF) units. The code calls the swap point a `seam`, the paper calls it a locus.

Stimuli are not stored, every scene is regenerated from a seed (`src/mvbasnn/tasks/curve_tracing.py`). Figures are
not generated here. `loop_relearnn.pt` and `scale_selection_group.pt` come without their training runs. Their training
constants are the defaults in `src/mvbasnn/rate_loop/`.

```
src/mvbasnn/
  common/         config, seeding, output path guard
  tasks/          curve tracing task: scenes, curricula, rendering
  metrics/        accuracy + CI, bottleneck latency
  rate_loop/      rate loop, RELEARNN, curriculum, scale-selection pretraining, LIF unit
  spiking_port/   MS-ResNet front end, loop on top of it, parity checks, op counter
  experiments/    the scripts that produced results/
analysis/         derived numbers; length/, cost/, quantities/ and task/ keep the json beside the script,
                  plane/ and the exact-count gate write under results/
  plane/          the (beta, r) plane, staircase, r* shortfall, frontier summaries
  length/         curve-length sweeps, the matched-length run, the exponent fit, the per-length cost tables
  cost/           cost per readout window, the exact-count gate
  quantities/     numbers quoted in the text, read off the records
  task/           the example scene
probes/           three checkpoint probes
results/          measurement records; results/checkpoints/ the seven checkpoints
scripts/          drivers for the two long sweeps
tests/            pytest, cpu only
```

## Setup

```bash
conda env create -f environment.yml && conda activate mvbasnn   # py 3.12.7, torch 2.12.1+cu126, snntorch 0.9.4
pip install -e .            # or PYTHONPATH=src
python -m pytest -q tests
```

Docker: `docker build -t mvbasnn .`; `docker run --rm mvbasnn` runs the tests, `docker run --rm --gpus all mvbasnn bash`
gives a GPU shell in `/workspace`.

Modules under `src/` locate the repo root by walking up to `pyproject.toml` (`MVBA_REPO_ROOT` overrides); the scripts under `analysis/` and `probes/` take it as a fixed number of folders above themselves. Scripts whose default output is a tracked record refuse to run without `--out`, also in a copy without `.git`;
pass `--out`.
Experiment scripts run as files (`python src/mvbasnn/experiments/x.py --help`) or as modules after `pip install -e .`.

## Map

Records are under `results/` unless another folder is given, scripts under `src/mvbasnn/`.

| article | records | scripts |
|---|---|---|
| task, scenes, Fig 1 | `analysis/task/example_scene_selection.json` | `tasks/curve_tracing.py`, `analysis/task/example_scene_selection.py` |
| training (Methods, Supplementary) | `front_end_training_verdict.json`, `parity_prefix.json`, `probes/checkpoint_identity.json`; `checkpoints/front_end_seed{0..4}.pt`, `checkpoints/loop_relearnn.pt`, `checkpoints/scale_selection_group.pt` | `experiments/train_front_ends.py`, `spiking_port/front_end_training.py`, `spiking_port/ms_resnet.py`, `spiking_port/parity_check.py`, `rate_loop/curriculum.py`, `rate_loop/train_relearnn.py`, `rate_loop/train_scale_selection.py`, `rate_loop/model.py`, `probes/checkpoint_identity.py` |
| the unit, its floor, the staircase | `beta_r_plane_A.json` (`calibration`), `floor_and_repairs.json`, `plane_refinement/staircase_data.json` | `rate_loop/loop_neuron.py`, `spiking_port/spiking_unit.py`, `spiking_port/spike_rate_bridge.py`, `experiments/floor_and_repairs.py` (`floor_analytic`), `analysis/plane/staircase_data.py` |
| gain calibration | `beta_r_plane_A.json`, `rstar_shortfall_by_beta.json`, `achieved_ratio_tsub01.json`, `achieved_ratio_tsub06.json`, `spike_op_census.json`, `analysis/quantities/paper_derived_quantities.json` (`calibration`) | `experiments/carrier_exchange.py`, `experiments/achieved_ratio.py`, `analysis/plane/rstar_shortfall_by_beta.py`, `analysis/quantities/paper_derived_quantities.py` |
| carrier exchange, frontier, Table 1b, Fig 3 | `carrier_exchange.json`, `spike_op_census.json`, `floor_and_repairs.json` (`per_arm`), `beta_r_plane_A.json` | `experiments/carrier_exchange.py`, `experiments/spike_op_census.py`, `experiments/floor_and_repairs.py` |
| the three repairs, Table 1a | `floor_and_repairs.json`, `spike_op_census_recovered.json`, `spike_op_census_all_loci.json` | same |
| leak x drive ratio plane, Fig 4 | `beta_r_plane_{A,B}.json`, `plane_refinement/beta_r_plane_D*.json`, `plane_refinement/plane_data.json`, `plane_refinement/staircase_data.json`, `rstar_shortfall_by_beta.json`, `frontier_perstep/rd_*.json`, `frontier_drive/rc_summary.json` (`beta_r_plane_C.json` feeds the frontier recordings) | `experiments/beta_r_plane.py`, `experiments/frontier_perstep.py`, `experiments/frontier_drive.py`, `analysis/plane/plane_data.py`, `analysis/plane/staircase_data.py`, `analysis/plane/rstar_shortfall_by_beta.py`, `analysis/plane/frontier_*_summary.py` |
| joint configuration, Table 1c | `spike_op_census_all_loci.json`, `spike_op_census_recovered.json`, `analysis/quantities/paper_derived_quantities.json` (`carrier_cost`), `analysis/cost/cost_by_window.json` | `experiments/spike_op_census.py`, `analysis/quantities/paper_derived_quantities.py`, `analysis/cost/cost_by_window.py` |
| readout window, Fig 5 | `readout_window_sweep.json`, `achieved_ratio.json`, `probes/y1_exact_zero_probe.json`, `analysis/quantities/paper_derived_quantities.json` (`readout_window`) | `experiments/spike_op_census.py --tsub_sweep`, `experiments/achieved_ratio.py`, `probes/y1_exact_zero_probe.py` |
| curve length, Fig 6, Table 3 | `analysis/length/length_sweep_*.json`, `analysis/length/matched_length_summary.json`, `analysis/length/stats_exponent.json`, `analysis/length/length_t1.json`, `analysis/length/length_six_step.json`; runs in `length_sweep_to150_A3/`, `length_sweep_short/`, `length_sweep_T1/`, `matched_length/` | `scripts/*.sh`, `experiments/spike_op_census.py --length_sweep`, `experiments/spike_op_census_exact.py`, `spiking_port/length_extrapolation.py`, `analysis/length/analyze_length_sweep*.py`, `analysis/length/length_sweep_*_36.py`, `analysis/length/matched_length_*.py`, `analysis/length/stats_exponent.py`, `analysis/length/length_t1_data.py`, `analysis/length/length_six_step_data.py` |
| cost of the spiking carrier, Tables 2 and 4 | `readout_window_sweep.json`, `opcount_exact_T1/`, `spike_op_census_all_loci.json`, `analysis/cost/cost_by_window.json`, `probes/front_end_zero_weights.json` | `experiments/spike_op_census_exact.py`, `spiking_port/spike_op_counter.py`, `experiments/spike_op_*_check.py`, `analysis/cost/opcount_exact_gate.py`, `analysis/cost/cost_by_window.py` |
| Fig 2 (architecture) | the front-end checkpoints; `readout_window_sweep.json` lists the nine convolutions | `rate_loop/model.py`, `rate_loop/readout.py`, `spiking_port/recurrent_loop.py`, `spiking_port/ms_resnet.py` |

`boundary` and `plane_counts` in `analysis/quantities/paper_derived_quantities.json` are the first 9-row grid (phases A to C,
115 points). The plane in the paper is the 14-row set in `plane_refinement/plane_data.json` (A, B, D1 to D4c, 194
points, no C).

In `length/` the records that do not share their script's stem: `analyze_length_sweep.py` writes
`length_sweep_L030_L150_A3.json` and `length_sweep_paired_L003_L030_A3.json`, `analyze_length_sweep_T1.py` writes
`length_sweep_L030_L150_T1.json`, `length_sweep_L003_L007_scenes_36.py` writes `length_sweep_L003_L007_scenes.json`,
`length_sweep_T1_scenes_36.py` writes `length_sweep_T1_scenes.json`, `length_t1_data.py` writes `length_t1.json` and
`length_six_step_data.py` writes `length_six_step.json`.

## Rerunning

Derived data, CPU, seconds each (`stats_exponent.py` ~90 s). The first six rewrite their json in place.

```bash
python analysis/plane/plane_data.py
python analysis/plane/staircase_data.py
python analysis/length/stats_exponent.py
python analysis/cost/cost_by_window.py
python analysis/length/length_t1_data.py
python analysis/length/length_six_step_data.py
python probes/front_end_zero_weights.py
python probes/checkpoint_identity.py --out ...
python analysis/quantities/paper_derived_quantities.py        # compares with the saved file, --write to overwrite
python analysis/plane/rstar_shortfall_by_beta.py         # same
python analysis/task/example_scene_selection.py         # same
python analysis/length/analyze_length_sweep.py results/length_sweep_to150_A3/*cap2400.json --arm A3 --expect-seeds 0,1,2,3,4 --expect-lengths 30,60,90,120,150 --out ...
python analysis/length/analyze_length_sweep_T1.py results/length_sweep_T1/*_exact_cap2400.json --expect-networks 0,1,2,3,4 --expect-lengths 30,60,90,120,150 --out ...
python analysis/length/analyze_length_sweep.py results/length_sweep_to150_A3/len150_L0{03,05,07,10,14,18}_cap240.json results/length_sweep_to150_A3/len150_L024_cap480.json results/length_sweep_to150_A3/len150_L030_cap2400.json --arm A3 --expect-seeds 0,1,2,3,4 --expect-lengths 3,5,7,10,14,18,24,30 --fit-lengths 3,5,7,10,14,18 --out ...   # the paired short-length record
python analysis/length/matched_length_summary.py --dir results/matched_length --out ...
python analysis/length/length_sweep_iterations_36.py --dir results/matched_length --out ...
python analysis/length/length_sweep_separation_36.py --dir results/matched_length --out ...
python analysis/length/length_sweep_L003_L007_scenes_36.py --dir results/length_sweep_short --out ...
python analysis/length/length_sweep_T1_scenes_36.py --dir results/length_sweep_T1 --matched-dir results/matched_length --out ...
python analysis/plane/frontier_drive_summary.py results/frontier_drive/rc_b*.json results/frontier_drive/rc_extra.json --out ...
python analysis/plane/frontier_perstep_summary.py results/frontier_perstep/rd_b*.json results/frontier_perstep/rd_extra.json --out ...
python analysis/cost/opcount_exact_gate.py --aggregate results/opcount_exact_T1/tsub1_exact_s{0,1,2,3,4}.json --ref results/readout_window_sweep.json --summary-out ...
```

Measurements, GPU, minutes to hours each:

```bash
python src/mvbasnn/experiments/carrier_exchange.py --layers y0,y1,y2 --out ...
python src/mvbasnn/experiments/floor_and_repairs.py --device cuda --seeds 0,1,2,3,4 --n 200 --out ...
python src/mvbasnn/experiments/spike_op_census.py --mode real --device cuda --seeds 0,1,2,3,4 --layers y0,y1,y2 --n 200 --out ...
#   --recovered (repairs at y1), --recovered --all_loci (joint), --tsub_sweep (readout windows),
#   --length_sweep --length_repair A3,T1 --per_scene --settle_tmax 240 --lengths L (short lengths)
python src/mvbasnn/experiments/spike_op_census_exact.py --tsub_values 1 --tsub1_ratio_controls none --mode real --device cuda --seeds S --n 200 --tsub_sweep --out ...
#   one record per network S -> opcount_exact_T1/; with --length_sweep --length_repair T1 --settle_tmax 2400 --lengths L -> length_sweep_T1/
python src/mvbasnn/experiments/achieved_ratio.py --device cuda --seeds 0,1,2,3,4 --n 200 --out ...   # --tsub 1 / 6
python probes/y1_exact_zero_probe.py --seeds 0,1,2,3,4 --n 60 --out ...
python src/mvbasnn/experiments/beta_r_plane.py --phase A --device cuda --seeds 0,1,2 --n 200 --out ...   # then --phase B --phase-a A.json
#   D1..D4c: --phase A with --betas / --ratios from each D record's grid_run block
python src/mvbasnn/experiments/frontier_perstep.py --labels <failing>,<passing> --seeds 0,1,2 --n 200 --device cuda --plane A.json,B.json,C.json --out ...
python src/mvbasnn/experiments/train_front_ends.py --out ...
bash scripts/run_length_sweep_A3.sh; bash scripts/run_matched_length.sh        # DRYRUN=1 for the plan
```

Records keep a `measured_at_head` hash (private dev repo), the torch build, and in some cases
sha256 of the producing script. Those hashes are of the development copies. The shipped scripts have been renamed and
their comments trimmed, the computations are the same. The five front-end checkpoints were re-saved under their current
names (tensors unchanged, see `probes/checkpoint_identity.json`).

MIT license, see `LICENSE`.
