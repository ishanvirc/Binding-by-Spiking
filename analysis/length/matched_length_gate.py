"""gates for the matched curve-length run (run_matched_length.sh): part1 = 66 grid misleading scenes, part2 = 36 grid rescored per scene
exit 0 pass, 1 invalid, 2 stop (valid, look first), 3 rate arm off the reference (part1 only)
"""
import argparse
import json
import math
import statistics
import sys

REF_CEILING_66 = 1316
ADDED_BY_REPAIR_FLAG = ('/repair', '/gain_scale_over_control', '/arm_cfg/beta', '/arm_cfg/vth',
                        '/arm_cfg/t_sub')
PER_SCENE_PREFIXES = ('/per_scene/', '/per_scene_summary/')
REPRO_SEEDS = (0, 1, 2)
CAP_FRACTION = 0.8
# rough loop steps per scene for one (length, seed) cell, 66 grid, rate + A2 + A3; for `project`
EST_STEPS_ADAPTIVE = {30: 745, 60: 1430, 90: 1899, 120: 2505, 150: 2941}
EST_STEPS_CAPPED = 745
MS_PER_STEP_36 = 7.5  # recorded: A3 length 150 seed 1, 2314 s for about 309k loop steps


def leaves(x, p=''):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, p + '/' + str(k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, p + '/' + str(i))
    else:
        yield p, x


def load(p):
    with open(p) as f:
        return json.load(f)


def contained(ref, new, allow_extra=()):
    # every leaf of ref present and equal in new; extras only under allow_extra
    r, n = dict(leaves(ref)), dict(leaves(new))
    missing = [k for k in r if k not in n]
    differ = [k for k in r if k in n and r[k] != n[k]]
    extra = [k for k in n if k not in r and not any(k == a or k.startswith(a.rstrip('/') + '/')
                                                     for a in allow_extra)]
    return len(r), missing, differ, extra


def arm_keys(repairs):
    return ['rate'] + ['spiking_all_loci_%s' % rp for rp in repairs]


def scene_checks(arm, name, n_expect, invalid):
    ps = arm.get('per_scene')
    sm = arm.get('per_scene_summary')
    if ps is None or sm is None:
        invalid.append('%s: no per-scene record' % name)
        return None
    if len(ps) != arm.get('n_scored') or (n_expect is not None and len(ps) != n_expect):
        invalid.append('%s: %d scenes recorded, n_scored %r, expected %r' % (name, len(ps), arm.get('n_scored'), n_expect))
    k = sum(1 for r in ps if r['correct'])
    if ps and abs(k / len(ps) - arm['path_accuracy']) > 1e-12:
        invalid.append('%s: per-scene correct %d/%d does not give path_accuracy %r' % (name, k, len(ps), arm['path_accuracy']))
    its = [r['iterations'] for r in ps]
    if sum(its) != arm.get('outer_loop_steps_total'):
        invalid.append('%s: per-scene iterations sum %d, counter total %r' % (name, sum(its), arm.get('outer_loop_steps_total')))
    if ps and sm.get('iterations_median') != float(statistics.median(its)):
        invalid.append('%s: summary median %r differs from the per-scene median' % (name, sm.get('iterations_median')))
    bad_order = [r['index'] for i, r in enumerate(ps) if r['index'] != i]
    if bad_order:
        invalid.append('%s: per-scene indices out of order at %s' % (name, bad_order[:5]))
    return ps


def spiking_checks(arm, name, repair, invalid, stop):
    if arm.get('repair') != repair:
        invalid.append('%s: record says repair %r' % (name, arm.get('repair')))
    loci = arm.get('sidecar_rate_per_locus') or {}
    if len(loci) != 3:
        invalid.append('%s: %d spiking loci recorded, expected 3' % (name, len(loci)))
    silent = [k for k, v in loci.items() if not (isinstance(v, (int, float)) and 0.0 < v < 1.0)]
    if silent or not arm.get('all_loci_spiking'):
        stop.append('%s: loci silent or saturated: %s' % (name, silent))


def default_census_checks(d, dref, seeds, invalid):
    # part 1 runs --n 100, so its default census can't match the 200-scene reference leaf for leaf;
    # the warm currents are always 12 scenes, so those always are
    n_new, n_ref = d['config'].get('heldout_n'), dref['config'].get('heldout_n')
    keys = ('warm_active_current_median', 'rate', 'spike')
    if n_new != n_ref:
        keys = ('warm_active_current_median',)
        print('default census n %r, ref n %r: warm-current medians only' % (n_new, n_ref))
    for sd in seeds:
        e, er = d['per_seed'][str(sd)], dref['per_seed'].get(str(sd))
        if er is None:
            invalid.append('default reference has no seed %d' % sd)
            continue
        if n_new != n_ref:
            bad = [k for k, v in [('rate', e['rate'])] + list(e['spike'].items())
                   if v.get('n_scored') != n_new]
            if bad:
                invalid.append('seed %d default census arms %s did not score %r scenes' % (sd, bad, n_new))
        for key in keys:
            nl, miss, diff, extra = contained(er[key], e[key])
            if miss or diff or extra:
                invalid.append('seed %d default census %s: %d leaves, missing %d, differing %d, extra %d (first %s)'
                               % (sd, key, nl, len(miss), len(diff), len(extra), (miss + diff + extra)[:1]))
            else:
                print('seed %d default census %-27s equal to the reference on all %d leaves' % (sd, key, nl))


def common_header(d, a, invalid):
    if d.get('device') != 'cuda':
        invalid.append('device is %r' % d.get('device'))
    cfg = d['config']
    seeds = [int(s) for s in a.seeds.split(',')]
    if cfg.get('seeds') != seeds:
        invalid.append('config.seeds %r, expected %r' % (cfg.get('seeds'), seeds))
    if cfg.get('length_repair') != a.repairs:
        invalid.append('config.length_repair %r, expected %r' % (cfg.get('length_repair'), a.repairs))
    if str(cfg.get('lengths_override')) != str(a.length):
        invalid.append('config.lengths_override %r, expected %r' % (cfg.get('lengths_override'), a.length))
    print('artifact %s | head %s | torch %s | device %s' % (a.artifact, d.get('measured_at_head'),
                                                           d.get('torch_version'), d.get('device')))
    return seeds, cfg


def finish(invalid, stop, mismatch=()):
    for m in invalid:
        print('INVALID: ' + m)
    for m in mismatch:
        print('RATE-MISMATCH: ' + m)
    for m in stop:
        print('STOP: ' + m)
    if invalid:
        print('GATE: INVALID'); return 1
    if mismatch:
        print('GATE: RATE-MISMATCH'); return 3
    if stop:
        print('GATE: STOP'); return 2
    print('GATE: PASS'); return 0


def cmd_regress(a):
    A, B = load(a.a), load(a.b)
    la, lb = dict(leaves(A)), dict(leaves(B))
    keys = sorted(set(la) | set(lb))
    diff = [k for k in keys if k != '/measured_at_head' and la.get(k) != lb.get(k)]
    print('REGRESS leaves %d / %d, differing %d (heads %s / %s)' % (len(la), len(lb), len(diff),
                                                                   A.get('measured_at_head'), B.get('measured_at_head')))
    for k in diff[:15]:
        print('    %s: %r against %r' % (k, la.get(k), lb.get(k)))
    print('GATE: PASS' if not diff else 'GATE: STOP')
    return 0 if not diff else 2


def cmd_part1(a):
    d, ref = load(a.artifact), load(a.ref)
    dref = load(a.default_ref) if a.default_ref else None
    invalid, stop, mismatch = [], [], []
    seeds, cfg = common_header(d, a, invalid)
    repairs = a.repairs.split(',')
    sp = cfg.get('sweep_protocol') or {}
    if sp.get('grid') != 66 or sp.get('scenes') != 'misleading' or not sp.get('per_scene'):
        invalid.append('sweep_protocol %r is not the 66-grid misleading per-scene protocol' % sp)
    caps = None
    if a.budget == 'adaptive':
        if sp.get('length_cap') is not None or cfg.get('settle_tmax_override') != a.ceiling:
            invalid.append('adaptive job expected: length_cap %r, settle_tmax_override %r (want None, %r)'
                           % (sp.get('length_cap'), cfg.get('settle_tmax_override'), a.ceiling))
    else:
        caps = dict((k, int(v)) for k, v in (x.split('=') for x in a.caps.split(',')))
        if sp.get('length_cap') != caps:
            invalid.append('length_cap %r, expected %r' % (sp.get('length_cap'), caps))
        if caps.get('rate') != 116:
            invalid.append('the rate cap is %r; the reference cap is 116' % caps.get('rate'))
    if ref.get('grid') != 66 or ref['stage_B'].get('n_each') != 100:
        invalid.append('reference is not the 66-grid, 100-scene necessity artifact')
    ref_fixed = ref.get('fixed_iters')
    if (a.budget == 'adaptive') != (ref_fixed is None):
        invalid.append('reference fixed_iters %r does not match the %s budget' % (ref_fixed, a.budget))
    ref_rows = {r['len']: r for r in ref['stage_B']['by_length']}
    lengths = [int(x) for x in str(a.length).split(',')]
    if dref is not None:
        default_census_checks(d, dref, seeds, invalid)
    for sd in seeds:
        for L in lengths:
            cell = d['per_seed'][str(sd)]['length_sweep'].get('L%d' % L)
            if cell is None:
                invalid.append('seed %d: no cell L%d' % (sd, L)); continue
            missing_arms = [k for k in arm_keys(repairs) if k not in cell]
            if missing_arms:
                invalid.append('seed %d L%d: arms missing %s' % (sd, L, missing_arms)); continue
            rr = ref_rows.get(L)
            line = []
            for key in arm_keys(repairs):
                arm = cell[key]
                name = 'seed %d L%d %s' % (sd, L, key)
                ps = scene_checks(arm, name, rr['n_mislead'] if rr else None, invalid)
                if ps is None:
                    continue
                sm = arm['per_scene_summary']
                if arm.get('stimulus_length') != L:
                    invalid.append('%s: stimulus_length %r' % (name, arm.get('stimulus_length')))
                if arm.get('scene_seed') != 9000 + L:
                    invalid.append('%s: scene_seed %r' % (name, arm.get('scene_seed')))
                if rr and arm.get('scene_generation_attempts') != rr['gen_attempts']:
                    invalid.append('%s: %r generation attempts, reference %r, not the same scenes'
                                   % (name, arm.get('scene_generation_attempts'), rr['gen_attempts']))
                if not all(r['misleading'] and r['pair_valid'] for r in ps):
                    invalid.append('%s: a scene is not a valid misleading pair' % name)
                if sm.get('compute_grid') != 330:
                    invalid.append('%s: compute grid %r' % (name, sm.get('compute_grid')))
                its = [r['iterations'] for r in ps]
                if a.budget == 'adaptive':
                    if sm.get('fixed_iters') is not None or sm.get('t_max') != a.ceiling:
                        invalid.append('%s: fixed_iters %r, t_max %r' % (name, sm.get('fixed_iters'), sm.get('t_max')))
                    if sm.get('n_not_converged'):
                        stop.append('%s: %d scenes reached the ceiling %d without settling (ceiling-bound)'
                                    % (name, sm['n_not_converged'], a.ceiling))
                    if statistics.mean(its) >= CAP_FRACTION * a.ceiling:
                        stop.append('%s: mean iterations %.1f at or above %.0f of the ceiling'
                                    % (name, statistics.mean(its), CAP_FRACTION * a.ceiling))
                else:
                    want = caps.get('rate' if key == 'rate' else key.rsplit('_', 1)[1])
                    if sm.get('fixed_iters') != want or any(i != want for i in its):
                        invalid.append('%s: not every scene ran exactly %r iterations' % (name, want))
                if key != 'rate':
                    spiking_checks(arm, name, key.rsplit('_', 1)[1], invalid, stop)
                c1 = round(sum(1 for r in ps if r['correct']) / len(ps), 4)
                med = round(float(statistics.median(its)), 1)
                line.append('%s crit1 %.4f med-iters %.1f max %d strict %d ties %d' % (
                    key.replace('spiking_all_loci_', ''), c1, med, max(its), sm['strict_wins'], sm['ties']))
                if key == 'rate' and sd in REPRO_SEEDS and rr:
                    rc1, rit = rr['crit1_per_seed'].get(str(sd)), rr['iters_per_seed'].get(str(sd))
                    if c1 != rc1 or med != rit:
                        mismatch.append('%s: crit1 %r iters %r, reference %r %r' % (name, c1, med, rc1, rit))
                    else:
                        print('%s reproduces the reference: crit1 %r, iterations %r' % (name, c1, med))
                # the 1316 check covers every rate seed, 3 and 4 too (no reference numbers for those)
                if (key == 'rate' and a.budget == 'adaptive' and a.ceiling != REF_CEILING_66
                        and max(its) >= REF_CEILING_66):
                    stop.append('%s: rate scene ran %d iters, ceiling %d != ref ceiling %d' % (name, max(its), a.ceiling, REF_CEILING_66))
            print('seed %d L%d | %s' % (sd, L, ' | '.join(line)))
    return finish(invalid, stop, mismatch)


def cmd_caps(a):
    d = load(a.artifact)
    sp = d['config'].get('sweep_protocol') or {}
    if sp.get('grid') != 66 or sp.get('length_cap') is not None or str(d['config'].get('lengths_override')) != '30':
        print('INVALID: not the adaptive 66-grid L30 job (%r, lengths %r)' % (sp, d['config'].get('lengths_override')))
        return 1
    repairs = d['config']['length_repair'].split(',')
    caps, five = {}, {}
    for key in arm_keys(repairs):
        meds = {}
        for sd, e in d['per_seed'].items():
            its = [r['iterations'] for r in e['length_sweep']['L30'][key]['per_scene']]
            meds[int(sd)] = float(statistics.median(its))
        if not all(s in meds for s in REPRO_SEEDS):
            print('INVALID: seeds %s needed, found %s' % (list(REPRO_SEEDS), sorted(meds)))
            return 1
        k = int(math.ceil(statistics.median([meds[s] for s in REPRO_SEEDS])))
        arm = 'rate' if key == 'rate' else key.rsplit('_', 1)[1]
        caps[arm] = k
        print('%-22s per-seed median iterations %s -> cap %d' % (key, meds, k))
    if caps['rate'] != 116:
        print('INVALID: the rule gives %d for the rate arm, not the reference 116' % caps['rate'])
        return 1
    s = ','.join('%s=%d' % (k, v) for k, v in caps.items())
    with open(a.out, 'w') as f:
        f.write(s + '\n')
    print('CAPS %s -> %s' % (s, a.out))
    return 0


def cmd_device(a):
    # cpu and cuda can halt on different steps; the reference has to come from the job's device
    c, p = load(a.cuda), load(a.cpu)
    rc = {r['len']: r for r in c['stage_B']['by_length']}
    rp = {r['len']: r for r in p['stage_B']['by_length']}
    bad = 0
    for L in sorted(set(rc) & set(rp)):
        for k in ('n_mislead', 'gen_attempts', 'crit1_per_seed', 'iters_per_seed'):
            x, y = rc[L][k], rp[L][k]
            if isinstance(x, dict):
                x = {s: v for s, v in x.items() if s in y}
            if x != y:
                bad += 1
                print('L%d %s: cuda %r cpu %r' % (L, k, rc[L][k], rp[L][k]))
    print('DEVICE devices %s / %s, lengths %s, differing fields %d' % (c.get('device'), p.get('device'), sorted(set(rc) & set(rp)), bad))
    print('GATE: PASS' if bad == 0 else 'GATE: STOP')
    return 0 if bad == 0 else 2


def cmd_part2(a):
    if not (a.ref or a.ref_a3):
        sys.exit('part2 needs --ref or --ref-a3')
    d = load(a.artifact)
    ref3 = load(a.ref_a3) if a.ref_a3 else None
    ref = load(a.ref) if a.ref else ref3   # the A3 run's record also carries the rate arm
    invalid, stop = [], []
    seeds, cfg = common_header(d, a, invalid)
    repairs = a.repairs.split(',')
    sp = cfg.get('sweep_protocol') or {}
    if sp.get('grid') != 36 or sp.get('scenes') != 'heldout' or not sp.get('per_scene') or sp.get('length_cap') is not None:
        invalid.append('sweep_protocol %r is not the 36-grid held-out per-scene protocol' % sp)
    if cfg.get('settle_tmax_override') != a.cap:
        invalid.append('settle_tmax_override %r, expected %r' % (cfg.get('settle_tmax_override'), a.cap))
    if ref.get('torch_version') != d.get('torch_version'):
        invalid.append('torch %r differs from the reference %r' % (d.get('torch_version'), ref.get('torch_version')))
    default_census_checks(d, ref, seeds, invalid)
    L = int(a.length)
    for sd in seeds:
        cell = d['per_seed'][str(sd)]['length_sweep'].get('L%d' % L)
        if cell is None:
            invalid.append('seed %d: no cell L%d' % (sd, L)); continue
        line = []
        for key in arm_keys(repairs):
            name = 'seed %d L%d %s' % (sd, L, key)
            if key not in cell:
                invalid.append('%s: missing' % name); continue
            arm = cell[key]
            src = ref3 if (key == 'spiking_all_loci_A3' and ref3 is not None) else ref
            try:
                rarm = src['per_seed'][str(sd)]['length_sweep']['L%d' % L][key]
            except KeyError:
                if key == 'spiking_all_loci_A3' and ref3 is None:
                    rarm = None
                else:
                    invalid.append('%s: the reference has no such arm' % name); continue
            if rarm is not None:
                nl, miss, diff, extra = contained(rarm, arm, allow_extra=('/per_scene', '/per_scene_summary') + ADDED_BY_REPAIR_FLAG)
                if miss or diff or extra:
                    invalid.append('%s: against the reference %d leaves, missing %d, differing %d, extra %d (first %s)'
                                   % (name, nl, len(miss), len(diff), len(extra), (miss + diff + extra)[:1]))
                else:
                    print('%s equal to the reference on all %d leaves' % (name, nl))
            else:
                print('%s has no reference (A3 reference not given); scored, not compared' % name)
            ps = scene_checks(arm, name, None, invalid)
            if ps is None:
                continue
            if key != 'rate':
                spiking_checks(arm, name, key.rsplit('_', 1)[1], invalid, stop)
            sm = arm['per_scene_summary']
            if sm.get('n_not_converged'):
                stop.append('%s: %d scenes reached the ceiling without settling' % (name, sm['n_not_converged']))
            mis = [r for r in ps if r['misleading']]
            misv = [r for r in mis if r['pair_valid']]
            line.append('%s acc %.4f | misleading %d (valid pairs %d) correct %d | strict %d ties %d' % (
                key.replace('spiking_all_loci_', ''), arm['path_accuracy'], len(mis), len(misv),
                sum(1 for r in mis if r['correct']), sm['strict_wins'], sm['ties']))
        print('seed %d L%d | %s' % (sd, L, ' || '.join(line)))
    return finish(invalid, stop)


def cmd_project(a):
    d = load(a.artifact)
    dflt, sweep = 0, 0
    for e in d['per_seed'].values():
        dflt += e['rate']['outer_loop_steps_total'] + sum(v['outer_loop_steps_total'] for v in e['spike'].values())
        for cell in e.get('length_sweep', {}).values():
            sweep += sum(v['outer_loop_steps_total'] for v in cell.values())
    # the default census runs on the 36 grid; take it out at the rate recorded there
    ms = 1000.0 * max(a.elapsed - dflt * MS_PER_STEP_36 / 1000.0, 0.0) / sweep
    remaining = 100 * (sum(EST_STEPS_ADAPTIVE.values()) * 5 + EST_STEPS_CAPPED * 25) - 100 * EST_STEPS_ADAPTIVE[30] * 3
    hours = (remaining * ms / 1000.0 + 25 * 15500 * MS_PER_STEP_36 / 1000.0) / 3600.0
    print('PROJECT %d sweep steps (66 grid) + %d default-census steps (36 grid) in %.0f s -> %.2f ms per '
          '66-grid step (%.2fx the 36-grid %.1f ms); remaining part1 ~%d steps -> %.1f h'
          % (sweep, dflt, a.elapsed, ms, ms / MS_PER_STEP_36, MS_PER_STEP_36, remaining, hours))
    if a.budget_hours is not None and hours > a.budget_hours:
        print('STOP: projected %.1f h exceeds the budget %.1f h' % (hours, a.budget_hours))
        print('GATE: STOP'); return 2
    print('GATE: PASS'); return 0


def cmd_smoke(a):
    # plumbing check of a short cpu run
    d = load(a.artifact)
    invalid = []
    sp = d['config'].get('sweep_protocol') or {}
    caps = dict((k, int(v)) for k, v in (x.split('=') for x in a.caps.split(',')))
    if sp.get('grid') != 66 or sp.get('scenes') != 'misleading' or sp.get('length_cap') != caps or not sp.get('per_scene'):
        invalid.append('sweep_protocol %r' % sp)
    L = int(a.length)
    for sd, e in d['per_seed'].items():
        cell = e['length_sweep']['L%d' % L]
        if sorted(cell) != sorted(arm_keys(['A2', 'A3'])):
            invalid.append('seed %s arms %s' % (sd, sorted(cell)))
            continue
        for key, arm in cell.items():
            name = 'seed %s %s' % (sd, key)
            ps = scene_checks(arm, name, a.n, invalid)
            if ps is None:
                continue
            want = caps['rate' if key == 'rate' else key.rsplit('_', 1)[1]]
            sm = arm['per_scene_summary']
            if sm.get('fixed_iters') != want or any(r['iterations'] != want for r in ps):
                invalid.append('%s: iterations %s, cap %r' % (name, [r['iterations'] for r in ps], want))
            if sm.get('compute_grid') != 330 or arm.get('scene_seed') != 9000 + L or arm.get('scene_generation_attempts') is None:
                invalid.append('%s: grid %r, scene seed %r, attempts %r' % (name, sm.get('compute_grid'), arm.get('scene_seed'), arm.get('scene_generation_attempts')))
            if arm.get('stimuli_excluded_by_solvability_filter') is not None:
                invalid.append('%s: solvability exclusions recorded for misleading scenes' % name)
            if not all(r['misleading'] and r['pair_valid'] for r in ps):
                invalid.append('%s: a scene is not a valid misleading pair' % name)
            print('%s: n %d, iterations %s, correct %d, strict %d, ties %d' % (
                name, len(ps), sorted({r['iterations'] for r in ps}), sum(r['correct'] for r in ps), sm['strict_wins'], sm['ties']))
        for key in ('rate', 'spike', 'warm_active_current_median'):
            if key not in e:
                invalid.append('seed %s: default census %s missing' % (sd, key))
    return finish(invalid, [])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('smoke'); p.add_argument('artifact'); p.add_argument('--caps', required=True)
    p.add_argument('--length', default='30'); p.add_argument('--n', type=int, default=2)
    p = sub.add_parser('regress'); p.add_argument('a'); p.add_argument('b')
    p = sub.add_parser('part1'); p.add_argument('artifact')
    p.add_argument('--seeds', required=True); p.add_argument('--length', required=True)
    p.add_argument('--budget', choices=['adaptive', 'capped'], required=True)
    p.add_argument('--ceiling', type=int, default=REF_CEILING_66); p.add_argument('--caps')
    p.add_argument('--repairs', default='A2,A3'); p.add_argument('--ref', required=True)
    p.add_argument('--default-ref', default=None, help='default-census record for the warm-current comparison')
    p = sub.add_parser('caps'); p.add_argument('artifact'); p.add_argument('--out', required=True)
    p = sub.add_parser('device'); p.add_argument('cuda'); p.add_argument('cpu')
    p = sub.add_parser('part2'); p.add_argument('artifact')
    p.add_argument('--seeds', required=True); p.add_argument('--length', required=True)
    p.add_argument('--cap', type=int, default=2400); p.add_argument('--repairs', default='A2')
    p.add_argument('--ref', default=None); p.add_argument('--ref-a3')
    p = sub.add_parser('project'); p.add_argument('artifact')
    p.add_argument('--elapsed', type=float, required=True); p.add_argument('--budget-hours', type=float)
    a = ap.parse_args()
    return {'regress': cmd_regress, 'part1': cmd_part1, 'caps': cmd_caps, 'device': cmd_device,
            'part2': cmd_part2, 'project': cmd_project, 'smoke': cmd_smoke}[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
