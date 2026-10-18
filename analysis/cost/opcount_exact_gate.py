# exact sop count of the loop at T_sub=1, gate per seed + aggregate
# exit 0 pass, 1 invalid, 2 stop
import argparse
import json
import math
import sys

ONES = 'sops_exact_ones_kernel_binary_unmatched'
NZW = 'sops_exact_nonzero_weights_binary_unmatched'
NEW_LAYER_KEYS = {'binary_unmatched_calls_counted_exactly', 'binary_unmatched_calls_exact_unavailable',
                  ONES, NZW, 'input_binary_on_every_call', ONES + '_per_inference', NZW + '_per_inference'}
NEW_TOTAL_KEYS = {ONES, ONES + '_per_inference', NZW, NZW + '_per_inference',
                  'binary_unmatched_layers_in_total', 'binary_unmatched_layers_excluded_for_nonbinary_calls',
                  'binary_unmatched_layers_with_exact_unavailable'}
CELL_KEYS_ADDED_SINCE_REF = {'stimulus_length', 'stimuli_excluded_by_solvability_filter'}
# weight-shape bracket per seed, per inference, worked out before the exact count existed
WS_UPPER = {0: 1226668.04, 1: 1158819.495, 2: 1180076.735, 3: 1182050.17, 4: 1198826.305}
WS_LOWER = {0: 354095.41, 1: 333975.5, 2: 340377.27, 3: 340523.22, 4: 346030.39}
WS_MEAN_LOWER, WS_MEAN_UPPER = 343000.358, 1189288.149
WS_TOL = 0.01  # bracket recorded to two or three decimals
READOUT_PREFIX = 'sidecar.output_layer.skip.'
LOOP_PREFIX = 'sidecar.'


def leaves(x, p=''):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, p + '/' + str(k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, p + '/' + str(i))
    else:
        yield p, x


def allowed_extra(path, cell_level=True):
    parts = path.strip('/').split('/')
    if parts[0] == 'synapse_layers' and len(parts) >= 3:
        return parts[2] in NEW_LAYER_KEYS
    if parts[0] == 'totals' and len(parts) >= 2:
        return parts[1] in NEW_TOTAL_KEYS
    return cell_level and len(parts) == 1 and parts[0] in CELL_KEYS_ADDED_SINCE_REF


def compare_existing(new, ref, label, cell_level=True):
    # every ref leaf present and equal in new, extras only from the named sets
    a, b = dict(leaves(new)), dict(leaves(ref))
    missing = sorted(k for k in b if k not in a)
    differ = sorted(k for k in b if k in a and a[k] != b[k])
    extra = sorted(k for k in a if k not in b)
    bad_extra = [k for k in extra if not allowed_extra(k, cell_level)]
    print('%-16s reference leaves %d, present and equal %d, missing %d, differing %d, added %d (unexpected %d)' % (
        label, len(b), len(b) - len(missing) - len(differ), len(missing), len(differ), len(extra), len(bad_extra)))
    msgs = []
    for k in missing[:5]:
        msgs.append('%s: leaf %s missing' % (label, k))
    for k in differ[:5]:
        msgs.append('%s: leaf %s is %r, reference %r' % (label, k, a[k], b[k]))
    for k in bad_extra[:5]:
        msgs.append('%s: unexpected added leaf %s' % (label, k))
    return (len(missing) + len(differ) + len(bad_extra)) == 0, msgs, len(b)


# per-spike reach of one input position, from the layer's own recorded fields
def _pair(v):
    return (int(v[0]), int(v[1])) if isinstance(v, list) else (int(v), int(v))


def _taps_reach(n_in, n_out, k, s, p, d, transposed):
    reach = []
    for i in range(n_in):
        c = 0
        for t in range(k):
            if transposed:
                o = i * s - p + t * d
                c += 1 if 0 <= o < n_out else 0
            else:
                num = i + p - t * d
                c += 1 if (num % s == 0 and 0 <= num // s < n_out) else 0
        reach.append(c)
    return min(reach), max(reach)


def reach_bounds(d):
    # (min, max) synapse activations per input spike, C_out included. square layers only
    tr = d['module_type'] == 'ConvTranspose2d'
    w = d['weight_shape']
    c_in, c_out = (w[0], w[1]) if tr else (w[1], w[0])
    kh, kw = w[2], w[3]
    calls = d['calls']
    hw_in = d['input_elements_total'] / float(calls * c_in)
    hw_out = d['output_elements_total'] / float(calls * c_out)
    n_in, n_out = int(round(math.sqrt(hw_in))), int(round(math.sqrt(hw_out)))
    if n_in * n_in != int(round(hw_in)) or n_out * n_out != int(round(hw_out)):
        return None
    sh, sw = _pair(d['stride'])
    dh, dw = _pair(d['dilation'])
    pad = d['padding']
    if isinstance(pad, str):
        ph, pw = (dh * (kh - 1) // 2, dw * (kw - 1) // 2) if pad == 'same' else (0, 0)
    else:
        ph, pw = _pair(pad)
    lo_h, hi_h = _taps_reach(n_in, n_out, kh, sh, ph, dh, tr)
    lo_w, hi_w = _taps_reach(n_in, n_out, kw, sw, pw, dw, tr)
    return lo_h * lo_w * c_out, hi_h * hi_w * c_out


def loop_figures(cell, l9):
    # per inference over the nine binary loop layers, both conventions, split recurrent / readout
    syn, fc = cell['synapse_layers'], float(cell['forward_calls'])
    out = {'forward_calls': int(cell['forward_calls'])}
    for part, names in (('loop', l9), ('recurrent', [k for k in l9 if not k.startswith(READOUT_PREFIX)]),
                        ('readout', [k for k in l9 if k.startswith(READOUT_PREFIX)])):
        out[part + '_layers'] = sorted(names)
        out[part + '_ones_per_inference'] = sum(syn[k][ONES] for k in names) / fc
        out[part + '_nzw_per_inference'] = sum(syn[k][NZW] for k in names) / fc
        out[part + '_macs_dense_per_inference'] = sum(syn[k]['macs_dense'] for k in names) / fc
        out[part + '_upper_avg_fanout_per_inference'] = sum(
            syn[k]['input_nonzero_elements'] * syn[k]['fanout_avg_from_weight_shape'] for k in names) / fc
    return out


def check_cell_new_fields(cell, l9, invalid, stop, label):
    syn, tot = cell['synapse_layers'], cell['totals']
    for k, d in syn.items():
        miss = sorted(NEW_LAYER_KEYS - set(d))
        if miss:
            invalid.append('%s: layer %s lacks new fields %s' % (label, k, miss))
    miss = sorted(NEW_TOTAL_KEYS - set(tot))
    if miss:
        invalid.append('%s: totals lack new fields %s' % (label, miss))
        return None
    lower = 0.0
    for k in l9:
        d = syn[k]
        if d['binary_unmatched_calls_counted_exactly'] != d['binary_nonzero_calls_matched_to_no_locus']:
            invalid.append('%s %s: %d calls counted exactly, %d binary unmatched calls recorded' % (
                label, k, d['binary_unmatched_calls_counted_exactly'], d['binary_nonzero_calls_matched_to_no_locus']))
        if d['binary_unmatched_calls_exact_unavailable'] != 0:
            invalid.append('%s %s: %d calls with the exact count unavailable' % (label, k, d['binary_unmatched_calls_exact_unavailable']))
        if not d['input_binary_on_every_call']:
            invalid.append('%s %s: listed binary-valued but input_binary_on_every_call is false' % (label, k))
        rb = reach_bounds(d)
        if rb is None:
            invalid.append('%s %s: geometry is not square, reach bounds not computed' % (label, k)); continue
        lo, hi = rb
        nnz = d['input_nonzero_elements']
        ones, nzw = d[ONES], d[NZW]
        lower += nnz * lo
        ok = nnz * lo <= ones <= nnz * hi and (lo != hi or ones == nnz * hi)
        print('    %-32s spikes %9d  reach [%4d, %4d]  weight slots %12d  non-zero synapses %12d  %s' % (
            k, nnz, lo, hi, ones, nzw, 'ok' if ok else 'out of bounds'))
        if not ok:
            invalid.append('%s %s: weight-slot count %d outside [%d, %d]' % (label, k, ones, nnz * lo, nnz * hi))
        if hi != d['fanout_avg_from_weight_shape']:
            stop.append('%s %s: geometric max reach %d differs from fanout_avg %r' % (label, k, hi, d['fanout_avg_from_weight_shape']))
        if not (0 <= nzw <= ones):
            invalid.append('%s %s: non-zero-synapse count %d not in [0, %d]' % (label, k, nzw, ones))
    summed = tot['binary_unmatched_layers_in_total']
    if sum(syn[k][ONES] for k in summed) != tot[ONES] or sum(syn[k][NZW] for k in summed) != tot[NZW]:
        invalid.append('%s: totals are not the sum of the listed layers' % label)
    if tot[ONES + '_per_inference'] != tot[ONES] / float(cell['forward_calls']):
        invalid.append('%s: total per inference is not total / forward_calls' % label)
    active = sorted(k for k in l9 if syn[k]['input_nonzero_elements'] > 0)
    loop_summed = sorted(k for k in summed if k.startswith(LOOP_PREFIX))
    if loop_summed != active:
        stop.append('%s: summed loop layers %s != active binary loop layers %s' % (label, loop_summed, active))
    other = sorted(k for k in summed if not k.startswith(LOOP_PREFIX))
    if other:
        # seeds 3, 4: ff.ff0 sees the 0/1 stimulus
        print('    totals also sum non-loop layers %s (%d weight slots), not in the loop figure' % (
            other, sum(syn[k][ONES] for k in other)))
    exp_excl = sorted(k for k, d in syn.items() if not d['input_binary_on_every_call'] and d[ONES] > 0)
    if sorted(tot['binary_unmatched_layers_excluded_for_nonbinary_calls']) != exp_excl:
        invalid.append('%s: excluded list does not match the per-layer fields' % label)
    if tot['binary_unmatched_layers_with_exact_unavailable']:
        stop.append('%s: layers with an unavailable exact count: %s' % (label, tot['binary_unmatched_layers_with_exact_unavailable']))
    return lower / float(cell['forward_calls'])


def job(a):
    d = json.load(open(a.artifact))
    invalid, stop = [], []
    cfg, run = d.get('config', {}), d.get('_runner', {})
    want_n = 2 if a.smoke else 200
    want_dev = 'cpu' if a.smoke else 'cuda'
    for key, got, exp in (('config.seeds', cfg.get('seeds'), [a.seed]), ('config.heldout_n', cfg.get('heldout_n'), want_n),
                          ('config.tsub_sweep', cfg.get('tsub_sweep'), True), ('config.layers', cfg.get('layers'), ['y0', 'y1', 'y2']),
                          ('device', d.get('device'), want_dev), ('mode', d.get('mode'), 'real'),
                          ('_runner.tsub_values', run.get('tsub_values'), [1]),
                          ('_runner.tsub1_ratio_controls', run.get('tsub1_ratio_controls'), []),
                          ('_runner.count_binary_unmatched', run.get('count_binary_unmatched'), True),
                          ('_runner.counter_from_repository', run.get('counter_from_repository'), True)):
        if got != exp:
            invalid.append('%s is %r, expected %r' % (key, got, exp))
    for flag in ('recovered_arms', 'all_loci_arms', 'length_sweep'):
        if cfg.get(flag):
            invalid.append('config.%s set, want tsub sweep only' % flag)
    print('artifact %s | head %s | torch %s | device %s | counter %s | census %s' % (
        a.artifact, d.get('measured_at_head'), d.get('torch_version'), d.get('device'),
        str(run.get('counter_sha256'))[:16], str(run.get('census_sha256'))[:16]))
    e = d.get('per_seed', {}).get(str(a.seed))
    if e is None:
        invalid.append('seed %d missing' % a.seed)
        return report(invalid, stop)
    if sorted(e.get('tsub_sweep', {})) != ['T1']:
        invalid.append('tsub_sweep cells are %s, expected only T1' % sorted(e.get('tsub_sweep', {})))
        return report(invalid, stop)
    cell = e['tsub_sweep']['T1']
    if a.smoke:
        l9 = sorted(k for k in cell['loop_layers_binary_valued'])
        print('smoke: %d binary-valued loop layers: %s' % (len(l9), l9))
        if not l9:
            invalid.append('smoke: no binary loop input')
        if cell.get('t_sub') != 1:
            invalid.append('smoke: t_sub is %r' % cell.get('t_sub'))
        check_cell_new_fields(cell, l9, invalid, stop, 'T1')
        f = loop_figures(cell, l9)
        print('smoke loop per inference: weight slots %.3f, non-zero synapses %.3f, upper (avg fan-out) %.3f' % (
            f['loop_ones_per_inference'], f['loop_nzw_per_inference'], f['loop_upper_avg_fanout_per_inference']))
        return report(invalid, stop)
    ref = json.load(open(a.ref))
    if ref.get('torch_version') != d.get('torch_version'):
        invalid.append('torch %r differs from the reference %r' % (d.get('torch_version'), ref.get('torch_version')))
    r = ref['per_seed'][str(a.seed)]
    for label, new, old, lvl in (('warm currents', e['warm_active_current_median'], r['warm_active_current_median'], False),
                                 ('rate', e['rate'], r['rate'], True),
                                 ('spike y0', e['spike']['y0'], r['spike']['y0'], True),
                                 ('spike y1', e['spike']['y1'], r['spike']['y1'], True),
                                 ('spike y2', e['spike']['y2'], r['spike']['y2'], True),
                                 ('T1', cell, r['tsub_sweep']['T1'], True)):
        ok, msgs, _n = compare_existing(new, old, label, lvl)
        if not ok:
            invalid.extend(msgs)
    for label, new, old in (('calibration', d.get('calibration'), ref.get('calibration')),):
        ok, msgs, _n = compare_existing(new, old, label, False)
        if not ok:
            invalid.extend(msgs)
    l9 = sorted(r['tsub_sweep']['T1']['loop_layers_binary_valued'])
    if len(l9) != 9 or any(cell['synapse_layers'][k]['input_nonzero_elements'] == 0 for k in l9):
        stop.append('ref has %d binary loop layers or one is silent, want 9 active' % len(l9))
    lower = check_cell_new_fields(cell, l9, invalid, stop, 'T1')
    f = loop_figures(cell, l9)
    up = f['loop_upper_avg_fanout_per_inference']
    if a.seed in WS_UPPER and abs(up - WS_UPPER[a.seed]) > WS_TOL:
        invalid.append('recomputed upper bound %.3f differs from the recorded bracket %.3f' % (up, WS_UPPER[a.seed]))
    if lower is not None and a.seed in WS_LOWER and abs(lower - WS_LOWER[a.seed]) > WS_TOL:
        invalid.append('recomputed lower bound %.3f differs from the recorded bracket %.3f' % (lower, WS_LOWER[a.seed]))
    ex = f['loop_ones_per_inference']
    if lower is not None and not (lower <= ex <= up):
        invalid.append('loop weight-slot count %.3f per inference outside [%.3f, %.3f]' % (ex, lower, up))
    print('seed %d T1 | accuracy %.4f | loop per inference: weight slots %.3f in [%.3f, %.3f]; non-zero synapses %.3f; '
          'recurrent %.3f / %.3f; readout %.3f / %.3f; MACs (nine layers) %.1f' % (
              a.seed, cell['path_accuracy'], ex, lower or float('nan'), up, f['loop_nzw_per_inference'],
              f['recurrent_ones_per_inference'], f['recurrent_nzw_per_inference'],
              f['readout_ones_per_inference'], f['readout_nzw_per_inference'], f['loop_macs_dense_per_inference']))
    return report(invalid, stop)


def report(invalid, stop):
    for m in invalid:
        print('INVALID: ' + m)
    for m in stop:
        print('STOP: ' + m)
    if invalid:
        print('GATE: INVALID'); return 1
    if stop:
        print('GATE: STOP'); return 2
    print('GATE: PASS'); return 0


def aggregate(paths, ref_path, summary_out):
    ref = json.load(open(ref_path))
    per_seed = {}
    for p in paths:
        d = json.load(open(p))
        for sd, e in d['per_seed'].items():
            if sd in per_seed:
                print('INVALID: seed %s appears twice' % sd); return 1
            l9 = sorted(ref['per_seed'][sd]['tsub_sweep']['T1']['loop_layers_binary_valued'])
            cell = e['tsub_sweep']['T1']
            f = loop_figures(cell, l9)
            f['lower_min_reach_per_inference'] = sum(
                cell['synapse_layers'][k]['input_nonzero_elements'] * reach_bounds(cell['synapse_layers'][k])[0]
                for k in l9) / float(cell['forward_calls'])
            f['per_layer_ones_per_inference'] = {k: cell['synapse_layers'][k][ONES + '_per_inference'] for k in l9}
            f['per_layer_nzw_per_inference'] = {k: cell['synapse_layers'][k][NZW + '_per_inference'] for k in l9}
            f['totals_ones_per_inference'] = cell['totals'][ONES + '_per_inference']
            f['totals_nzw_per_inference'] = cell['totals'][NZW + '_per_inference']
            f['sops_exact_spike_driven_per_inference'] = cell['totals']['sops_exact_spike_driven_per_inference']
            f['path_accuracy'] = cell['path_accuracy']
            f['source'] = p
            per_seed[sd] = f
    seeds = sorted(per_seed, key=int)
    if seeds != ['0', '1', '2', '3', '4']:
        print('INVALID: seeds %s, expected 0 to 4' % seeds); return 1
    keys = [k for k, v in per_seed['0'].items() if k.endswith('_per_inference') and isinstance(v, (int, float))]
    mean = {k: sum(per_seed[s][k] for s in seeds) / 5.0 for k in keys}
    layer_mean = {}
    for kind in ('per_layer_ones_per_inference', 'per_layer_nzw_per_inference'):
        layer_mean[kind] = {L: sum(per_seed[s][kind][L] for s in seeds) / 5.0 for L in per_seed['0'][kind]}
    ok = WS_MEAN_LOWER <= mean['loop_ones_per_inference'] <= WS_MEAN_UPPER
    ok = ok and abs(mean['loop_upper_avg_fanout_per_inference'] - WS_MEAN_UPPER) <= WS_TOL
    ok = ok and abs(mean['lower_min_reach_per_inference'] - WS_MEAN_LOWER) <= WS_TOL
    for s in seeds:
        gap = per_seed[s]['totals_ones_per_inference'] - per_seed[s]['loop_ones_per_inference']
        per_seed[s]['totals_minus_loop_ones_per_inference'] = gap
        if abs(gap) > 1e-6:
            print('seed %s: totals - loop = %.3f per inference (ff.ff0)' % (s, gap))
    for k in sorted(mean):
        print('seed-mean %-46s %.3f' % (k, mean[k]))
    print('ratio weight slots / MACs, nine layers: %.7f; recurrent %.7f; readout %.7f' % (
        mean['loop_ones_per_inference'] / mean['loop_macs_dense_per_inference'],
        mean['recurrent_ones_per_inference'] / mean['recurrent_macs_dense_per_inference'],
        mean['readout_ones_per_inference'] / mean['readout_macs_dense_per_inference']))
    print('weight-shape bracket [%.3f, %.3f] holds for the seed-mean: %s' % (WS_MEAN_LOWER, WS_MEAN_UPPER, ok))
    if summary_out:
        json.dump({'seed_mean': mean, 'per_layer_seed_mean': layer_mean, 'per_seed': per_seed,
                   'weight_shape_bracket': [WS_MEAN_LOWER, WS_MEAN_UPPER], 'bracket_holds': ok}, open(summary_out, 'w'), indent=2)
        print('wrote ' + summary_out)
    print('GATE: PASS' if ok else 'GATE: INVALID')
    return 0 if ok else 1


def compare_smoke(head, off, off2, on):
    A, B, B2, C = (json.load(open(p)) for p in (head, off, off2, on))
    for x in (A, B, B2, C):
        x.pop('_runner', None)
    bad = 0
    a, b, b2, c = (dict(leaves(x)) for x in (A, B, B2, C))
    for label, x, y in (('determinism: new counter, flag off, two runs', b, b2),
                        ('head counter vs new counter, flag off', a, b)):
        diff = sorted(k for k in set(x) | set(y) if x.get(k) != y.get(k))
        print('%-52s leaves %d / %d, differing %d' % (label, len(x), len(y), len(diff)))
        for k in diff[:10]:
            print('    %s: %r against %r' % (k, x.get(k), y.get(k)))
        bad += len(diff)
    missing = sorted(k for k in a if k not in c)
    differ = sorted(k for k in a if k in c and a[k] != c[k])
    extra = sorted(k for k in c if k not in a)

    def _ok_extra(k):
        parts = k.strip('/').split('/')
        # arms/<arm>/synapse_layers/<L>/<key> or arms/<arm>/totals/<key>
        if len(parts) >= 5 and parts[0] == 'arms' and parts[2] == 'synapse_layers':
            return parts[4] in NEW_LAYER_KEYS
        if len(parts) >= 4 and parts[0] == 'arms' and parts[2] == 'totals':
            return parts[3] in NEW_TOTAL_KEYS
        return False
    bad_extra = [k for k in extra if not _ok_extra(k)]
    print('%-52s leaves %d, missing %d, differing %d, added %d (unexpected %d)' % (
        'head counter vs new counter, flag on', len(a), len(missing), len(differ), len(extra), len(bad_extra)))
    for k in (missing + differ + bad_extra)[:10]:
        print('    %s: %r against %r' % (k, a.get(k), c.get(k)))
    bad += len(missing) + len(differ) + len(bad_extra)
    if not extra:
        # only shows the flag got through, counting is checked elsewhere
        print('    flag on, no leaf added')
        bad += 1
    print('COMPARE-SMOKE: %s' % ('PASS' if bad == 0 else 'FAIL'))
    return 0 if bad == 0 else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('artifact', nargs='?')
    ap.add_argument('--seed', type=int)
    ap.add_argument('--ref')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--aggregate', nargs='+')
    ap.add_argument('--summary-out')
    ap.add_argument('--compare-smoke', nargs=4)
    a = ap.parse_args()
    if a.compare_smoke:
        return compare_smoke(*a.compare_smoke)
    if a.aggregate:
        return aggregate(a.aggregate, a.ref, a.summary_out)
    return job(a)


if __name__ == '__main__':
    sys.exit(main())
