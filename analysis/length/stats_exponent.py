# log-log exponent of loop spikes/inference, fit stats, no numpy
import json
import math
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(REPO, "analysis", "length", "stats_exponent.json")
REC = 'analysis/length/length_sweep_L030_L150_A3.json'
ITREC = 'analysis/length/length_sweep_iterations_36.json'
RAWDIR = 'results/matched_length'
LENGTHS = (30, 60, 90, 120, 150)
NETS = (0, 1, 2, 3, 4)
ARM = 'spiking_all_loci_A3'
# loop spikes: loci whose name starts with this (y0, y1, y2 of the sidecar loop)
LOOP_PREFIX = 'sidecar.'

CHECKS = []


def repo_path(rel):
    return os.path.join(REPO, *rel.split('/'))


def check(name, ok, detail=''):
    CHECKS.append((name, bool(ok), detail))
    print('  [%s] %s%s' % ('ok' if ok else 'FAIL', name, ('  ' + detail) if detail else ''))


def close(a, b, rel=1e-9, abs_=1e-12):
    return abs(a - b) <= max(abs_, rel * max(abs(a), abs(b)))


# t distribution by hand

def t_logpdf(x, df):
    return (math.lgamma((df + 1) / 2.0) - math.lgamma(df / 2.0) - 0.5 * math.log(df * math.pi)
            - (df + 1) / 2.0 * math.log1p(x * x / df))


def simpson(f, a, b, n=20000):
    if n % 2:
        n += 1
    h = (b - a) / n
    s = f(a) + f(b)
    for i in range(1, n):
        s += (4 if i % 2 else 2) * f(a + i * h)
    return s * h / 3.0


def t_upper_tail(t, df):
    # P(T > t), t >= 0. x = t/s, s in (0, 1]: int_t^inf f(x) dx = int_0^1 f(t/s) t/s^2 ds
    if t <= 0:
        return 0.5
    def g(s):
        if s <= 0:
            return 0.0
        x = t / s
        return math.exp(t_logpdf(x, df)) * t / (s * s)
    return simpson(g, 0.0, 1.0, 40000)


def t_log10_upper_tail(t, df):
    # log10 P(T > t), large t (tail underflows)
    # tail = f(t) int_0^inf exp(logf(t+u) - logf(t)) du, the integrand decays monotonically
    lf0 = t_logpdf(t, df)
    # decay scale: d/dx logf = -(df+1) x / (df + x^2)
    rate = (df + 1) * t / (df + t * t)
    span = 60.0 / rate
    integral = simpson(lambda u: math.exp(t_logpdf(t + u, df) - lf0), 0.0, span, 20000)
    return (lf0 + math.log(integral)) / math.log(10)


def t_cdf_df3_closed(t):
    # closed form at df 3, to cross-check the integral
    r3 = math.sqrt(3.0)
    return 0.5 + (1.0 / math.pi) * (t / (r3 * (1 + t * t / 3.0)) + math.atan(t / r3))


def t_ppf975(df):
    lo, hi = 0.0, 50.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if t_upper_tail(mid, df) > 0.025:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


# least squares

def ols(xs, ys, t975=None):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    icept = my - slope * mx
    resid = [y - (icept + slope * x) for x, y in zip(xs, ys)]
    sse = sum(r * r for r in resid)
    sst = sum((y - my) ** 2 for y in ys)
    df = n - 2
    se = math.sqrt(sse / df / sxx)
    r2 = 1.0 - sse / sst
    adj = 1.0 - (1.0 - r2) * (n - 1) / df
    tstat = slope / se
    if t975 is None:
        t975 = t_ppf975(df)
    out = dict(n=n, df=df, slope=slope, intercept=icept, se=se, sse=sse, sst=sst, r2=r2,
               adj_r2=adj, t=tstat, t975=t975, ci95=[slope - t975 * se, slope + t975 * se])
    tail = t_upper_tail(abs(tstat), df)
    if tail > 1e-280:
        out['p_two_sided'] = 2.0 * tail
    else:
        out['p_two_sided'] = 0.0
    out['log10_p_two_sided'] = math.log10(2.0) + (math.log10(tail) if tail > 1e-280
                                                    else t_log10_upper_tail(abs(tstat), df))
    return out


def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def pearson(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / math.sqrt(sxx * syy)


# L30 is one file for all nets, the rest one per net

def raw_files():
    out = []
    out.append((RAWDIR + '/p2_L030_cap2400.json', 30, NETS))
    for L in LENGTHS[1:]:
        for n in NETS:
            out.append((RAWDIR + '/p2_L%03d_s%d_cap2400.json' % (L, n), L, (n,)))
    return out


def main():
    print('stats_exponent.py')
    rec = json.load(open(repo_path(REC)))
    ex = rec['paired'][0]['loglog_exponent_loop_spikes']
    rows = {r['length']: r for r in rec['rows']}
    check('record lengths 30 to 150', sorted(rows) == list(LENGTHS))

    print('\n1. loop spikes per inference from the raw job files')
    cell = {}
    scenes = {'rate': [], ARM: []}
    for path, L, nets in raw_files():
        j = json.load(open(repo_path(path)))
        for n in nets:
            blk = j['per_seed'][str(n)]['length_sweep']['L%d' % L]
            a = blk[ARM]
            loop_keys = sorted(k for k in a['loci'] if k.startswith(LOOP_PREFIX))
            loop = sum(a['loci'][k]['spikes'] for k in loop_keys)
            allsp = sum(v['spikes'] for v in a['loci'].values())
            cell[(n, L)] = dict(loop_keys=loop_keys, loop_spikes=loop, forward_calls=a['forward_calls'],
                                loop_pi=loop / a['forward_calls'], acc=a['path_accuracy'],
                                iters_pi=a['outer_loop_steps_per_inference'],
                                iters_total=a['outer_loop_steps_total'],
                                spikes_all_loci=a['totals']['spikes_all_loci'], sum_loci=allsp)
            for arm in ('rate', ARM):
                for s in blk[arm]['per_scene']:
                    scenes[arm].append((L, n, s['iterations']))
    check('25 network-length cells', len(cell) == 25)
    check('three loop loci per cell',
          all(c['loop_keys'] == ['sidecar.hidden1.neuron', 'sidecar.hidden2.neuron', 'sidecar.input_layer.neuron']
              for c in cell.values()))
    check('sum of loci == totals.spikes_all_loci',
          all(c['sum_loci'] == c['spikes_all_loci'] for c in cell.values()))
    for L in LENGTHS:
        vals = [cell[(n, L)]['loop_pi'] for n in NETS]
        recv = rows[L][ARM]['loop_spikes_pi_per_seed']
        print('  L%-3d per network %s  mean %.3f' % (L, ['%.3f' % v for v in vals], sum(vals) / 5))
        check('L%d loop spikes per net == record' % L,
              all(close(a, b, rel=1e-9) for a, b in zip(vals, recv)))
        check('L%d mean == record' % L,
              close(sum(vals) / 5, rows[L][ARM]['loop_spikes_pi_mean'], rel=1e-9))
        check('L%d acc == record' % L,
              all(close(cell[(n, L)]['acc'], rows[L][ARM]['acc_per_seed'][n]) for n in NETS))

    print('\n2. ols of log mean loop spikes on log length, five points')
    xs = [math.log(L) for L in LENGTHS]
    means = [sum(cell[(n, L)]['loop_pi'] for n in NETS) / 5 for L in LENGTHS]
    ys = [math.log(m) for m in means]
    # t 0.975 quantile, df 3
    T975_3 = 3.1824463
    fit = ols(xs, ys, t975=ex['t975'])
    for k in ('n', 'df', 'slope', 'intercept', 'se', 'r2', 'adj_r2', 't', 'p_two_sided', 't975', 'ci95'):
        print('  %-12s %r' % (k, fit[k]))
    check('slope == record (1e-9 rel)', close(fit['slope'], ex['slope']))
    check('intercept == record', close(fit['intercept'], ex['intercept']))
    check('se == record', close(fit['se'], ex['se'], rel=1e-8))
    check('ci95 == record', close(fit['ci95'][0], ex['ci95'][0], rel=1e-8) and close(fit['ci95'][1], ex['ci95'][1], rel=1e-8))
    check('n 5, df 3 == record', fit['n'] == ex['n_points'] == 5 and fit['df'] == ex['df'] == 3)
    tq = t_ppf975(3)
    check('t975 df 3 by bisection = 3.1824463', abs(tq - T975_3) < 1e-6, '%.7f' % tq)
    check('record t975 = 3.1824463 (7 dp)', abs(ex['t975'] - T975_3) < 1e-7)
    p_closed = 2.0 * (1.0 - t_cdf_df3_closed(abs(fit['t'])))
    check('p integral == df 3 closed form (1e-6 rel)',
          close(fit['p_two_sided'], p_closed, rel=1e-6), 'integral %.6e closed %.6e' % (fit['p_two_sided'], p_closed))
    check('r2 rounds to 0.9996', round(fit['r2'], 4) == 0.9996, '%.6f' % fit['r2'])
    check('exponent 1.896, ci [1.824, 1.968]',
          '%.3f' % fit['slope'] == '1.896' and '%.3f' % fit['ci95'][0] == '1.824' and '%.3f' % fit['ci95'][1] == '1.968')

    print('\n3. per-network ols, df 3')
    per = {}
    for n in NETS:
        yn = [math.log(cell[(n, L)]['loop_pi']) for L in LENGTHS]
        f = ols(xs, yn, t975=T975_3)
        per[str(n)] = f
        print('  network %d: slope %.4f se %.4f r2 %.5f CI [%.3f, %.3f] t %.1f p %.2e' % (
            n, f['slope'], f['se'], f['r2'], f['ci95'][0], f['ci95'][1], f['t'], f['p_two_sided']))
    pslopes = [per[str(n)]['slope'] for n in NETS]
    mean_ps = sum(pslopes) / 5
    sd_ps = math.sqrt(sum((s - mean_ps) ** 2 for s in pslopes) / 4)
    print('  mean of per-network slopes %.4f, SD (n-1) %.4f' % (mean_ps, sd_ps))
    t4 = t_ppf975(4)
    net_ci = [mean_ps - t4 * sd_ps / math.sqrt(5), mean_ps + t4 * sd_ps / math.sqrt(5)]
    print('  mean net slope ci95 (t975 df4 %.4f) [%.3f, %.3f]' % (t4, net_ci[0], net_ci[1]))
    print('  per-network 95%% intervals containing 2: %s' % [n for n in NETS if per[str(n)]['ci95'][0] <= 2.0 <= per[str(n)]['ci95'][1]])
    rest = [per[str(n)]['slope'] for n in (1, 2, 3, 4)]
    print('  nets 1-4: min %.4f max %.4f -> %.2f to %.2f; net 0: %.4f -> %.2f' % (
        min(rest), max(rest), min(rest), max(rest), per['0']['slope'], per['0']['slope']))
    check('nets 1-4 exponents round to 1.82..1.84',
          '%.2f' % min(rest) == '1.82' and '%.2f' % max(rest) == '1.84')
    check('net 0 exponent rounds to 2.09', '%.2f' % per['0']['slope'] == '2.09')
    check('net 0 the only one outside [1.82, 1.84], and the largest',
          per['0']['slope'] == max(pslopes) and all(1.815 <= s < 1.845 for s in rest))

    print('\n4. pooled 25-point ols')
    px = [math.log(L) for n in NETS for L in LENGTHS]
    py = [math.log(cell[(n, L)]['loop_pi']) for n in NETS for L in LENGTHS]
    pool = ols(px, py)
    print('  slope %.4f se %.4f r2 %.4f df %d t975 %.4f CI [%.3f, %.3f]' % (
        pool['slope'], pool['se'], pool['r2'], pool['df'], pool['t975'], pool['ci95'][0], pool['ci95'][1]))
    check('pooled ols df 23', pool['df'] == 23)

    print('\n5. accuracy per network and length, L150 iterations and spikes per iteration')
    fell = []
    for n in NETS:
        acc = [cell[(n, L)]['acc'] for L in LENGTHS]
        print('  network %d acc %s' % (n, acc))
        if any(a < 1.0 for a in acc):
            fell.append(n)
    check('only net 0 below 1.0 at any length', fell == [0])
    check('net 0 acc 0.98 at 30, 0.71 at 150',
          cell[(0, 30)]['acc'] == 0.98 and cell[(0, 150)]['acc'] == 0.71)
    check('record acc_per_seed[0] is the net that fell',
          [rows[L][ARM]['acc_per_seed'][0] for L in LENGTHS] == [0.98, 0.925, 0.865, 0.755, 0.71])
    at150 = {}
    for n in NETS:
        c = cell[(n, 150)]
        spi = c['loop_spikes'] / c['iters_total']
        at150[str(n)] = dict(iterations_per_inference=c['iters_pi'], loop_spikes_per_iteration=spi)
        print('  L150 network %d: iterations per inference %.2f, loop spikes per iteration %.4g' % (n, c['iters_pi'], spi))

    # option is not written out
    print('\n6. iterations vs length, all scenes per carrier')
    itrec = json.load(open(repo_path(ITREC)))
    option = {}
    for arm in ('rate', ARM):
        pts = scenes[arm]
        lx = [float(L) for L, _, _ in pts]
        iy = [float(it) for _, _, it in pts]
        n = len(pts)
        rho = pearson(ranks(lx), ranks(iy))
        trho = rho * math.sqrt((n - 2) / (1 - rho * rho))
        log10p_rho = math.log10(2.0) + t_log10_upper_tail(trho, n - 2)
        f = ols(lx, iy)
        option[arm] = dict(n_scenes=n, spearman_rho=rho, spearman_t=trho, spearman_df=n - 2,
                           spearman_log10_p_two_sided=log10p_rho, ols=f)
        print('  %-20s n %d rho %.4f t %.1f log10 p %.1f | slope %.4f se %.4f r2 %.4f t975 %.4f CI [%.3f, %.3f] log10 p %.1f' % (
            arm, n, rho, trho, log10p_rho, f['slope'], f['se'], f['r2'], f['t975'], f['ci95'][0], f['ci95'][1],
            f['log10_p_two_sided']))
        pern = {}
        for nn in NETS:
            sub = [(L, it) for L, k, it in pts if k == nn]
            fx = [float(L) for L, _ in sub]
            fy = [float(it) for _, it in sub]
            fr = pearson(ranks(fx), ranks(fy))
            fo = ols(fx, fy)
            pern[str(nn)] = dict(n_scenes=len(sub), spearman_rho=fr, slope=fo['slope'], se=fo['se'], r2=fo['r2'],
                                 ci95=fo['ci95'])
        option[arm]['per_network'] = pern
        print('    per network (1000 scenes each): rho %s; slope %s' % (
            ', '.join('%.3f' % pern[str(k)]['spearman_rho'] for k in NETS),
            ', '.join('%.2f' % pern[str(k)]['slope'] for k in NETS)))
        sl = [pern[str(k)]['slope'] for k in NETS]
        msl = sum(sl) / 5
        sdsl = math.sqrt(sum((v - msl) ** 2 for v in sl) / 4)
        option[arm]['per_network_slope_mean_sd_t975_ci'] = dict(mean=msl, sd=sdsl, t975_df4=t_ppf975(4),
            ci95=[msl - t_ppf975(4) * sdsl / math.sqrt(5), msl + t_ppf975(4) * sdsl / math.sqrt(5)])
        print('    per-network slopes: mean %.3f SD %.3f, 95%% interval over networks (t, df 4) [%.3f, %.3f]' % (
            msl, sdsl, *option[arm]['per_network_slope_mean_sd_t975_ci']['ci95']))
        ra = itrec['arms'][arm]['all_scenes']
        check('%s: 5000 scenes' % arm, n == 5000 == ra['n_scenes'])
        check('%s: rho == iterations record' % arm, close(rho, ra['spearman_rho'], rel=1e-9))
        check('%s: slope == iterations record' % arm, close(f['slope'], ra['slope_iterations_per_cell'], rel=1e-9))

    nfail = sum(1 for _, ok, _ in CHECKS if not ok)
    out = dict(
               record=REC, raw_dir=RAWDIR,
               cells={'%d_L%d' % k: v for k, v in sorted(cell.items())},
               length_means=dict(zip([str(L) for L in LENGTHS], means)),
               fit_five_means=fit, per_network=per,
               per_network_summary=dict(mean=mean_ps, sd=sd_ps, t975_df4=t4, network_level_ci95=net_ci,
                                        networks_whose_ci_contains_2=[n for n in NETS if per[str(n)]['ci95'][0] <= 2.0 <= per[str(n)]['ci95'][1]],
                                        networks_1_4_min=min(rest), networks_1_4_max=max(rest),
                                        network_0=per['0']['slope']),
               pooled_25=pool, network_whose_accuracy_fell=fell, at_length_150=at150,
               n_checks=len(CHECKS), n_failed=nfail)
    with open(OUT, 'w') as fh:
        json.dump(out, fh, indent=1)
    if nfail:
        print('\n%d of %d checks failed' % (nfail, len(CHECKS)))
        return 1
    print('\nall %d checks pass' % len(CHECKS))
    return 0


if __name__ == '__main__':
    sys.exit(main())
