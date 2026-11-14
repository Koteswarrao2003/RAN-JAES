"""Compute-matched comparison of selection/search methods on a precomputed benchmark table (tabular-benchmark protocol).
Cost unit = one full training (300 objective evaluations). Screening (75 evals) = 0.25 units; continuing a screened candidate = 0.75 units.
All selection uses validation data only; test accuracy of the returned candidate is the outcome."""
import sys, json, numpy as np, pandas as pd, warnings
from sklearn.ensemble import ExtraTreesRegressor
from scipy.stats import wilcoxon
warnings.filterwarnings('ignore')
BETA = 0.05
FAM_ENC = ['ANG', 'ZF', 'ZZ', 'DRU']; FAM_ANS = ['RA', 'ESU2', 'SEL', 'CRY']

def load_table(path, nl):
    """nl: (list of val columns used for S-bar, list of test columns used as outcome)."""
    d = pd.read_csv(path)
    vcols, tcols = nl
    d['sbar'] = d[vcols].mean(axis=1); d['tn'] = d[tcols].mean(axis=1)
    return d

def features(F):
    X = np.zeros((len(F), 9))
    for i, (ef, af, g2, dep, npar, reps) in enumerate(zip(F.enc_fam, F.ans_fam, F.g2, F.depth, F.nparams, F.ans.str[-1].astype(int))):
        X[i, FAM_ENC.index(ef)] = 1; 
        X[i, 4 + FAM_ANS.index(af)] = 1
    X = np.column_stack([X[:, :8], F.g2.values, F.depth.values, F.nparams.values, F.ans.str[-1].astype(int).values, F.enc.str[-1].map(lambda s: int(s) if s.isdigit() else 1).values])
    return X

def run_cell(F, B, M, rng, expr_rank, methods, beta=BETA):
    """F: feasible rows for a cell (DataFrame). Returns dict method -> (index into F, n_noisy_evals)."""
    n = len(F); J = (F.sbar - beta * F.g2 / B).values; Ji = (F.val0 - beta * F.g2 / B).values
    scr = F.scr_val.values; g2 = F.g2.values; out = {}
    def best(idx, score): idx = np.array(idx); return idx[np.lexsort((idx, g2[idx], -score[idx]))[0]]
    if 'RS' in methods:
        idx = rng.choice(n, size=min(int(M), n), replace=False); out['RS'] = (best(idx, J), len(idx))
    if 'SH' in methods or 'SH-ideal' in methods or 'SH-nopen' in methods:
        n0 = min(n, int(2 * M)); pool = rng.choice(n, size=n0, replace=False)
        k = max(1, n0 // 3)
        # screening rank: ideal validation accuracy at 75 evals, tie -> fewer CX
        sc = scr[pool] - beta * g2[pool] / B * 0.0
        order = pool[np.lexsort((pool, g2[pool], -scr[pool]))][:k]
        out['SH'] = (best(order, J), k)
        out['SH-ideal'] = (best(order, Ji), 0)
        out['SH-nopen'] = (best(order, F.sbar.values), k)
    if 'PROXY' in methods:
        # training-free expressibility ranking (lower KL = more expressive), then train the top M
        rk = np.array([expr_rank[c] for c in F.cand]); top = np.argsort(rk, kind='stable')[:min(int(M), n)]
        out['PROXY'] = (best(top, J), len(top))
    if 'BO' in methods or 'BO-ideal' in methods:
        for name, target in (('BO', J), ('BO-ideal', Ji)):
            if name not in methods: continue
            X = features(F); ev = list(rng.choice(n, size=min(4, int(M)), replace=False))
            while len(ev) < min(int(M), n):
                m = ExtraTreesRegressor(n_estimators=30, min_samples_leaf=1, random_state=int(rng.integers(1e9))).fit(X[ev], target[ev])
                preds = np.stack([t.predict(X) for t in m.estimators_]); ucb = preds.mean(0) + 1.0 * preds.std(0)
                ucb[ev] = -np.inf; ev.append(int(np.argmax(ucb)))
            out[name] = (best(ev, target), len(ev) if name == 'BO' else 0)
    if 'EVO' in methods:
        # simplified NSGA-II-style: Pareto-ranked parent selection on (S-bar, -CX), mutation of one design factor, 1 unit per evaluation
        key = list(zip(F.enc.values, F.ans.values)); kidx = {k: i for i, k in enumerate(key)}
        encs = sorted(set(F.enc.values)); anss = sorted(set(F.ans.values))
        ev = list(rng.choice(n, size=min(4, int(M)), replace=False))
        while len(ev) < min(int(M), n):
            S = F.sbar.values[ev]; C = g2[ev]
            dom = np.array([np.sum((S >= S[i]) & (C <= C[i]) & ((S > S[i]) | (C < C[i]))) for i in range(len(ev))])
            cand_par = [ev[i] for i in np.where(dom == dom.min())[0]]; p = cand_par[int(rng.integers(len(cand_par)))]
            for _ in range(20):
                e, a = key[p]
                if rng.random() < 0.5: e = encs[int(rng.integers(len(encs)))]
                else: a = anss[int(rng.integers(len(anss)))]
                j = kidx.get((e, a))
                if j is not None and j not in ev: ev.append(j); break
            else:
                rest = [i for i in range(n) if i not in ev]; ev.append(int(rng.choice(rest)))
        out['EVO'] = (best(ev, J), len(ev))
    return out

def expressibility_ranks(n_qubits, pool):
    import qsim_n as qs
    qs.configure(n_qubits); cands = qs.build_candidates(pool); rng = np.random.default_rng(0); D = 2 ** n_qubits
    kl = {}
    for c in cands:
        g = c['enc_gates'] + c['ans_gates']; st = []
        for _ in range(60):
            th = rng.uniform(-np.pi, np.pi, c['n_params']); X = rng.uniform(0, np.pi, (10, n_qubits))
            init = np.zeros((10, D), complex); init[:, 0] = 1; st.append(qs.run_sv(g, th, X, init))
        st = np.vstack(st); i = rng.permutation(len(st)); a, b = st[i[:300]], st[i[300:600]]
        f = np.abs(np.sum(np.conj(a) * b, axis=1)) ** 2
        h, edges = np.histogram(f, bins=50, range=(0, 1)); p = h / h.sum()
        cdf = lambda x: 1 - (1 - x) ** (D - 1); q = np.diff(cdf(edges)); m = p > 0
        kl[c['name']] = float(np.sum(p[m] * np.log(p[m] / q[m])))
    ranks = pd.Series(kl).rank(method='first').to_dict()
    return ranks, kl

if __name__ == '__main__':
    path, tag, nq, pool = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    vcols = json.loads(sys.argv[5]); tcols = json.loads(sys.argv[6]); budgets = json.loads(sys.argv[7]); reps = int(sys.argv[8])
    d = load_table(path, (vcols, tcols))
    ranks, kl = expressibility_ranks(nq, pool)
    Ms = [4, 8, 16, 32]; methods = ['RS', 'SH', 'SH-ideal', 'SH-nopen', 'PROXY', 'BO', 'BO-ideal', 'EVO']
    rows = []; rng = np.random.default_rng(2026)
    for (ds, seed), cell in d.groupby(['ds', 'seed']):
        for bn, B in budgets.items():
            F = cell[cell.g2 <= B].reset_index(drop=True)
            if len(F) < 8: continue
            Jfull = (F.sbar - BETA * F.g2 / B)
            rows.append(dict(ds=ds, seed=seed, bud=bn, M=len(F), method='EXH', tn=F.tn[Jfull.idxmax()], g2=F.g2[Jfull.idxmax()], noisy=len(F), rep=0))
            rows.append(dict(ds=ds, seed=seed, bud=bn, M=len(F), method='ORC', tn=F.tn.max(), g2=F.g2[F.tn.idxmax()], noisy=0, rep=0))
            for M in Ms:
                for r in range(reps):
                    res = run_cell(F, B, M, rng, ranks, methods)
                    for m, (i, nn) in res.items():
                        rows.append(dict(ds=ds, seed=seed, bud=bn, M=M, method=m, tn=F.tn[i], g2=F.g2[i], noisy=nn, rep=r))
    R = pd.DataFrame(rows); R.to_csv(f'search_{tag}.csv', index=False)
    print('rows', len(R))
