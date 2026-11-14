"""v2 benchmark: n-qubit, saves trained parameters, evaluates depolarizing (D), amplitude damping (A) and routed-depolarizing (R) noise."""
import sys, os, csv, time, json, pickle, warnings
import numpy as np
from math import pi
from scipy.optimize import minimize
from sklearn.datasets import load_iris, load_wine, load_breast_cancer, load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
import qsim_n as qs
warnings.filterwarnings('ignore')
MAXFEV, SNAP, SHOTS, READOUT, NMAX = 300, 75, 1024, 0.01, 200
DEP = {'D1': 0.005, 'D2': 0.01, 'D3': 0.02}                       # p2 ; p1 = p2/10
AD = {'A1': (0.0005, 0.005), 'A2': (0.001, 0.01), 'A3': (0.002, 0.02)}   # (a1, a2)
RT = {'R1': 0.01, 'R2': 0.02}                                      # routed-effective depolarizing p2
if os.environ.get('LITE'):
    DEP = {k: v for k, v in DEP.items() if k in ('D2', 'D3')}; AD = {k: v for k, v in AD.items() if k in ('A2', 'A3')}; RT = {'R2': 0.02}

def load(name):
    if name == 'iris':
        d = load_iris(); m = d.target > 0; return d.data[m], (d.target[m] == 2).astype(int)
    if name == 'wine':
        d = load_wine(); m = d.target > 0; return d.data[m], (d.target[m] == 2).astype(int)
    if name == 'wdbc':
        d = load_breast_cancer(); return d.data, d.target.astype(int)
    if name == 'digits':
        d = load_digits(); m = np.isin(d.target, [3, 5]); return d.data[m], (d.target[m] == 5).astype(int)

def prepare(name, seed, n):
    X, y = load(name)
    if len(y) > NMAX: X, _, y, _ = train_test_split(X, y, train_size=NMAX, stratify=y, random_state=seed)
    Xtr, Xr, ytr, yr = train_test_split(X, y, train_size=0.5, stratify=y, random_state=seed)
    Xva, Xte, yva, yte = train_test_split(Xr, yr, train_size=0.5, stratify=yr, random_state=seed)
    sc = StandardScaler().fit(Xtr); Xtr, Xva, Xte = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
    if Xtr.shape[1] > n:
        pca = PCA(n, random_state=0).fit(Xtr); Xtr, Xva, Xte = pca.transform(Xtr), pca.transform(Xva), pca.transform(Xte)
    mm = MinMaxScaler((0, pi)).fit(Xtr); f = lambda A: np.clip(mm.transform(A), 0, pi)
    return f(Xtr), ytr, f(Xva), yva, f(Xte), yte

def zero_init(B):
    s = np.zeros((B, qs.DIM), complex); s[:, 0] = 1; return s

class Model:
    def __init__(self, c): self.c = c; self.allg = c['enc_gates'] + c['ans_gates']
    def encode(self, X): return None if self.c['interleaved'] else qs.run_sv(self.c['enc_gates'], None, X, zero_init(len(X)))
    def ez_ideal(self, th, X, psi):
        if self.c['interleaved']: s = qs.run_sv(self.allg, th, X, zero_init(len(X)))
        else: s = psi @ qs.run_sv(self.c['ans_gates'], th, None, np.eye(qs.DIM, dtype=complex))
        return (np.abs(s) ** 2) @ qs.Z0

def bce(ez, y):
    p = np.clip((1 - ez) / 2, 1e-6, 1 - 1e-6); return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

def acc_shots(ez, y, rng, readout=0.0):
    ez = np.clip(ez * (1 - 2 * readout), -1, 1); est = 2 * rng.binomial(SHOTS, (1 + ez) / 2) / SHOTS - 1
    pred = np.where(est > 0, 0, np.where(est < 0, 1, rng.integers(0, 2, len(y)))); return float(np.mean(pred == y))

def train(m, Xtr, ytr, psi, rng):
    th0 = rng.uniform(-pi, pi, m.c['n_params']); st = dict(n=0, best=np.inf, th=th0.copy(), snap=None)
    def f(th):
        v = bce(m.ez_ideal(th, Xtr, psi), ytr); st['n'] += 1
        if v < st['best']: st['best'], st['th'] = v, th.copy()
        if st['n'] == SNAP: st['snap'] = st['th'].copy()
        return v
    minimize(f, th0, method='COBYLA', options=dict(maxiter=MAXFEV, rhobeg=0.5))
    return st['th'], (st['snap'] if st['snap'] is not None else st['th'].copy()), st['best']

if __name__ == '__main__':
    tag, n, pool = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    seeds = [int(s) for s in sys.argv[4].split(',')]; dss = sys.argv[5].split(',')
    qs.configure(n); cands = qs.build_candidates(pool)
    rt = json.load(open('routing.json'))['n%d' % n]
    out, thp = f'v2_{tag}.csv', f'thetas_{tag}.pkl'
    thetas = pickle.load(open(thp, 'rb')) if os.path.exists(thp) else {}
    done = set()
    if os.path.exists(out):
        import pandas as pd; d = pd.read_csv(out); done = set(zip(d.ds, d.seed, d.cand))
    for seed in seeds:
        for ds in dss:
            Xtr, ytr, Xva, yva, Xte, yte = prepare(ds, seed, n); Xe = np.vstack([Xva, Xte]); nv = len(yva)
            for ci, c in enumerate(cands):
                if (ds, seed, c['name']) in done: continue
                t0 = time.time(); m = Model(c); rng = np.random.default_rng(10_000 * seed + ci)
                psi_tr, psi_va, psi_te = m.encode(Xtr), m.encode(Xva), m.encode(Xte)
                th, th_snap, loss = train(m, Xtr, ytr, psi_tr, rng); t1 = time.time()
                thetas[(ds, seed, c['name'])] = th
                ev = np.random.default_rng(777 + 100 * seed + ci)
                scr = acc_shots(m.ez_ideal(th_snap, Xva, psi_va), yva, ev)
                res = {}
                ezv, ezt = m.ez_ideal(th, Xva, psi_va), m.ez_ideal(th, Xte, psi_te)
                res['L0'] = (acc_shots(ezv, yva, ev), acc_shots(ezt, yte, ev))
                ratio = rt[c['name']]['g2_routed'] / max(c['g2'], 1)
                def noisy(p1, p2, a1, a2):
                    ez = qs.run_dm_ez(m.allg, th, Xe, p1, p2, a1, a2)
                    return acc_shots(ez[:nv], yva, ev, READOUT), acc_shots(ez[nv:], yte, ev, READOUT)
                for k, p2 in DEP.items(): res[k] = noisy(p2 / 10, p2, 0, 0)
                for k, (a1, a2) in AD.items(): res[k] = noisy(0, 0, a1, a2)
                for k, p2 in RT.items():
                    if c['g2'] == 0 or abs(ratio - 1) < 1e-9: res[k] = res['D2' if p2 == 0.01 else 'D3']
                    else: res[k] = noisy(p2 / 10, 1 - (1 - p2) ** ratio, 0, 0)
                row = dict(ds=ds, seed=seed, cand=c['name'], enc=c['enc'], enc_fam=c['enc_fam'], ans=c['ans'], ans_fam=c['ans_fam'],
                           g1=c['g1'], g2=c['g2'], g2r=rt[c['name']]['g2_routed'], depth=c['depth'], nparams=c['n_params'], loss=loss,
                           scr_val=scr, n_val=nv, n_test=len(yte), t_train=t1 - t0, t_eval=time.time() - t1)
                for k, (v, t) in res.items(): row['val_' + k] = v; row['test_' + k] = t
                new = not os.path.exists(out)
                with open(out, 'a', newline='') as fh:
                    w = csv.DictWriter(fh, fieldnames=list(row.keys()))
                    if new: w.writeheader()
                    w.writerow(row)
            pickle.dump(thetas, open(thp, 'wb'))
            print('finished', ds, seed, 'n=%d' % n, time.strftime('%H:%M:%S'), flush=True)
