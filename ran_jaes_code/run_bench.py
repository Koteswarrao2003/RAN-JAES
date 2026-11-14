import sys, time, os, csv, warnings
import numpy as np
from math import pi
from scipy.optimize import minimize
from sklearn.datasets import load_iris, load_wine, load_breast_cancer, load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from qsim import *
warnings.filterwarnings('ignore')

MAXFEV = int(os.environ.get('MAXFEV', 300)); SNAP = MAXFEV // 4
SHOTS, READOUT = 1024, 0.01
LEVELS = [(0.0, 0.0), (0.0005, 0.005), (0.001, 0.01), (0.002, 0.02)]   # (p1, p2) ; level 0 = ideal (shots only)
NMAX = 200

def load(name):
    if name == 'iris':
        d = load_iris(); m = d.target > 0; return d.data[m], (d.target[m] == 2).astype(int)
    if name == 'wine':
        d = load_wine(); m = d.target > 0; return d.data[m], (d.target[m] == 2).astype(int)
    if name == 'wdbc':
        d = load_breast_cancer(); return d.data, d.target.astype(int)
    if name == 'digits':
        d = load_digits(); m = np.isin(d.target, [3, 5]); return d.data[m], (d.target[m] == 5).astype(int)
    # held-out replication tasks (specified before any result on them was seen)
    if name == 'digits49':
        d = load_digits(); m = np.isin(d.target, [4, 9]); return d.data[m], (d.target[m] == 9).astype(int)
    if name == 'digits18':
        d = load_digits(); m = np.isin(d.target, [1, 8]); return d.data[m], (d.target[m] == 8).astype(int)
    if name == 'wine01':
        d = load_wine(); m = d.target < 2; return d.data[m], (d.target[m] == 1).astype(int)

def prepare(name, seed):
    X, y = load(name)
    if len(y) > NMAX:
        X, _, y, _ = train_test_split(X, y, train_size=NMAX, stratify=y, random_state=seed)
    Xtr, Xr, ytr, yr = train_test_split(X, y, train_size=0.5, stratify=y, random_state=seed)
    Xva, Xte, yva, yte = train_test_split(Xr, yr, train_size=0.5, stratify=yr, random_state=seed)
    sc = StandardScaler().fit(Xtr); Xtr, Xva, Xte = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
    if Xtr.shape[1] > 4:
        pca = PCA(4, random_state=0).fit(Xtr); Xtr, Xva, Xte = pca.transform(Xtr), pca.transform(Xva), pca.transform(Xte)
    mm = MinMaxScaler((0, pi)).fit(Xtr)
    f = lambda A: np.clip(mm.transform(A), 0, pi)
    return f(Xtr), ytr, f(Xva), yva, f(Xte), yte

def zero_init(B):
    s = np.zeros((B, DIM), complex); s[:, 0] = 1; return s

class Model:
    def __init__(self, c):
        self.c = c
        self.allg = c['enc_gates'] + c['ans_gates']
    def encode(self, X):
        return None if self.c['interleaved'] else run_sv(self.c['enc_gates'], None, X, zero_init(len(X)))
    def ez_ideal(self, theta, X, psi):
        if self.c['interleaved']:
            s = run_sv(self.allg, theta, X, zero_init(len(X)))
        else:
            U = run_sv(self.c['ans_gates'], theta, None, np.eye(DIM, dtype=complex))
            s = psi @ U
        return (np.abs(s) ** 2) @ Z0

def bce(ez, y):
    p1 = np.clip((1 - ez) / 2, 1e-6, 1 - 1e-6)
    return -np.mean(y * np.log(p1) + (1 - y) * np.log(1 - p1))

def acc_shots(ez, y, rng, readout=0.0):
    ez = np.clip(ez * (1 - 2 * readout), -1, 1)
    npl = rng.binomial(SHOTS, (1 + ez) / 2)
    est = 2 * npl / SHOTS - 1
    pred = np.where(est > 0, 0, np.where(est < 0, 1, rng.integers(0, 2, len(y))))
    return float(np.mean(pred == y))

def train(model, Xtr, ytr, psi_tr, Xva, yva, psi_va, rng):
    th0 = rng.uniform(-pi, pi, model.c['n_params'])
    st = dict(n=0, best=np.inf, th=th0.copy(), snap=None)
    def f(th):
        v = bce(model.ez_ideal(th, Xtr, psi_tr), ytr)
        st['n'] += 1
        if v < st['best']:
            st['best'], st['th'] = v, th.copy()
        if st['n'] == SNAP:
            st['snap'] = st['th'].copy()
        return v
    res = minimize(f, th0, method='COBYLA', options=dict(maxiter=MAXFEV, rhobeg=0.5))
    if st['snap'] is None: st['snap'] = st['th'].copy()
    return st['th'], st['snap'], st['best'], st['n']

def run(ds, seed, cands, out_path, done):
    Xtr, ytr, Xva, yva, Xte, yte = prepare(ds, seed)
    for ci, c in enumerate(cands):
        key = (ds, seed, c['name'])
        if key in done: continue
        t0 = time.time()
        m = Model(c)
        rng = np.random.default_rng(10_000 * seed + ci)
        psi_tr, psi_va, psi_te = m.encode(Xtr), m.encode(Xva), m.encode(Xte)
        th, th_snap, loss, nfev = train(m, Xtr, ytr, psi_tr, Xva, yva, psi_va, rng)
        t1 = time.time()
        ev = np.random.default_rng(777 + 100 * seed + ci)
        scr = acc_shots(m.ez_ideal(th_snap, Xva, psi_va), yva, ev)
        val, test = [], []
        for li, (p1, p2) in enumerate(LEVELS):
            if li == 0:
                ezv, ezt = m.ez_ideal(th, Xva, psi_va), m.ez_ideal(th, Xte, psi_te); ro = 0.0
            else:
                ezv = run_dm_ez(m.allg, th, Xva, p1, p2); ezt = run_dm_ez(m.allg, th, Xte, p1, p2); ro = READOUT
            val.append(acc_shots(ezv, yva, ev, ro)); test.append(acc_shots(ezt, yte, ev, ro))
        t2 = time.time()
        row = dict(ds=ds, seed=seed, cand=c['name'], enc=c['enc'], enc_fam=c['enc_fam'], ans=c['ans'], ans_fam=c['ans_fam'],
                   g1=c['g1'], g1v=c['g1v'], g2=c['g2'], depth=c['depth'], nparams=c['n_params'], loss=loss, nfev=nfev,
                   scr_val=scr, **{f'val{i}': v for i, v in enumerate(val)}, **{f'test{i}': v for i, v in enumerate(test)},
                   n_val=len(yva), n_test=len(yte), t_train=t1 - t0, t_eval=t2 - t1)
        new = not os.path.exists(out_path)
        with open(out_path, 'a', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(row.keys()))
            if new: w.writeheader()
            w.writerow(row)

if __name__ == '__main__':
    out = sys.argv[1]; seeds = [int(s) for s in sys.argv[2].split(',')]
    dss = sys.argv[3].split(','); limit = int(sys.argv[4]) if len(sys.argv) > 4 else None
    cands = build_candidates()[:limit] if limit else build_candidates()
    done = set()
    if os.path.exists(out):
        import pandas as pd
        d = pd.read_csv(out); done = set(zip(d.ds, d.seed, d.cand))
    for seed in seeds:
        for ds in dss:
            run(ds, seed, cands, out, done)
            print('finished', ds, seed, time.strftime('%H:%M:%S'), flush=True)
