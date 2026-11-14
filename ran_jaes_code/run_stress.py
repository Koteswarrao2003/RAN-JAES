"""Re-trains (deterministically, same seeds) and evaluates extra high-noise levels 4,5. Also checks reproducibility of levels 0-3."""
import sys, os, csv, time
import numpy as np
from run_bench import *
import run_bench
EXTRA = [(0.005, 0.05), (0.01, 0.10)]
out = sys.argv[1]; seeds = [int(s) for s in sys.argv[2].split(',')]; dss = sys.argv[3].split(',')
cands = build_candidates()
done = set()
if os.path.exists(out):
    import pandas as pd
    d = pd.read_csv(out); done = set(zip(d.ds, d.seed, d.cand))
for seed in seeds:
    for ds in dss:
        Xtr, ytr, Xva, yva, Xte, yte = prepare(ds, seed)
        for ci, c in enumerate(cands):
            if (ds, seed, c['name']) in done: continue
            m = Model(c); rng = np.random.default_rng(10_000 * seed + ci)
            psi_tr, psi_va, psi_te = m.encode(Xtr), m.encode(Xva), m.encode(Xte)
            th, th_snap, loss, nfev = train(m, Xtr, ytr, psi_tr, Xva, yva, psi_va, rng)
            ev = np.random.default_rng(777 + 100 * seed + ci)
            scr = acc_shots(m.ez_ideal(th_snap, Xva, psi_va), yva, ev)
            val, test = [], []
            for li, (p1, p2) in enumerate(LEVELS + EXTRA):
                if li == 0:
                    ezv, ezt = m.ez_ideal(th, Xva, psi_va), m.ez_ideal(th, Xte, psi_te); ro = 0.0
                else:
                    ezv = run_dm_ez(m.allg, th, Xva, p1, p2); ezt = run_dm_ez(m.allg, th, Xte, p1, p2); ro = READOUT
                val.append(acc_shots(ezv, yva, ev, ro)); test.append(acc_shots(ezt, yte, ev, ro))
            row = dict(ds=ds, seed=seed, cand=c['name'], g2=c['g2'], g1=c['g1'], depth=c['depth'], nparams=c['n_params'], loss=loss,
                       scr_val=scr, **{f'val{i}': v for i, v in enumerate(val)}, **{f'test{i}': v for i, v in enumerate(test)})
            new = not os.path.exists(out)
            with open(out, 'a', newline='') as fh:
                w = csv.DictWriter(fh, fieldnames=list(row.keys()))
                if new: w.writeheader()
                w.writerow(row)
        print('finished', ds, seed, time.strftime('%H:%M:%S'), flush=True)
