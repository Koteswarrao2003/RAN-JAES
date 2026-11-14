"""Evaluate saved parameters (4-qubit v2 run) under much stronger depolarizing and amplitude-damping noise to locate where noise matters."""
import pickle, json, time, sys, zlib, numpy as np, pandas as pd
import qsim_n as qs, run_v2 as r
qs.configure(4); cands = {c['name']: c for c in qs.build_candidates('full')}
th = pickle.load(open('thetas_n4.pkl', 'rb')); df = pd.read_csv('v2_n4.csv')
LV = {'XD1': ('dep', 0.05), 'XD2': ('dep', 0.10), 'XD3': ('dep', 0.20), 'XD4': ('dep', 0.30),
      'XA1': ('ad', (0.005, 0.05)), 'XA2': ('ad', (0.01, 0.10)), 'XA3': ('ad', (0.02, 0.20)), 'XA4': ('ad', (0.04, 0.40))}
rows = []; t0 = time.time()
for (ds, seed), cell in df.groupby(['ds', 'seed']):
    Xtr, ytr, Xva, yva, Xte, yte = r.prepare(ds, seed, 4); Xe = np.vstack([Xva, Xte]); nv = len(yva)
    for _, row in cell.iterrows():
        c = cands[row.cand]; m = r.Model(c); t = th[(ds, seed, row.cand)]
        ev = np.random.default_rng(31337 + 1000 * seed + zlib.crc32(row.cand.encode()) % 997)
        res = dict(ds=ds, seed=seed, cand=row.cand)
        for k, (kind, v) in LV.items():
            if kind == 'dep': ez = qs.run_dm_ez(m.allg, t, Xe, v / 10, v, 0, 0)
            else: ez = qs.run_dm_ez(m.allg, t, Xe, 0, 0, v[0], v[1])
            res['val_' + k] = r.acc_shots(ez[:nv], yva, ev, 0.01); res['test_' + k] = r.acc_shots(ez[nv:], yte, ev, 0.01)
        rows.append(res)
    print('done', ds, seed, '%.0fs' % (time.time() - t0), flush=True)
pd.DataFrame(rows).to_csv('extreme_n4.csv', index=False)
