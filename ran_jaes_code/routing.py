import numpy as np, warnings, json, sys
warnings.filterwarnings('ignore')
import qsim_n as qs
from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import CouplingMap

def to_qk(gates, theta, x, n):
    qc = QuantumCircuit(n)
    X = x[None, :]
    for name, q, src, coef in gates:
        if name == 'cx': qc.cx(*q)
        elif name == 'h': qc.h(q[0])
        else:
            a = qs.angle(src, coef, theta, X); a = float(a[0]) if np.ndim(a) else float(a)
            getattr(qc, name)(a, q[0])
    return qc

def routed_table(n, pool):
    qs.configure(n)
    rng = np.random.default_rng(0)
    cm = CouplingMap.from_line(n)
    out = {}
    for c in qs.build_candidates(pool):
        g = c['enc_gates'] + c['ans_gates']
        th = rng.uniform(0.3, 2.8, c['n_params']); x = rng.uniform(0.3, 2.8, n)
        qc = to_qk(g, th, x, n)
        best = None
        for sd in range(5):
            t = transpile(qc, coupling_map=cm, basis_gates=['cx', 'rz', 'ry', 'h', 'p'], optimization_level=1, seed_transpiler=sd)
            k = t.count_ops().get('cx', 0)
            if best is None or k < best: best = k
        out[c['name']] = dict(g2=c['g2'], g2_routed=best, depth=c['depth'])
    return out

if __name__ == '__main__':
    res = {}
    res['n4'] = routed_table(4, 'full'); res['n6'] = routed_table(6, 'reduced')
    json.dump(res, open('routing.json', 'w'), indent=1)
    for k, t in res.items():
        import pandas as pd
        d = pd.DataFrame(t).T; d['ratio'] = d.g2_routed / d.g2
        d['fam'] = [n.split('+')[1][:-1] for n in d.index]
        print(k, 'candidates', len(d), 'mean logical CX %.1f routed %.1f' % (d.g2.mean(), d.g2_routed.mean()))
        print(d.groupby('fam')[['g2', 'g2_routed']].mean().round(1).T.to_string())
        print('share of candidates with routing overhead:', (d.g2_routed > d.g2).mean().round(2), ' rank corr logical vs routed:', d.g2.corr(d.g2_routed, method='spearman').round(3))
