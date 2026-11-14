import sys, pandas as pd, numpy as np
from scipy.stats import wilcoxon
path, out = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(11)
R = pd.read_csv(path)
c = R[~R.method.isin(['EXH', 'ORC'])].groupby(['bud', 'M', 'method', 'ds', 'seed']).agg(tn=('tn', 'mean'), g2=('g2', 'mean'), noisy=('noisy', 'mean')).reset_index()
print('cells', c.groupby(['ds', 'seed']).ngroups)
tab = c.groupby(['bud', 'M', 'method']).agg(tn=('tn', 'mean'), g2=('g2', 'mean'), noisy=('noisy', 'mean')).reset_index()
for bud in ['B2', 'B3']:
    t = tab[tab.bud == bud].pivot(index='M', columns='method', values='tn')[['SH', 'RS', 'BO', 'EVO', 'PROXY']]
    print(bud, 'accuracy by budget M'); print(t.round(3).to_string())
    print('CX'); print(tab[tab.bud == bud].pivot(index='M', columns='method', values='g2')[['SH', 'RS', 'BO', 'EVO', 'PROXY']].round(2).to_string())
e = R[R.method.isin(['EXH', 'ORC'])].groupby(['bud', 'method']).tn.mean().unstack(); print(e.round(3))
rows = []
for bud in ['B2', 'B3']:
    for M in [4, 8, 16, 32]:
        x = c[(c.bud == bud) & (c.M == M)]; sh = x[x.method == 'SH'].set_index(['ds', 'seed']); ps = []; items = []
        for o in ['RS', 'BO', 'EVO', 'PROXY']:
            oo = x[x.method == o].set_index(['ds', 'seed']); d = (sh.tn - oo.tn).values
            p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
            bs = rng.choice(d, size=(4000, len(d)), replace=True).mean(axis=1)
            items.append(dict(bud=bud, M=M, vs=o, diff=d.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), p=p)); ps.append(p)
        idx = np.argsort(ps); m = len(ps); adj = np.zeros(m); run = 0
        for rank, i in enumerate(idx): run = max(run, (m - rank) * ps[i]); adj[i] = min(1, run)
        for it, a in zip(items, adj): it['p_holm'] = a
        rows += items
pr = pd.DataFrame(rows); print(pr.round(4).to_string()); pr.to_csv(out, index=False)
rows = []
for bud in ['B2', 'B3']:
    for M in [8, 16, 32]:
        x = c[(c.bud == bud) & (c.M == M)]; a = x[x.method == 'SH'].set_index(['ds', 'seed']); b = x[x.method == 'SH-nopen'].set_index(['ds', 'seed'])
        d = (a.tn - b.tn).values; dg = (a.g2 - b.g2).values
        rows.append(dict(bud=bud, M=M, d_acc=d.mean(), p_acc=wilcoxon(d).pvalue if np.any(d != 0) else 1, d_cx=dg.mean(), p_cx=wilcoxon(dg).pvalue if np.any(dg != 0) else 1, cx_pct=100 * dg.mean() / b.g2.mean()))
print('gate penalty effect'); print(pd.DataFrame(rows).round(4).to_string())
