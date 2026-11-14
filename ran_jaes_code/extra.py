import numpy as np, pandas as pd, json
from scipy.stats import wilcoxon
rng = np.random.default_rng(777)
res = pd.read_csv('selection_results.csv')
df = pd.read_csv('bench.csv')
def paired(bud, a, b, col='tn'):
    g = res[res.bud == bud]
    x = g[(g.strat == a) & g.feasible].set_index(['ds', 'seed']); y = g[(g.strat == b) & g.feasible].set_index(['ds', 'seed'])
    j = x.join(y, rsuffix='_y', how='inner'); d = (j[col] - j[col + '_y']).values
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    bs = rng.choice(d, size=(5000, len(d)), replace=True).mean(axis=1)
    return dict(bud=bud, a=a, b=b, col=col, n=len(d), diff=d.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), p=p, g2diff=(j.g2 - j.g2_y).mean())
rows = []
for bud in ['B1', 'B2', 'B3']:
    for a, b in [('JNU', 'IND'), ('JNA', 'JNU'), ('IND', 'EO'), ('RAN', 'ORC'), ('JNU', 'ORC'), ('RANX', 'JNA')]:
        for col in ['tn', 't0']:
            if (a, b) == ('IND', 'EO') and bud == 'B1' and False: continue
            rows.append(paired(bud, a, b, col))
    rows.append(paired(bud, 'RAN', 'JNA', 'g2'))
    rows.append(paired(bud, 'RAN', 'JNU', 'g2'))
    rows.append(paired(bud, 'RAN', 'IND', 'g2'))
pr = pd.DataFrame(rows); print(pr.round(4).to_string())
# how often does noise-aware pick differ from ideal-only pick
for bud in ['B1', 'B2', 'B3']:
    g = res[res.bud == bud]
    a = g[g.strat == 'JNA'].set_index(['ds', 'seed']).cand; b = g[g.strat == 'JNU'].set_index(['ds', 'seed']).cand
    c = g[g.strat == 'IND'].set_index(['ds', 'seed']).cand
    print(bud, 'JNA!=JNU', (a != b).mean().round(3), ' JNU!=IND', (b != c).mean().round(3))
# mean eta2 across datasets
an = pd.DataFrame(json.load(open('analysis_out.json'))['anova'])
print(an.groupby('resp')[['eta_E', 'eta_A', 'eta_EA', 'eta_res']].mean().round(3))
# dataset sizes
import run_bench
for ds in ['iris', 'wine', 'wdbc', 'digits']:
    r = df[df.ds == ds].iloc[0]; print(ds, 'n_val', r.n_val, 'n_test', r.n_test)
    X, y = run_bench.load(ds); print('   total (before cap)', len(y), 'class1 frac', y.mean().round(3))
# noise degradation actual numbers
print(df[['test0','test1','test2','test3','val0','val1','val2','val3']].mean().round(4).to_string())
print('mean retention test3 - test0 by enc family'); print((df.groupby('enc_fam').test3.mean() - df.groupby('enc_fam').test0.mean()).round(4).to_string())
# per-candidate max drop
df['drop'] = df.test0 - df.test3
print('max candidate-mean drop', df.groupby('cand')['drop'].mean().sort_values().tail(5).round(3).to_string())
# oracle gap in val-sample noise: ceiling bias estimate: mean of max over feasible of test vs best by val
print('n candidates by budget', {b: int((df.drop_duplicates('cand').g2 <= B).sum()) for b, B in {'B1': 6, 'B2': 12, 'B3': 24}.items()})
# training sufficiency: mean final loss by encoding family
print(df.groupby('enc_fam').loss.mean().round(3).to_string())
print(df.groupby('ans_fam').loss.mean().round(3).to_string())
pr.to_csv('extra_paired.csv', index=False)
