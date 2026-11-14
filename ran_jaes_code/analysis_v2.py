import sys, json, numpy as np, pandas as pd, warnings
from scipy.stats import wilcoxon, kendalltau, spearmanr
warnings.filterwarnings('ignore')
path, tag = sys.argv[1], sys.argv[2]
df = pd.read_csv(path); rng = np.random.default_rng(5)
cols = {c[4:] for c in df.columns if c.startswith('val_')}
MODELS = {'DEP': [k for k in ['D1', 'D2', 'D3'] if k in cols], 'AD': [k for k in ['A1', 'A2', 'A3'] if k in cols], 'RT': [k for k in ['R1', 'R2'] if k in cols]}
BETA, K = 0.05, 8
for name, ks in MODELS.items():
    df['val_' + name] = df[['val_' + k for k in ks]].mean(axis=1); df['test_' + name] = df[['test_' + k for k in ks]].mean(axis=1)
    df['sbar_' + name] = (df['val_L0'] + df['val_' + name] * len(ks)) / (1 + len(ks))
out = {}
print(f'##### {tag}: rows {len(df)}, cells {df.groupby(["ds","seed"]).ngroups}, candidates {df.cand.nunique()}, noise levels {MODELS}')
# ---- degradation by noise model
print('\n== Mean test accuracy over all candidates: ideal vs each noise model')
deg = {m: df['test_' + m].mean() for m in MODELS}; deg['L0'] = df.test_L0.mean()
print({k: round(v, 4) for k, v in deg.items()}); out['mean_test'] = deg
hi = {'DEP': MODELS['DEP'][-1], 'AD': MODELS['AD'][-1], 'RT': MODELS['RT'][-1]}
print('highest level of each model, mean test acc:', {m: round(df['test_' + k].mean(), 4) for m, k in hi.items()})
df['g2b'] = pd.cut(df.g2, [0, 6, 12, 24, 60], labels=['<=6', '7-12', '13-24', '>24'])
t = df.groupby('g2b')[['test_L0'] + ['test_' + hi[m] for m in MODELS]].mean().round(3); t['n'] = df.groupby('g2b').size(); print(t.to_string()); out['by_g2'] = t.reset_index().to_dict('records')
print('\n== Mean test accuracy by encoding family (ideal vs highest-level AD, DEP)')
t = df.groupby('enc_fam')[['test_L0', 'test_' + hi['DEP'], 'test_' + hi['AD']]].mean().round(3); print(t.to_string()); out['by_enc'] = t.reset_index().to_dict('records')
t = df.groupby('ans_fam')[['test_L0', 'test_' + hi['DEP'], 'test_' + hi['AD']]].mean().round(3); print(t.to_string())
print('\n== Rank stability (Kendall tau of candidate rankings, validation and test), ideal vs highest level; mean over cells')
rs = []
for (ds, seed), c in df.groupby(['ds', 'seed']):
    r = {'ds': ds, 'seed': seed}
    for m, k in hi.items(): r['tau_val_' + m] = kendalltau(c.val_L0, c['val_' + k]).statistic; r['tau_test_' + m] = kendalltau(c.test_L0, c['test_' + k]).statistic
    rs.append(r)
rs = pd.DataFrame(rs); print(rs.mean(numeric_only=True).round(3).to_string()); out['tau'] = rs.mean(numeric_only=True).to_dict()

def pick(S, col): return S.sort_values([col, 'g2', 'depth', 'cand'], ascending=[False, True, True, True]).iloc[0]
def select(F, strat, B, sel_model=None):
    F = F.copy()
    if strat == 'JNU': return pick(F, 'val_L0')
    s = 'sbar_' + sel_model; F['J'] = F[s] - BETA * F.g2 / B
    if strat == 'JNA': return pick(F, s)
    if strat == 'RAN': return pick(F.sort_values(['scr_val', 'g2', 'depth', 'cand'], ascending=[False, True, True, True]).head(K), 'J')
    if strat == 'RANX': return pick(F, 'J')
    raise ValueError

BUD = {'B2': 12, 'B3': 24} if df.g2.max() > 12 else {'B1': 6}
if tag.startswith('n6'): BUD = {'B2': 12, 'B3': 24}
rows = []
for (ds, seed), cell in df.groupby(['ds', 'seed']):
    for bn, B in BUD.items():
        F = cell[cell.g2 <= B]
        if len(F) < 5: continue
        for dep_m in MODELS:   # deployment noise
            r = select(F, 'JNU', B); rows.append(dict(ds=ds, seed=seed, bud=bn, deploy=dep_m, sel='ideal', strat='JNU', tn=r['test_' + dep_m], g2=r.g2, cand=r.cand))
            for sel_m in MODELS:
                for strat in ['JNA', 'RAN']:
                    r = select(F, strat, B, sel_m); rows.append(dict(ds=ds, seed=seed, bud=bn, deploy=dep_m, sel=sel_m, strat=strat, tn=r['test_' + dep_m], g2=r.g2, cand=r.cand))
            r = pick(F, 'test_' + dep_m); rows.append(dict(ds=ds, seed=seed, bud=bn, deploy=dep_m, sel='oracle', strat='ORC', tn=r['test_' + dep_m], g2=r.g2, cand=r.cand))
R = pd.DataFrame(rows); R.to_csv(f'v2sel_{tag}.csv', index=False)

def paired(a, b, bud, deploy):
    x = R[(R.bud == bud) & (R.deploy == deploy)]
    xa = x[(x.strat == a[0]) & (x.sel == a[1])].set_index(['ds', 'seed']); xb = x[(x.strat == b[0]) & (x.sel == b[1])].set_index(['ds', 'seed'])
    j = xa.join(xb, rsuffix='_b', how='inner'); d = (j.tn - j.tn_b).values
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    bs = rng.choice(d, size=(4000, len(d)), replace=True).mean(axis=1)
    return dict(bud=bud, deploy=deploy, a='%s[%s]' % a, b='%s[%s]' % b, n=len(d), diff=d.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), p=p, g2_diff=(j.g2 - j.g2_b).mean())
print('\n== Mean outcome (test acc under deployment noise) by selection noise model; B2 / B3')
for bn in BUD:
    t = R[R.bud == bn].groupby(['deploy', 'strat', 'sel']).agg(tn=('tn', 'mean'), g2=('g2', 'mean')).round(3); print(bn); print(t.to_string())
print('\n== Paired: noise-aware selection (selection noise = deployment noise) minus ideal-only selection (JNU)')
pr = []
for bn in BUD:
    for dm in MODELS:
        for strat in ['JNA', 'RAN']:
            pr.append(paired((strat, dm), ('JNU', 'ideal'), bn, dm))
        pr.append(paired(('JNA', 'DEP'), ('JNU', 'ideal'), bn, dm))   # mismatched: select with depolarizing, deploy elsewhere
pr = pd.DataFrame(pr); print(pr.round(4).to_string()); pr.to_csv(f'v2paired_{tag}.csv', index=False); out['paired'] = pr.to_dict('records')

# ---- routing: logical budget vs routed budget
print('\n== Routing: select under logical CX budget vs routed CX budget (deployment noise: routed depolarizing, highest level)')
rr = []
hr = hi['RT']
for (ds, seed), cell in df.groupby(['ds', 'seed']):
    for bn, B in BUD.items():
        Fl = cell[cell.g2 <= B]; Fr = cell[cell.g2r <= B]
        if len(Fl) < 5 or len(Fr) < 5: continue
        for name, F in (('logical', Fl), ('routed', Fr)):
            for strat in ['JNU', 'RAN']:
                r = select(F, 'JNU', B) if strat == 'JNU' else select(F, 'RAN', B, 'RT')
                rr.append(dict(ds=ds, seed=seed, bud=bn, budget_type=name, strat=strat, tn=r['test_' + hr], g2=r.g2, g2r=r.g2r, violates=float(r.g2r > B)))
rr = pd.DataFrame(rr); t = rr.groupby(['bud', 'strat', 'budget_type']).agg(tn=('tn', 'mean'), g2=('g2', 'mean'), g2r=('g2r', 'mean'), violation_rate=('violates', 'mean'), n=('tn', 'size')).round(3); print(t.to_string())
out['routing'] = t.reset_index().to_dict('records')
for bn in BUD:
    for strat in ['JNU', 'RAN']:
        a = rr[(rr.bud == bn) & (rr.strat == strat) & (rr.budget_type == 'routed')].set_index(['ds', 'seed']); b = rr[(rr.bud == bn) & (rr.strat == strat) & (rr.budget_type == 'logical')].set_index(['ds', 'seed'])
        j = a.join(b, rsuffix='_l', how='inner'); d = (j.tn - j.tn_l).values; p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        print(bn, strat, 'routed-budget minus logical-budget accuracy: %+.4f (p=%.3f), routed-CX of pick: %.2f vs %.2f' % (d.mean(), p, j.g2r.mean(), j.g2r_l.mean()))
json.dump(out, open(f'v2out_{tag}.json', 'w'), default=lambda o: float(o) if isinstance(o, np.floating) else str(o), indent=1)
