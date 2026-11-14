import sys, json, warnings
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, spearmanr, kendalltau, f as fdist
warnings.filterwarnings('ignore')
CSV = sys.argv[1] if len(sys.argv) > 1 else 'bench.csv'
df = pd.read_csv(CSV)
VAL = ['val0', 'val1', 'val2', 'val3']
df['sbar'] = df[VAL].mean(axis=1)
df['tn'] = df[['test1', 'test2', 'test3']].mean(axis=1)
BUD = {'B1': 6, 'B2': 12, 'B3': 24}
K, BETA = 8, 0.05
LV = [(0, 0), (0.0005, 0.005), (0.001, 0.01), (0.002, 0.02)]
rng = np.random.default_rng(12345)

def fhat(r, l):
    p1, p2 = LV[l]
    return (1 - p1) ** r.g1 * (1 - p2) ** r.g2

df['sproxy'] = df.apply(lambda r: np.mean([0.5 + (r.val0 - 0.5) * fhat(r, l) for l in range(4)]), axis=1)

def pick(S, col):
    return S.sort_values([col, 'g2', 'depth', 'cand'], ascending=[False, True, True, True]).iloc[0]

def is_ra_fixed(S):
    return S[((S.enc_fam != 'DRU') & (S.ans == 'RA2')) | ((S.enc_fam == 'DRU') & (S.ans_fam == 'RA'))]

def select(F, strat, B, beta=BETA, k=K):
    F = F.copy()
    F['J'] = F.sbar - beta * F.g2 / B
    F['Jp'] = F.sproxy - beta * F.g2 / B
    if strat == 'FIX':
        r = F[F.cand == 'ZZ1+RA2']; return r.iloc[0] if len(r) else None
    if strat == 'EO':
        G = is_ra_fixed(F); return pick(G, 'val0') if len(G) else None
    if strat == 'AO':
        G = F[F.enc == 'ZZ1']; return pick(G, 'val0') if len(G) else None
    if strat == 'IND':
        G = is_ra_fixed(F)
        if not len(G): return None
        e = pick(G, 'val0').enc
        return pick(F[F.enc == e], 'val0')
    if strat == 'JNU': return pick(F, 'val0')
    if strat == 'JNA': return pick(F, 'sbar')
    if strat == 'PRX': return pick(F, 'Jp')
    if strat == 'RANX': return pick(F, 'J')
    if strat == 'RAN':
        T = F.sort_values(['scr_val', 'g2', 'depth', 'cand'], ascending=[False, True, True, True]).head(k)
        return pick(T, 'J')
    if strat == 'ORC': return pick(F, 'tn')
    raise ValueError(strat)

def metrics(r):
    return dict(tn=r.tn, t0=r.test0, t3=r.test3, g2=r.g2, depth=r.depth, npar=r.nparams, cand=r.cand, sbar=r.sbar)

rows = []
for (ds, seed), cell in df.groupby(['ds', 'seed']):
    if len(cell) < 68: continue
    for bn, B in BUD.items():
        F = cell[cell.g2 <= B]
        for s in ['FIX', 'EO', 'AO', 'IND', 'JNU', 'JNA', 'PRX', 'RANX', 'RAN', 'ORC']:
            r = select(F, s, B)
            if r is None:
                rows.append(dict(ds=ds, seed=seed, bud=bn, strat=s, feasible=False))
            else:
                rows.append(dict(ds=ds, seed=seed, bud=bn, strat=s, feasible=True, **metrics(r)))
        # random search with same number of full trainings k, same objective
        Fj = F.copy(); Fj['J'] = Fj.sbar - BETA * Fj.g2 / B
        draws = []
        for _ in range(200):
            idx = rng.choice(len(Fj), size=min(K, len(Fj)), replace=False)
            draws.append(metrics(pick(Fj.iloc[idx], 'J')))
        rows.append(dict(ds=ds, seed=seed, bud=bn, strat='RND', feasible=True,
                         **{m: np.mean([d[m] for d in draws]) for m in ['tn', 't0', 't3', 'g2', 'depth', 'npar', 'sbar']}, cand='rand'))
res = pd.DataFrame(rows)
ncell = res.groupby('bud').apply(lambda g: g[['ds', 'seed']].drop_duplicates().shape[0])
print('cells:', ncell.to_dict())

def boot_ci(d, n=5000):
    bs = rng.choice(d, size=(n, len(d)), replace=True).mean(axis=1)
    return np.percentile(bs, [2.5, 97.5])

out = {}
# ---- main table
order = ['FIX', 'EO', 'AO', 'IND', 'JNU', 'JNA', 'PRX', 'RAN', 'RANX', 'RND', 'ORC']
print('\n=== Main table: mean over cells (feasible only); tn = noisy test acc (mean of 3 noise levels), t0 = ideal test acc')
main = {}
for bn in BUD:
    g = res[res.bud == bn]
    t = g.groupby('strat').apply(lambda x: pd.Series(dict(feas=x.feasible.mean(), tn=x.tn.mean(), tn_sd=x.tn.std(), t0=x.t0.mean(),
                                                         t3=x.t3.mean(), g2=x.g2.mean(), depth=x.depth.mean(), npar=x.npar.mean(), n=x.feasible.sum()))).loc[order]
    main[bn] = t.round(3)
    print(bn); print(t.round(3).to_string())
out['main'] = {b: main[b].reset_index().to_dict('records') for b in main}

# ---- paired comparisons vs RAN (primary outcome tn)
print('\n=== Paired comparisons: RAN minus X on noisy test accuracy (tn); Wilcoxon, bootstrap CI over cells; Holm within budget')
comp = []
for bn in BUD:
    g = res[(res.bud == bn)]
    ran = g[g.strat == 'RAN'].set_index(['ds', 'seed'])
    ps, items = [], []
    for s in ['FIX', 'EO', 'AO', 'IND', 'JNU', 'JNA', 'PRX', 'RND', 'RANX']:
        x = g[(g.strat == s) & g.feasible].set_index(['ds', 'seed'])
        j = ran.join(x, rsuffix='_x', how='inner')
        if len(j) < 5: continue
        d = (j.tn - j.tn_x).values
        try: p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        except Exception: p = 1.0
        lo, hi = boot_ci(d)
        items.append(dict(bud=bn, vs=s, n=len(d), diff=d.mean(), lo=lo, hi=hi, p=p, win=(d > 0).mean(), lose=(d < 0).mean(),
                          g2_diff=(j.g2 - j.g2_x).mean()))
        ps.append(p)
    # Holm
    idx = np.argsort(ps); m = len(ps); adj = np.zeros(m); run = 0
    for rank, i in enumerate(idx):
        run = max(run, (m - rank) * ps[i]); adj[i] = min(1, run)
    for it, a in zip(items, adj): it['p_holm'] = a
    comp += items
cdf = pd.DataFrame(comp); print(cdf.round(4).to_string()); out['paired'] = cdf.to_dict('records')

# per-dataset view at each budget
print('\n=== Per-dataset noisy test acc (tn) for key strategies')
pd_tab = res[res.strat.isin(['FIX', 'IND', 'JNU', 'JNA', 'RAN', 'RND', 'ORC'])].groupby(['bud', 'ds', 'strat']).tn.mean().unstack().round(3)
print(pd_tab.to_string()); out['perds'] = pd_tab.reset_index().to_dict('records')

# ---- ablation (B2)
# ---- sensitivity of RAN to beta and k
print('\n=== Sensitivity of RAN (tn) to beta and k (budget B2)')
sens = []
for beta in [0, 0.02, 0.05, 0.1, 0.2]:
    for k in [4, 8, 16]:
        vals, gg = [], []
        for (ds, seed), cell in df.groupby(['ds', 'seed']):
            if len(cell) < 68: continue
            F = cell[cell.g2 <= 12]
            r = select(F, 'RAN', 12, beta=beta, k=k); vals.append(r.tn); gg.append(r.g2)
        sens.append(dict(beta=beta, k=k, tn=np.mean(vals), g2=np.mean(gg)))
sdf = pd.DataFrame(sens); print(sdf.pivot(index='beta', columns='k', values='tn').round(3).to_string())
print(sdf.pivot(index='beta', columns='k', values='g2').round(2).to_string()); out['sens'] = sdf.to_dict('records')

# ---- screening bias
print('\n=== Screening: RAN (staged) vs RANX (exhaustive, same objective)')
sb = []
for bn, B in BUD.items():
    g = res[res.bud == bn]
    a = g[g.strat == 'RAN'].set_index(['ds', 'seed']); b = g[g.strat == 'RANX'].set_index(['ds', 'seed'])
    j = a.join(b, rsuffix='_x')
    same = (j.cand == j.cand_x).mean(); dtn = (j.tn - j.tn_x).mean(); dsb = (j.sbar - j.sbar_x).mean()
    sb.append(dict(bud=bn, same_pick=same, d_tn=dtn, d_sbar_val=dsb))
sbdf = pd.DataFrame(sb); print(sbdf.round(3).to_string()); out['screen'] = sbdf.to_dict('records')

# ---- cost accounting (function-evaluation units + wall time)
print('\n=== Cost (mean per cell): full-training equivalents and measured seconds')
cost = []
for bn, B in BUD.items():
    nF = []; 
    for (ds, seed), cell in df.groupby(['ds', 'seed']):
        if len(cell) < 68: continue
        nF.append((cell.g2 <= B).sum())
    nF = np.mean(nF)
    exh = nF * 300; ran = nF * 75 + min(K, nF) * 225
    cost.append(dict(bud=bn, feasible=nF, exh_fev=exh, ran_fev=ran, ratio=ran / exh))
cdf2 = pd.DataFrame(cost); print(cdf2.round(2).to_string()); out['cost'] = cdf2.to_dict('records')
print('mean t_train per candidate (s):', df.t_train.mean().round(3), ' mean t_eval (noisy 3 levels, s):', df.t_eval.mean().round(3))
out['time'] = dict(t_train=df.t_train.mean(), t_eval=df.t_eval.mean())

# ---- interaction ANOVA (balanced subset: non-DRU, 5 enc x 12 ans), seed-blocked
print('\n=== Two-way ANOVA (seed-blocked): encoding(5) x ansatz(12); eta^2 = SS/SS_total ; response = sbar (val) and tn (test noisy)')
an = []
for resp in ['sbar', 'tn']:
    for ds, g in df[df.enc_fam != 'DRU'].groupby('ds'):
        seeds = sorted(g.seed.unique()); encs = ['ANG', 'ZF1', 'ZF2', 'ZZ1', 'ZZ2']; anss = sorted(g.ans.unique(), key=lambda s: (s[:-1], s[-1]))
        Y = np.zeros((len(encs), len(anss), len(seeds)))
        for i, e in enumerate(encs):
            for j, a in enumerate(anss):
                for k_, s in enumerate(seeds):
                    Y[i, j, k_] = g[(g.enc == e) & (g.ans == a) & (g.seed == s)][resp].iloc[0]
        Y = Y - Y.mean(axis=(0, 1), keepdims=True) + Y.mean()   # remove seed (block) effect
        gm = Y.mean(); me = Y.mean(axis=(1, 2)); ma = Y.mean(axis=(0, 2)); mea = Y.mean(axis=2)
        ne, na, ns = Y.shape
        SSE = na * ns * ((me - gm) ** 2).sum(); SSA = ne * ns * ((ma - gm) ** 2).sum()
        SSEA = ns * ((mea - me[:, None] - ma[None, :] + gm) ** 2).sum()
        SSres = ((Y - mea[:, :, None]) ** 2).sum(); SSt = ((Y - gm) ** 2).sum()
        dfE, dfA, dfEA, dfr = ne - 1, na - 1, (ne - 1) * (na - 1), ne * na * (ns - 1) - (ns - 1) * 0
        dfr = (ne * na - 1) * (ns - 1)  # block x treatment error
        MSr = SSres / dfr
        FEA = (SSEA / dfEA) / MSr; pEA = fdist.sf(FEA, dfEA, dfr)
        FE = (SSE / dfE) / MSr; FA = (SSA / dfA) / MSr
        an.append(dict(resp=resp, ds=ds, eta_E=SSE / SSt, eta_A=SSA / SSt, eta_EA=SSEA / SSt, eta_res=SSres / SSt,
                       F_EA=FEA, p_EA=pEA, p_E=fdist.sf(FE, dfE, dfr), p_A=fdist.sf(FA, dfA, dfr), df_err=dfr))
adf = pd.DataFrame(an); print(adf.round(4).to_string()); out['anova'] = adf.to_dict('records')

# ---- proxy validity
print('\n=== Proxy validity (per cell, across all 68 candidates): Spearman of Fhat(level3) vs retention (val3/val0) and vs normalized degradation; mean over cells')
pv = []
for (ds, seed), cell in df.groupby(['ds', 'seed']):
    if len(cell) < 68: continue
    c = cell.copy(); c['F3'] = c.apply(lambda r: fhat(r, 3), axis=1)
    ok = c[c.val0 > 0.6]
    if len(ok) < 10: continue
    ret = ok.test3 / ok.test0
    dg = (ok.test0 - ok.test3) / (ok.test0 - 0.5)
    pv.append(dict(ds=ds, seed=seed, rho_ret_F=spearmanr(ok.F3, ret).statistic, rho_deg_F=spearmanr(ok.F3, dg).statistic,
                   rho_deg_g2=spearmanr(ok.g2, dg).statistic, rho_test3_F=spearmanr(c.F3, c.test3).statistic,
                   rho_test3_val0=spearmanr(c.val0, c.test3).statistic, n=len(ok)))
pvd = pd.DataFrame(pv); print(pvd.groupby('ds').mean(numeric_only=True).round(3).to_string()); print('overall mean:'); print(pvd.mean(numeric_only=True).round(3).to_string())
out['proxy'] = pvd.groupby('ds').mean(numeric_only=True).reset_index().to_dict('records'); out['proxy_all'] = pvd.mean(numeric_only=True).to_dict()

# ---- rank stability
print('\n=== Rank stability: Kendall tau between candidate rankings at ideal vs highest noise')
rs = []
for (ds, seed), cell in df.groupby(['ds', 'seed']):
    if len(cell) < 68: continue
    rs.append(dict(ds=ds, tau_val=kendalltau(cell.val0, cell.val3).statistic, tau_test=kendalltau(cell.test0, cell.test3).statistic))
rsd = pd.DataFrame(rs); print(rsd.groupby('ds').mean().round(3).to_string()); print(rsd.mean(numeric_only=True).round(3).to_string())
out['rank'] = rsd.groupby('ds').mean().reset_index().to_dict('records'); out['rank_all'] = rsd.mean(numeric_only=True).to_dict()

# ---- descriptive: by encoding family and CX bucket
print('\n=== Descriptive: mean test acc by encoding family (all candidates) at ideal and noise levels 1..3')
dd = df.groupby('enc').agg(g2=('g2', 'mean'), t0=('test0', 'mean'), t1=('test1', 'mean'), t2=('test2', 'mean'), t3=('test3', 'mean')).round(3)
print(dd.to_string()); out['by_enc'] = dd.reset_index().to_dict('records')
dd2 = df.groupby('ans_fam').agg(g2=('g2', 'mean'), t0=('test0', 'mean'), t3=('test3', 'mean')).round(3); print(dd2.to_string()); out['by_ans'] = dd2.reset_index().to_dict('records')
df['g2b'] = pd.cut(df.g2, [0, 6, 12, 24, 40], labels=['<=6', '7-12', '13-24', '>24'])
dd3 = df.groupby('g2b').agg(n=('g2', 'size'), t0=('test0', 'mean'), t3=('test3', 'mean'), deg=('test0', lambda x: 0)).round(3)
dd3['drop'] = (df.groupby('g2b').test0.mean() - df.groupby('g2b').test3.mean()).round(3); print(dd3[['n', 't0', 't3', 'drop']].to_string()); out['by_g2'] = dd3.reset_index().drop(columns='deg').to_dict('records')
dd4 = df.groupby(['ds']).agg(t0=('test0', 'mean'), t3=('test3', 'mean'), best0=('test0', 'max')).round(3); print(dd4.to_string())

# ---- classical references
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from run_bench import prepare
cl = []
for (ds, seed), cell in df.groupby(['ds', 'seed']):
    if len(cell) < 68: continue
    Xtr, ytr, Xva, yva, Xte, yte = prepare(ds, seed)
    best = None
    for C in [0.1, 1, 10]:
        m = SVC(C=C).fit(Xtr, ytr); v = m.score(Xva, yva)
        if best is None or v > best[0]: best = (v, m.score(Xte, yte))
    lr = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
    cl.append(dict(ds=ds, seed=seed, svm=best[1], lr=lr.score(Xte, yte)))
cld = pd.DataFrame(cl); print('\n=== Classical reference (same 4 features, test acc)'); print(cld.groupby('ds')[['svm', 'lr']].mean().round(3).to_string())
print(cld[['svm', 'lr']].mean().round(3).to_string()); out['classical'] = cld.groupby('ds')[['svm', 'lr']].mean().reset_index().to_dict('records')

# ---- top candidates
top = df.groupby('cand').agg(g2=('g2', 'first'), t0=('test0', 'mean'), tn=('tn', 'mean'), sbar=('sbar', 'mean')).sort_values('tn', ascending=False)
print('\n=== Top 10 / bottom 5 candidates by mean noisy test acc (all cells)'); print(top.head(10).round(3).to_string()); print(top.tail(5).round(3).to_string())
out['top'] = top.head(10).round(3).reset_index().to_dict('records'); out['bottom'] = top.tail(5).round(3).reset_index().to_dict('records')

# ---- selection frequency of RAN picks
print('\n=== Most frequently selected configs by RAN (B2)')
sf = res[(res.strat == 'RAN') & (res.bud == 'B2')].cand.value_counts().head(8); print(sf.to_string()); out['ran_picks_B2'] = sf.to_dict()
sf1 = res[(res.strat == 'RAN') & (res.bud == 'B3')].cand.value_counts().head(8); print('B3'); print(sf1.to_string()); out['ran_picks_B3'] = sf1.to_dict()
sf1 = res[(res.strat == 'JNU') & (res.bud == 'B3')].cand.value_counts().head(8); print('JNU B3'); print(sf1.to_string()); out['jnu_picks_B3'] = sf1.to_dict()
res.to_csv('selection_results_TAG.csv', index=False)
json.dump(out, open('analysis_out_TAG.json', 'w'), default=lambda o: float(o) if isinstance(o, (np.floating,)) else str(o), indent=1)
print('\nn rows', len(df), 'cells', df.groupby(['ds', 'seed']).ngroups)
