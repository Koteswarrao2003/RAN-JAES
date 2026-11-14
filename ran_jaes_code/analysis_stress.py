import numpy as np, pandas as pd, warnings
from scipy.stats import wilcoxon, spearmanr, kendalltau
warnings.filterwarnings('ignore')
rng = np.random.default_rng(99)
st = pd.read_csv('stress.csv'); b = pd.read_csv('bench.csv')
m = st.merge(b[['ds','seed','cand','val0','val1','val2','val3','test0','test1','test2','test3','enc_fam','ans_fam','enc','ans']], on=['ds','seed','cand'], suffixes=('', '_o'))
print('rows', len(st), 'cells', st.groupby(['ds','seed']).ngroups)
print('reproducibility: share of rows with identical val0..3,test0..3 vs original run:',
      np.mean([(m[f'val{i}'] == m[f'val{i}_o']).mean() for i in range(4)] + [(m[f'test{i}'] == m[f'test{i}_o']).mean() for i in range(4)]).round(4))
df = m.copy()
df['t45'] = df[['test4','test5']].mean(axis=1); df['v45'] = df[['val4','val5']].mean(axis=1)
df['sbar'] = df[['val0','val1','val2','val3']].mean(axis=1)
print('\nMean test acc by level (all candidates):'); print(df[[f'test{i}' for i in range(6)]].mean().round(4).to_string())
for nm, g in [('enc_fam', df.groupby('enc_fam')), ('ans_fam', df.groupby('ans_fam'))]:
    print(f'\nBy {nm}'); print(g[[f'test{i}' for i in [0,3,4,5]]].mean().round(3).to_string())
df['g2b'] = pd.cut(df.g2, [0,6,12,24,40], labels=['<=6','7-12','13-24','>24'])
t = df.groupby('g2b')[['test0','test3','test4','test5']].mean().round(3); t['n'] = df.groupby('g2b').size(); print('\nBy CX bucket'); print(t.to_string())
def fh(r, p1, p2): return (1-p1)**r.g1 * (1-p2)**r.g2
rows = []
for (ds, seed), c in df.groupby(['ds','seed']):
    c = c.copy(); c['F5'] = c.apply(lambda r: fh(r, 0.01, 0.10), axis=1)
    ok = c[c.val0 > 0.6]
    dg = (ok.test0 - ok.test5) / (ok.test0 - 0.5)
    rows.append(dict(ds=ds, seed=seed, tau_val=kendalltau(c.val0, c.val5).statistic, tau_test=kendalltau(c.test0, c.test5).statistic,
                     rho_deg_F=spearmanr(ok.F5, dg).statistic, rho_deg_g2=spearmanr(ok.g2, dg).statistic, rho_t5_val0=spearmanr(c.val0, c.test5).statistic, rho_t5_F=spearmanr(c.F5, c.test5).statistic))
pv = pd.DataFrame(rows); print('\nRank/proxy at level 5 (p2=0.10), mean over cells'); print(pv.mean(numeric_only=True).round(3).to_string())
print(pv.groupby('ds').mean(numeric_only=True).round(3).to_string())
def pick(S, col): return S.sort_values([col,'g2','depth','cand'], ascending=[False,True,True,True]).iloc[0]
def ra_fixed(S): return S[((S.enc_fam!='DRU')&(S.ans=='RA2'))|((S.enc_fam=='DRU')&(S.ans_fam=='RA'))]
out = []
for (ds, seed), cell in df.groupby(['ds','seed']):
    for bn, B in {'B1':6,'B2':12,'B3':24}.items():
        F = cell[cell.g2 <= B].copy()
        F['sproxy5'] = F.apply(lambda r: 0.5 + (r.val0-0.5)*fh(r,0.01,0.10), axis=1)
        picks = {'IND': None}
        G = ra_fixed(F)
        e = pick(G,'val0').enc; picks['IND'] = pick(F[F.enc==e],'val0')
        picks['JNU'] = pick(F,'val0'); picks['JNA'] = pick(F,'sbar'); picks['JNH'] = pick(F,'v45'); picks['PRX5'] = pick(F,'sproxy5'); picks['ORC'] = pick(F,'t45')
        fx = F[F.cand=='ZZ1+RA2']
        if len(fx): picks['FIX'] = fx.iloc[0]
        for s, r in picks.items():
            out.append(dict(ds=ds, seed=seed, bud=bn, strat=s, t45=r.t45, t5=r.test5, t0=r.test0, g2=r.g2, cand=r.cand))
res = pd.DataFrame(out)
print('\n=== Stress selection: mean test acc at p2 in {0.05,0.10} (t45) / at 0.10 (t5) / ideal (t0), CX')
for bn in ['B1','B2','B3']:
    g = res[res.bud==bn].groupby('strat').agg(t45=('t45','mean'), t5=('t5','mean'), t0=('t0','mean'), g2=('g2','mean'), n=('t45','size')).round(3)
    print(bn); print(g.loc[[s for s in ['FIX','IND','JNU','JNA','JNH','PRX5','ORC'] if s in g.index]].to_string())
print('\n=== Paired (t45): a minus b; Wilcoxon p; bootstrap 95% CI')
def paired(bn, a, bb, col='t45'):
    g = res[res.bud==bn]; x = g[g.strat==a].set_index(['ds','seed']); y = g[g.strat==bb].set_index(['ds','seed'])
    j = x.join(y, rsuffix='_y', how='inner'); d = (j[col]-j[col+'_y']).values
    p = wilcoxon(d).pvalue if np.any(d!=0) else 1.0
    bs = rng.choice(d, size=(5000,len(d)), replace=True).mean(axis=1)
    return dict(bud=bn, a=a, b=bb, n=len(d), diff=d.mean(), lo=np.percentile(bs,2.5), hi=np.percentile(bs,97.5), p=p)
pr = pd.DataFrame([paired(bn,a,bb) for bn in ['B1','B2','B3'] for a,bb in [('JNH','JNU'),('JNH','IND'),('JNA','JNU'),('PRX5','JNU'),('JNH','JNA')]])
print(pr.round(4).to_string())
res.to_csv('stress_selection.csv', index=False); pr.to_csv('stress_paired.csv', index=False)
print('\nhow often JNH != JNU:', {bn: (lambda g: (g[g.strat=='JNH'].set_index(['ds','seed']).cand != g[g.strat=='JNU'].set_index(['ds','seed']).cand).mean())(res[res.bud==bn]).round(3) for bn in ['B1','B2','B3']})
