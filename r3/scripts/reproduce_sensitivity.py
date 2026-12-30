"""R3 stratified permutation tests and companion results for Table S2.4.

The covariance is fixed under the model without treatment terms. The Wald
test model includes group, visit, group by visit and baseline verbal status.
Main and alternative model estimates are read from the archived result files.
Only outcome-level summaries are written. See ../README.md for scope.
"""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

N = 100_000
SEED = 20260825
JA = ['CJARS_ss','CJARS_ps','CJARS_sjas','BS_RJA','BS_IJA','BS_EC',
      'BS_FL','BS_T','JAST_arja','JAST_aija']
SC = ['GARS_rr','GARS_si','GARS_sc','GARS_er','ACSF_tp','ACSF_cc']
TESTS = ['overall','T2','T3']
SOURCE_LABELS = ['Omnibus Group x Time (2 df)'] + [
    f'Treatment difference in change T1->{t}' for t in TESTS[1:]]

def holm(s):
    """Adjust a full outcome family, without rounding p-values."""
    p = s.to_numpy(float)
    assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
    ix = np.argsort(p)
    out = np.empty_like(p)
    out[ix] = np.minimum(1, np.maximum.accumulate(p[ix] * np.arange(len(p),0,-1)))
    return out

def reml_cov(x,y,subject):
    """Profile REML for error variance I + random-intercept variance ZZ'."""
    _, ii, n = np.unique(subject, return_inverse=True, return_counts=True)
    by_child = np.eye(len(n))[ii]
    df = len(y) - x.shape[1]
    grouped = by_child.T @ np.column_stack((x, y))
    def fit(logratio, output=False):
        ratio = np.expm1(logratio)
        fac = ratio / (1 + n * ratio)
        wx_y = np.column_stack((x,y)) - (fac[:,None] * grouped)[ii]
        info = x.T @ wx_y[:,:-1]
        est = np.linalg.solve(info, x.T @ wx_y[:,-1])
        residual = y - x @ est
        quad = residual @ (wx_y[:,-1] - wx_y[:,:-1] @ est)
        sig2 = quad / df
        if output:
            return sig2*(np.eye(3)+ratio*np.ones((3,3)))
        return df*np.log(sig2) + np.log1p(n*ratio).sum() + np.linalg.slogdet(info)[1]
    r = minimize_scalar(fit, bounds=(0,22), method='bounded',options={'xatol':1e-11})
    if not r.success or r.x >= 21.99: raise RuntimeError("REML optimization failed")
    return fit(0 if fit(0)<r.fun else r.x,True)

def prepare(tab, outcome):
    d = tab.loc[tab[outcome].notna()].copy()
    ids,subject = np.unique(d.id,return_inverse=True)
    first=d.drop_duplicates('id').set_index('id').loc[ids]
    group = first.group.to_numpy(float)
    strata = first.verbal.to_numpy(int)
    times = d.time.map({'T1':0,'T2':1,'T3':2}).to_numpy(int)
    C = np.column_stack([np.ones(len(d)),times==1,times==2])
    B = np.column_stack([C,d.verbal])
    y = d[outcome].to_numpy(float)
    # Estimate covariance using visit and verbal status only.
    sigma=reml_cov(B,y,subject)
    P=[];Q=[];R=[];U=[];V=[]
    for i in range(len(ids)):
        ok=subject==i
        t=times[ok]
        si=np.linalg.inv(sigma[np.ix_(t,t)])
        b,c = B[ok],C[ok]
        P.append(b.T@si@b);Q.append(b.T@si@c);R.append(c.T@si@c)
        U.append(b.T@si@y[ok]);V.append(c.T@si@y[ok])
    fit = (np.sum(P,axis=0),np.reshape(Q,(len(ids),12)),
                 np.reshape(R,(len(ids),9)),np.sum(U,axis=0),np.array(V))
    return group, [np.flatnonzero(strata==s) for s in np.unique(strata)],fit

def wald(g,fit):
    """Solve repeated-measures GLS for assignments, using child-level sums."""
    P,Q,R,U,V=fit
    m=len(g)
    A=np.empty((m,7,7)); h=np.empty((m,7))
    A[:,:4,:4]=P;A[:,:4,4:]=(g@Q).reshape(m,4,3)
    A[:,4:,:4]=A[:,:4,4:].transpose(0,2,1)
    A[:,4:,4:]=(g@R).reshape(m,3,3)
    h[:,:4]=U;h[:,4:]=g@V
    cov=np.linalg.inv(A)
    beta=(cov@h[:,:,None])[:,5:,0]
    var=cov[:,5:,5:]
    t=beta/np.sqrt(var.diagonal(axis1=1,axis2=2))
    F=(beta*np.linalg.solve(var,beta[:,:,None])[:,:,0]).sum(1)/2
    return np.column_stack([F,t]),beta

def perms(tab,outcome):
    g,strata,fit=prepare(tab,outcome)
    seed=int.from_bytes(hashlib.sha256(f'{SEED}:{outcome}'.encode()).digest()[:8],'little')
    rng=np.random.default_rng(seed)
    actual,est=wald(g[None,:],fit)
    exceed=np.zeros(3,dtype=int)
    for start in range(0,N,5000):
        G=np.empty((min(N-start,5000),len(g)))
        for row in G:
            for ids in strata:
                row[ids]=rng.permutation(g[ids])
        stats,_=wald(G,fit)
        if not np.isfinite(stats).all():
            raise ValueError("Nonfinite permutation statistic")
        # F is nonnegative, the two t tests are two-sided. Include numerical ties.
        exceed+=(np.abs(stats) >= np.abs(actual[0])-1e-11).sum(0)
    p=(exceed+1)/(N+1)
    out={'outcome':outcome,'test':TESTS, 'n_with_data':len(g),
         'n_permutations':N,'perm_stat':actual[0],
         'perm_point_estimate':np.r_[np.nan,est[0]],
         'perm_p':p,'perm_mcse':np.sqrt(p*(1-p)/(N+1))}
    return pd.DataFrame(out)

def run(root,output):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Specify an empty or new output directory.')
    output.mkdir(exist_ok=True,parents=True)
    results=root/'results'
    data=pd.read_csv(root/'data'/'analysis_long.csv').sort_values(['id','time'])
    assert len(data)==129 and data.id.nunique()==43
    assert data.groupby('id')[['verbal','group']].nunique().eq(1).all().all()
    assert data.groupby('id').time.nunique().eq(3).all()
    assert set(data.verbal)==set(data.group)=={0,1}
    con=pd.read_csv(results/'contrast_results.csv')
    con=con[con.contrast.isin(SOURCE_LABELS)].copy()
    con['test']=con.contrast.map(dict(zip(SOURCE_LABELS,TESTS)))
    assert set(con.outcome)==set(JA+SC) and len(con)==48
    blocks=[]
    for o in JA+SC:
        blocks.append(perms(data,o))
        print(o,flush=True)
    alltests=pd.concat(blocks).merge(con,on=['outcome','test'],validate='one_to_one')
    alltests['family']=np.where(alltests.outcome.isin(JA),'Primary','Secondary')
    index=['family','outcome','test','n_with_data','n_permutations']
    per=['perm']
    o=alltests[alltests.test=='overall'].copy()
    assert len(o)==16
    counts=pd.read_csv(results/'behavioral_nb_results.csv')
    counts=counts[counts.contrast.str.startswith('Omnibus')].copy()
    assert len(counts)==5
    counts['count_chi2']=counts.test.str.split('=').str[-1].astype(float)
    counts=counts.rename(columns={'p':'count_p'})
    o=o.merge(counts[['outcome','count_chi2','count_p']],on='outcome',how='left',validate='one_to_one')
    keys=['adj_F','adj_num_df','adj_den_df','adj_p','perm_stat','perm_p','perm_mcse',
          'count_chi2','count_p']
    o[index+keys].to_csv(output/'omnibus_16.csv',index=False)
    m=alltests[alltests.test!='overall'].copy()
    assert len(m)==32
    assert m.groupby('family').size().to_dict()=={'Primary':20,'Secondary':12}
    cols=index+['scoring']
    for k in ['adj','unadj']+per:
        m[k+'_holm']=m.groupby('family')[k+'_p'].transform(holm)
        suffixes = (['_estimate','_ci_lo','_ci_hi','_d','_p','_holm']
                    if k in ['adj','unadj'] else ['_point_estimate','_stat','_p','_mcse','_holm'])
        cols += [k+t for t in suffixes]
    m['abs_d_shift']=np.abs(m.adj_d - m.unadj_d)
    cols.append('abs_d_shift')
    ref=pd.read_csv(results/'multiplicity_results.csv').set_index(['outcome','contrast'])
    assert np.allclose(m.adj_holm,ref.loc[pd.MultiIndex.from_frame(m[['outcome','contrast']]),'Holm_within_family'])
    m[cols].to_csv(output/'contrasts_32.csv', index=False)
    print(m.loc[(m.adj_holm<.05)!=(m.perm_holm<.05),
                ['outcome','test','adj_holm','perm_holm']])
    print('max absolute change in d',abs(m.adj_d-m.unadj_d).max())
    # Verify both raters are represented as expected for all observed scores.
    rats=pd.read_csv(root/'data'/'behavioral_raters_long.csv').set_index(['id','time'])
    tab=data.set_index(['id','time'])
    for k in [x for x in JA if x.startswith('BS_')]:
        both=(rats[k+'_M']+rats[k+'_Z']).reindex(tab.index)
        assert np.allclose(both/2,tab[k],equal_nan=True)
        assert np.equal(both.dropna()%1,0).all()
    tbl=[]
    for f in ['behavioral_nb_results','acsf_ordinal_results','jast_ordinal_results']:
        a=pd.read_csv(results/(f+'.csv'))
        a=a[a.contrast.str.startswith('T1->')].copy()
        a['test']=a.contrast.str[4:6]
        nb=f.startswith('behavioral')
        a['effect']='Ratio of count ratios' if nb else 'Ratio of cumulative odds ratios'
        a['estimate_alt']=a['IRR' if nb else 'OR']
        a['ci_low_alt']=a['IRR_ci_lo' if nb else 'or_ci_lo']
        a['ci_high_alt']=a['IRR_ci_hi' if nb else 'or_ci_hi']
        a['model']=f
        a['flag']=a.outcome.map({
            'BS_FL':'Boundary: random intercept SD near zero and very low dispersion',
            'JAST_arja':'Ridge 0.001; wide intervals',
            'JAST_aija':'Quasi-separation; ridge 0.001; unstable',
            'ACSF_tp':'Quasi-separation; unstable',
            'ACSF_cc':'Random intercept SD over 400 million; unstable'
        }).fillna('Exploratory count model of two-rater sums')
        tbl.append(a[['outcome','test','model','effect','estimate_alt','ci_low_alt','ci_high_alt',
                     'p','re_sd','flag']].rename(columns={'p':'nominal_p_alt'}))
    q=pd.concat(tbl).merge(m[['outcome','test','adj_estimate','adj_ci_lo','adj_ci_hi','adj_p','adj_holm']],
                          on=['outcome','test'],validate='one_to_one')
    assert len(q)==18
    q.to_csv(output/'alternative_fits_18.csv',index=False)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repository',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--check', action='store_true', help='Compare generated outputs to the archived R3 files.')
    a=parser.parse_args()
    run(a.repository,a.output)
    if a.check:
        known=Path(__file__).resolve().parents[1]/'results'
        for name in ('contrasts_32.csv','omnibus_16.csv','alternative_fits_18.csv'):
            pd.testing.assert_frame_equal(pd.read_csv(a.output/name),pd.read_csv(known/name),
                                          check_exact=False,atol=1e-8,rtol=1e-7)
        print("All three CSVs match the stored R3 results within tolerance.")
