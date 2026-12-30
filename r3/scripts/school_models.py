"""R3 school sensitivity models (Table S2.4E). Requires restricted input.

Use an authorized long CSV with an additional school column coded A to D.
The input stays outside the repository. Only aggregate contrasts are written.
See ../README.md for the model specification, input schema and scope.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy import stats, optimize
from collections import Counter

primary = ['CJARS_ss', 'CJARS_ps', 'CJARS_sjas', 'BS_RJA', 'BS_IJA', 'BS_EC',
           'BS_FL', 'BS_T', 'JAST_arja', 'JAST_aija']
secondary = ['GARS_rr','GARS_si','GARS_sc','GARS_er','ACSF_tp','ACSF_cc']
outcomes = primary + secondary

def source_data(path):
    if Path(__file__).resolve().parents[2] in path.resolve().parents:
        raise ValueError("Keep the controlled input outside the repository.")
    d = pd.read_csv(path, usecols=['id','time','group','verbal','school']+outcomes)
    assert d.shape[0] == 129 and not d.duplicated(['id','time']).any()
    assert d.id.nunique() == 43 and set(d.time) == {'T1','T2','T3'}
    assert set(d.school)==set('ABCD') and set(d.group)==set(d.verbal)=={0,1}
    assert d.groupby('id')[['school','group','verbal']].nunique().eq(1).all().all()
    d['school'] = d.school.map(dict(A=1,B=2,C=3,D=4))
    return d

def reference_data(repo):
    return (pd.read_csv(repo/'data'/'analysis_long.csv'),
            pd.read_csv(repo/'results'/'contrast_results.csv'),
            pd.read_csv(repo/'results'/'multiplicity_results.csv'))

def profiles(d):
    # Compare multisets of complete three-visit profiles, without matching or
    # exporting study identifiers. Tolerance only for Excel/CSV float precision.
    cols=['group','verbal']+outcomes
    return Counter(tuple(r) for r in d.pivot(index='id',columns='time',values=cols)
                   .round(7).fillna(-99999).to_numpy())

def fit(d,outcome,model):
    # The first seven terms are the archived main model, including verbal status.
    a=d.dropna(subset=[outcome])
    g=a.group.to_numpy(float)
    post=(a.time=='T2').to_numpy(float)
    follow=(a.time=='T3').to_numpy(float)
    cols=[np.ones(len(a)),g,post,follow,g*post,g*follow,a.verbal.to_numpy(float)]
    if model!='original':
        for s in (2,3,4):
            z=(a.school==s).to_numpy(float)
            cols.append(z)
            if model=='school_time':
                cols.extend([z*post,z*follow])
    X=np.column_stack(cols)
    y=a[outcome].to_numpy(float)
    n,p=X.shape
    assert np.linalg.matrix_rank(X)==p
    # Grouping is by child, never by school. For a child with m visits the
    # working covariance is exp(s)*(I_m+exp(q)*11'). This equals a random
    # intercept plus residual error. Profile residual variance out of REML.
    Z=np.column_stack((X,y))
    _,i,counts=np.unique(a.id.to_numpy(),return_inverse=True,return_counts=True)
    by_child=np.zeros((len(counts),p+1))
    np.add.at(by_child,i,Z)
    cross=Z.T@Z
    def terms(q):
        ratio=np.exp(q)
        den=1.+ratio*counts
        info=cross-(by_child.T*(ratio/den))@by_child
        xx=info[:-1,:-1]
        xy=info[:-1,-1]
        beta=np.linalg.solve(xx,xy)
        rss=info[-1,-1]-xy@beta
        logdet=np.log(den).sum()+np.linalg.slogdet(xx)[1]
        return logdet,rss,beta,np.linalg.inv(xx)
    def pr(q):
        ld,ss,_,_=terms(q)
        return ld+(n-p)*np.log(ss/(n-p))
    opt=optimize.minimize_scalar(pr,bounds=(-18,18),method='bounded',options={'xatol':1.e-10})
    if not opt.success or abs(opt.x)>17.9: raise ValueError(f'Check variance boundary: {model} {outcome}')
    q=opt.x
    _,rss,beta,C=terms(q)
    s=np.log(rss/(n-p))
    def crit(s,q):
        ld,r,_,_=terms(q)
        return (n-p)*s+ld+np.exp(-s)*r
    # Satterthwaite df for each specific difference in change, using the
    # observed information for (log residual variance, log variance ratio).
    h=0.0005
    H=np.zeros((2,2))
    H[0,0]=n-p
    H[1,1]=(crit(s,q+h)-2*crit(s,q)+crit(s,q-h))/h**2
    H[0,1]=H[1,0]=-(terms(q+h)[1]-terms(q-h)[1])*np.exp(-s)/(2*h)
    assert np.min(np.linalg.eigvalsh(H))>0
    A=2*np.linalg.inv(H)
    dC=(terms(q+h)[3]-terms(q-h)[3])/(2*h)
    results=[]
    for j,t in [(4,'T2'),(5,'T3')]:
        v=C[j,j]*np.exp(s)
        grad=np.array([v,dC[j,j]*np.exp(s)])
        df=2*v**2/(grad@A@grad)
        se=np.sqrt(v)
        margin=stats.t.ppf(.975,df)*se
        results.append(dict(outcome=outcome,visit=t,family='primary' if outcome in primary else 'secondary',
                            n_children=len(counts),n_observations=n,model=model,estimate=beta[j],
                            se=se,df=df,lo95=beta[j]-margin,hi95=beta[j]+margin,
                            p=2*stats.t.sf(abs(beta[j]/se),df)))
    return results

def holm(p):
    p=np.asarray(p)
    ix=p.argsort()
    a=np.empty_like(p)
    a[ix]=np.minimum(1,np.maximum.accumulate(np.arange(len(p),0,-1)*p[ix]))
    return a

def run(private_input,repo,out):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use a new or empty output folder.")
    d=source_data(private_input)
    published,reference,multiplicity=reference_data(repo)
    assert profiles(d)==profiles(published), 'Analysis data differ from archive. Check the version.'
    rows=[]
    for model in ['original','school','school_time']:
        for outcome in outcomes: rows.extend(fit(d,outcome,model))
    res=pd.DataFrame(rows)
    res['p_holm']=res.groupby(['model','family']).p.transform(holm)
    res['holm_below_05']=res.p_holm<.05
    ref=reference.loc[reference.contrast.str.startswith('Treatment difference in change')].copy()
    ref['visit']=ref.contrast.str[-2:]
    ref=ref.merge(multiplicity[['outcome','contrast','Holm_within_family']],on=['outcome','contrast'],validate='1:1')
    comp=res.query('model=="original"').merge(ref,on=['outcome','visit'],validate='1:1')
    assert len(comp)==32
    print('Maximum absolute difference vs the trial archive')
    for key,source,tol in [('estimate','adj_estimate',.00002),('se','adj_se',.00002),('p_holm','Holm_within_family',.0001)]:
        delta=np.max(np.abs(comp[key]-comp[source]))
        print(key,delta)
        assert delta<tol
    res=res.merge(res.loc[res.model=='original',['outcome','visit','estimate','se','p_holm']].rename(
        columns={'estimate':'original_estimate','se':'original_se','p_holm':'original_holm'}),on=['outcome','visit'],validate='m:1')
    res['difference_in_original_se']=(res.estimate-res.original_estimate)/res.original_se
    res['changed_holm_decision']=res.holm_below_05!=(res.original_holm<.05)
    res['direction_changed']=res.estimate*res.original_estimate<0
    for model,sub in res.groupby('model'):
        print(model,'n contrasts',len(sub),'Holm below .05',int(sub.holm_below_05.sum()),
              'changed decisions',int(sub.changed_holm_decision.sum()),'sign changes',int(sub.direction_changed.sum()),
              'largest absolute shift in original SEs',round(sub.difference_in_original_se.abs().max(),4))
        changed=sub.loc[sub.changed_holm_decision | sub.direction_changed,['outcome','visit','estimate','original_estimate','p_holm','original_holm']]
        if len(changed): print(changed.to_string(index=False))
    out.mkdir(exist_ok=True,parents=True)
    res.to_csv(out/'school_contrasts.csv',index=False,float_format='%.10g')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('private_input',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[2])
    args=parser.parse_args()
    run(args.private_input,args.repo,args.output)
