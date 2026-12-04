# final model on ALL labelled rows, then flag the rows with no label. Thresholds/iterations = mean over the 5 CV rounds (no test peeking).
import sys, json, glob, time; sys.path.insert(0,'src')
from common import *
from sklearn.feature_selection import chi2, SelectKBest
import lightgbm as lgb
model=sys.argv[1]; assert model=='lgbm'
d,Y=load(); t0=time.time()
fz=Featurizer().fit(d); X=fz.transform(d); H=hard_rules(d)
Js=[json.load(open(f'out/{model}_r{r}.json'))['targets'] for r in range(5)]
res=pd.DataFrame({'code':Y.code}); info={}
for t in T:
    keep=fz.keep_cols(t); y=Y[t].values; kn=~np.isnan(y); Xt=X[:,keep]
    tr=kn&Y.parsed.values if t in ALLERGY else kn      # same training population as in CV
    ts=float(np.mean([J[t]['t_safe'] for J in Js])); tn=float(np.mean([J[t]['t_notsafe'] for J in Js]))
    it=int(np.mean([J[t]['params']['best_iteration'] for J in Js]))
    sel=SelectKBest(chi2,k=4000).fit(Xt[tr],y[tr].astype(int)); A=sel.transform(Xt).astype(np.float32)
    w=np.where(y[tr]==0,4.0,1.0)
    m=lgb.LGBMClassifier(n_estimators=max(it,20),learning_rate=0.1,num_leaves=63,min_child_samples=20,colsample_bytree=0.5,subsample=0.8,subsample_freq=1,reg_lambda=1.0,n_jobs=3,verbose=-1,random_state=0).fit(A[tr],y[tr].astype(int),sample_weight=w)
    p=m.predict_proba(A[~kn])[:,1]
    if t in H:
        fs,fn=H[t]; p[fs[~kn]]=1.0; p[fn[~kn]]=0.0
    dec=decide(p,ts,tn)
    col=np.where(y==1,'safe',np.where(y==0,'not safe','')).astype(object)
    col[~kn]=np.where(dec==1,'safe',np.where(dec==0,'not safe','unknown'))
    src=np.where(kn,'label','model').astype(object)
    pc=np.full(len(y),np.nan); pc[~kn]=p
    res[t]=col; res[t+'_source']=src; res[t+'_p_safe']=pc
    info[t]=dict(missing=int((~kn).sum()),filled_safe=int((dec==1).sum()),filled_not_safe=int((dec==0).sum()),unknown=int((dec==-1).sum()),t_safe=ts,t_notsafe=tn,n_estimators=it)
    print(t,info[t],round(time.time()-t0),flush=True)
res.to_csv('out/diet_flags_all_products.csv.gz',index=False)
json.dump(info,open('out/fill_info.json','w'),indent=1)
