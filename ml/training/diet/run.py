import sys, time, json, os; sys.path.insert(0,'src')
from common import *
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
model, rnd = sys.argv[1], int(sys.argv[2]); K=5
d,Y=load(); te_f=rnd; va_f=(rnd+1)%K
tr=(Y.fold!=te_f)&(Y.fold!=va_f); va=Y.fold==va_f; te=Y.fold==te_f
t0=time.time()
fz=Featurizer().fit(d[tr])   # fit on TRAIN fold only
X={k:fz.transform(d[m]) for k,m in (('tr',tr),('va',va),('te',te))}
print('features',X['tr'].shape,time.time()-t0,flush=True)
out={}; logs={}
for t in T:
    keep=fz.keep_cols(t)
    yy={k:Y.loc[m,t].values for k,m in (('tr',tr),('va',va),('te',te))}
    kn={k:~np.isnan(v) for k,v in yy.items()}
    Xt={k:X[k][kn[k]][:,keep] for k in X}; yt={k:yy[k][kn[k]].astype(int) for k in yy}
    best=None
    for C in [0.5,4.0]:
        m=LogisticRegression(C=C,solver='liblinear',max_iter=200).fit(Xt['tr'],yt['tr'])
        ll=log_loss(yt['va'],m.predict_proba(Xt['va'])[:,1])
        if best is None or ll<best[0]: best=(ll,C,m)
    m=best[2]
    pva=m.predict_proba(Xt['va'])[:,1]; pte=m.predict_proba(Xt['te'])[:,1]
    vc,ts,tn=tune(pva,yt['va'],t)
    dte=decide(pte,ts,tn); cte=cost(yt['te'],dte,t)
    r=dict(C=best[1],t_safe=float(ts),t_notsafe=float(tn),val_cost_per_1000=1000*vc,test_cost_per_1000=1000*float(cte.mean()),
           test_acc=float(((pte>=.5)==yt['te']).mean()),answered=float((dte!=-1).mean()),
           acc_answered=float((dte[dte!=-1]==yt['te'][dte!=-1]).mean()),false_safe=int(((dte==1)&(yt['te']==0)).sum()),
           false_notsafe=int(((dte==0)&(yt['te']==1)).sum()),unknown=int((dte==-1).sum()),n_test=int(len(dte)),
           always_unknown_per_1000=600.0)
    logs[t]=r; print(t,r,flush=True)
    out[t]=dict(pva=pva,pte=pte,yva=yt['va'],yte=yt['te'],code_te=Y.code.values[te][kn['te']])
    if model=='logreg' and t in ('vegan','gluten','tree_nut'):
        w=m.coef_[0]; nm=np.array(fz.names())[keep]; o=np.argsort(w)
        print(' toward NOT safe:',list(nm[o[:12]])); print(' toward safe:',list(nm[o[-12:]]),flush=True)
os.makedirs('out',exist_ok=True)
np.savez_compressed(f'out/{model}_r{rnd}.npz',**{f'{t}_{k}':v for t in out for k,v in out[t].items()})
json.dump({'model':model,'round':rnd,'secs':time.time()-t0,'targets':logs},open(f'out/{model}_r{rnd}.json','w'),indent=1)
print('done',time.time()-t0)
