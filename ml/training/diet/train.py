import sys, time, json, os, pickle, copy; sys.path.insert(0,'src')
from common import *
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import chi2, SelectKBest
from sklearn.metrics import log_loss
import warnings; warnings.filterwarnings('ignore')
model, rnd = sys.argv[1], int(sys.argv[2])
Y=pd.read_parquet('data/labels.parquet'); meta=pickle.load(open(f'feat/r{rnd}_meta.pkl','rb'))
X={k:sp.load_npz(f'feat/r{rnd}_{k}.npz').tocsr() for k in ('tr','va','te')}
t0=time.time(); out={}; logs={}
W_NOT=4.0   # extra training weight on "not safe" rows (wrongly safe is the costly mistake)
def fit_predict(Xtr,ytr,Xva,yva,Xte,t):
    """returns list of (params, pva, pte) candidates; val picks one"""
    wtr=np.where(ytr==0,W_NOT,1.0); C=[]
    if model=='logreg':
        for w in (1.0,W_NOT):
            m=LogisticRegression(C=4.0,solver='liblinear',max_iter=200).fit(Xtr,ytr,sample_weight=np.where(ytr==0,w,1.0))
            C.append(({'C':4.0,'w_not':w},m.predict_proba(Xva)[:,1],m.predict_proba(Xte)[:,1]))
        return C
    sel=SelectKBest(chi2,k=min(4000,Xtr.shape[1])).fit(Xtr,ytr)      # train fold only
    A,B,D=sel.transform(Xtr),sel.transform(Xva),sel.transform(Xte)
    if model=='tree':
        for depth,leaf in ((30,5),(80,2)):
            m=DecisionTreeClassifier(max_depth=depth,min_samples_leaf=leaf,random_state=0).fit(A,ytr,sample_weight=wtr)
            C.append(({'max_depth':depth,'min_samples_leaf':leaf,'w_not':W_NOT},m.predict_proba(B)[:,1],m.predict_proba(D)[:,1]))
    elif model=='rf':
        m=RandomForestClassifier(n_estimators=100,min_samples_leaf=2,max_samples=0.5,max_features='sqrt',n_jobs=2,random_state=0).fit(A,ytr,sample_weight=wtr)
        C.append(({'n_estimators':100,'max_samples':0.5,'w_not':W_NOT},m.predict_proba(B)[:,1],m.predict_proba(D)[:,1]))
    elif model=='lgbm':
        import lightgbm as lgb
        m=lgb.LGBMClassifier(n_estimators=600,learning_rate=0.1,num_leaves=63,min_child_samples=20,colsample_bytree=0.5,subsample=0.8,subsample_freq=1,reg_lambda=1.0,n_jobs=2,verbose=-1,random_state=0)
        m.fit(A.astype(np.float32),ytr,sample_weight=wtr,eval_set=[(B.astype(np.float32),yva)],callbacks=[lgb.early_stopping(30,verbose=False)])
        C.append(({'best_iteration':int(m.best_iteration_),'num_leaves':63,'lr':0.1,'w_not':W_NOT},m.predict_proba(B)[:,1],m.predict_proba(D)[:,1]))
    elif model=='mlp':
        from sklearn.neural_network import MLPClassifier
        m=MLPClassifier(hidden_layer_sizes=(128,),alpha=1e-4,batch_size=256,learning_rate_init=1e-3,random_state=0)
        # oversample "not safe" rows x W_NOT in each epoch (same effect as the weight used by the other models)
        idx0=np.where(ytr==0)[0]; idx1=np.where(ytr==1)[0]; best=None; bad=0
        for ep in range(6):
            rs=np.random.RandomState(ep); idx=rs.permutation(np.r_[idx1,np.tile(idx0,int(W_NOT))])
            for i in range(0,len(idx),20000): m.partial_fit(A[idx[i:i+20000]],ytr[idx[i:i+20000]],classes=[0,1])
            pv=m.predict_proba(B)[:,1]; ll=log_loss(yva,np.clip(pv,1e-6,1-1e-6)); print('  ep',ep,'val logloss',round(ll,4),flush=True)
            if best is None or ll<best[0]: best=(ll,ep,copy.deepcopy(m)); bad=0
            else:
                bad+=1
                if bad>=1: break
        m=best[2]; C.append(({'hidden':128,'epochs':best[1]+1,'w_not':W_NOT,'features':'top 4000 (chi2, train fold)'},m.predict_proba(B)[:,1],m.predict_proba(D)[:,1]))
    return C
for t in T:
    keep=meta['keep'][t]; yy={k:Y[t].values[meta['idx'][k]] for k in X}; kn={k:~np.isnan(v) for k,v in yy.items()}
    if t in ALLERGY:   # allergens: train/evaluate only on fully parsed products (unparsed ones only ever have a label when a keyword hit -> leak)
        kn={k:kn[k]&Y.parsed.values[meta['idx'][k]] for k in kn}
    Xt={k:X[k][kn[k]][:,keep] for k in X}; yt={k:yy[k][kn[k]].astype(int) for k in yy}
    hs,hn=meta['hard'].get(t,(None,None))
    def rules(p,k):
        if hs is None: return p
        p=p.copy(); p[hs[meta['idx'][k]][kn[k]]]=1.0; p[hn[meta['idx'][k]][kn[k]]]=0.0; return p
    best=None
    for prm,pva,pte in fit_predict(Xt['tr'],yt['tr'],Xt['va'],yt['va'],Xt['te'],t):
        pva,pte=rules(pva,'va'),rules(pte,'te')
        vc,ts,tn=tune(pva,yt['va'],t)          # thresholds + candidate choice on VALIDATION only
        if best is None or vc<best[0]: best=(vc,ts,tn,prm,pva,pte)
    vc,ts,tn,prm,pva,pte=best
    dte=decide(pte,ts,tn); cte=cost(yt['te'],dte,t); ans=dte!=-1
    r=dict(params=prm,t_safe=float(ts),t_notsafe=float(tn),val_cost_per_1000=1000*float(vc),test_cost_per_1000=1000*float(cte.mean()),
           test_acc=float(((pte>=.5)==yt['te']).mean()),answered=float(ans.mean()),acc_answered=float((dte[ans]==yt['te'][ans]).mean()),
           false_safe=int(((dte==1)&(yt['te']==0)).sum()),false_notsafe=int(((dte==0)&(yt['te']==1)).sum()),unknown=int((~ans).sum()),n_test=int(len(dte)))
    logs[t]=r; print(model,rnd,t,{k:(round(v,4) if isinstance(v,float) else v) for k,v in r.items()},flush=True)
    out[t]=dict(pva=pva,pte=pte,yva=yt['va'],yte=yt['te'],code_te=Y.code.values[meta['idx']['te']][kn['te']])
os.makedirs('out',exist_ok=True)
np.savez_compressed(f'out/{model}_r{rnd}.npz',**{f'{t}_{k}':v for t in out for k,v in out[t].items()})
json.dump({'model':model,'round':rnd,'secs':time.time()-t0,'targets':logs},open(f'out/{model}_r{rnd}.json','w'),indent=1)
print('done',model,rnd,time.time()-t0,flush=True)
