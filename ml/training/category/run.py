import sys, time, json, os; sys.path.insert(0,'src')
from common import *
from sklearn.feature_selection import chi2, SelectKBest
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb, xgboost as xgb
model, rnd = sys.argv[1], int(sys.argv[2]); K=5
d=load(); kn=d[d.label.notna()].reset_index(drop=True); del d
kn=kn.merge(pd.read_parquet('data/folds.parquet'),on='code')
te_f=rnd; va_f=(rnd+1)%K
tr=kn[(kn.fold!=te_f)&(kn.fold!=va_f)]; va=kn[kn.fold==va_f]; te=kn[kn.fold==te_f]
le=LabelEncoder().fit(kn.label)  # class list only, no statistics
ytr,yva,yte=[le.transform(x.label) for x in (tr,va,te)]
t0=time.time()
fz=Featurizer().fit(tr)          # vocab/idf/scaling from TRAIN fold only
Ttr,Tva,Tte=fz.text(tr),fz.text(va),fz.text(te)
log={'model':model,'round':rnd,'n_train':len(tr),'n_val':len(va),'n_test':len(te)}
def tree_X(sel):
    f=lambda T,x: sp.hstack([sel.transform(T),sp.csr_matrix(np.nan_to_num(fz.nut_raw(x),nan=-1))]).tocsr()
    return f(Ttr,tr),f(Tva,va),f(Tte,te)
if model=='mlp':
    from sklearn.neural_network import MLPClassifier
    import copy
    Xtr,Xva,Xte=[sp.hstack([T,sp.csr_matrix(fz.nut_scaled(x))]).tocsr() for T,x in ((Ttr,tr),(Tva,va),(Tte,te))]
    m=MLPClassifier(hidden_layer_sizes=(256,),alpha=1e-4,batch_size=256,learning_rate_init=1e-3,random_state=0)
    classes=np.arange(len(le.classes_)); best=None; bad=0
    for ep in range(15):
        idx=np.random.RandomState(ep).permutation(Xtr.shape[0])
        for i in range(0,len(idx),20000): m.partial_fit(Xtr[idx[i:i+20000]],ytr[idx[i:i+20000]],classes=classes)
        acc=(m.predict(Xva)==yva).mean(); print('epoch',ep,'val acc',acc,flush=True)
        if best is None or acc>best[0]: best=(acc,ep,copy.deepcopy(m)); bad=0
        else:
            bad+=1
            if bad>=2: break
    m=best[2]; log['params']={'hidden':256,'best_epoch':best[1]+1}
elif model=='logreg':
    Xtr,Xva,Xte=[sp.hstack([T,sp.csr_matrix(fz.nut_scaled(x))]).tocsr() for T,x in ((Ttr,tr),(Tva,va),(Tte,te))]
    best=None
    for C in [2.0,8.0]:
        m=LogisticRegression(C=C,max_iter=300,solver='saga',tol=1e-3).fit(Xtr,ytr)
        acc=(m.predict(Xva)==yva).mean(); print('C',C,'val acc',acc,flush=True)
        if best is None or acc>best[0]: best=(acc,C,m)
    m=best[2]; log['params']={'C':best[1]}
else:
    sel=SelectKBest(chi2,k=8000 if model!='lgbm' else 3000).fit(Ttr,ytr)   # feature selection on TRAIN only
    Xtr,Xva,Xte=tree_X(sel)
    if model=='tree':
        best=None
        for depth,leaf in [(40,5),(80,2),(None,10)]:
            m=DecisionTreeClassifier(max_depth=depth,min_samples_leaf=leaf,random_state=0).fit(Xtr,ytr)
            acc=(m.predict(Xva)==yva).mean(); print(depth,leaf,'val acc',acc,flush=True)
            if best is None or acc>best[0]: best=(acc,(depth,leaf),m)
        m=best[2]; log['params']={'max_depth':best[1][0],'min_samples_leaf':best[1][1]}
    elif model=='rf':
        m=RandomForestClassifier(n_estimators=100,max_features='sqrt',min_samples_leaf=1,n_jobs=4,random_state=0).fit(Xtr,ytr)
        log['params']={'n_estimators':100,'max_features':'sqrt'}
    elif model=='lgbm':
        m=lgb.LGBMClassifier(objective='multiclass',n_estimators=150,learning_rate=0.3,num_leaves=31,max_bin=31,min_child_samples=20,min_child_weight=1.0,reg_lambda=1.0,colsample_bytree=0.3,subsample=0.8,subsample_freq=1,n_jobs=2,verbose=-1,random_state=0)
        m.fit(Xtr.astype(np.float32),ytr,eval_set=[(Xva.astype(np.float32),yva)],callbacks=[lgb.early_stopping(30,verbose=False),lgb.log_evaluation(25)])
        log['params']={'best_iteration':int(m.best_iteration_),'learning_rate':0.3,'num_leaves':31,'max_rounds':150}
    elif model=='xgb':
        m=xgb.XGBClassifier(objective='multi:softprob',n_estimators=2000,learning_rate=0.2,max_depth=8,subsample=0.8,colsample_bytree=0.3,tree_method='hist',n_jobs=4,early_stopping_rounds=30,eval_metric='mlogloss',random_state=0)
        m.fit(Xtr,ytr,eval_set=[(Xva,yva)],verbose=25)
        log['params']={'best_iteration':int(m.best_iteration),'learning_rate':0.2,'max_depth':8}
Pva=m.predict_proba(Xva).astype(np.float32); Pte=m.predict_proba(Xte).astype(np.float32)
Ptr_acc=float((m.predict(Xtr[:30000])==ytr[:30000]).mean())
log.update(train_acc=Ptr_acc,val_acc=float((Pva.argmax(1)==yva).mean()),test_acc=float((Pte.argmax(1)==yte).mean()),secs=time.time()-t0)
print(log,flush=True)
os.makedirs('out',exist_ok=True)
np.savez_compressed(f'out/{model}_r{rnd}.npz',Pva=Pva,Pte=Pte,yva=yva,yte=yte,code_va=va.code.values,code_te=te.code.values)
json.dump(log,open(f'out/{model}_r{rnd}.json','w'))
