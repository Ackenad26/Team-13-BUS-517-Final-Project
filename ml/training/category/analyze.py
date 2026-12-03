import numpy as np, json, glob, sys
from sklearn.metrics import f1_score, log_loss
FP,FN=0.47,0.05
TARGET=0.97
def pick_cost(conf,ok):
    # cost if we answer for all rows with conf>=t: FP*wrong answered + FN*abstained
    o=np.argsort(-conf); c=conf[o]; wrong=np.cumsum(~ok[o]); n=len(o); k=np.arange(1,n+1)
    cost=FP*wrong+FN*(n-k); i=int(cost.argmin()); return float(c[i])
def pick_t(conf,ok,target):
    o=np.argsort(-conf); c=conf[o]; a=np.cumsum(ok[o])/np.arange(1,len(o)+1)
    good=np.where(a>=target)[0]
    if len(good)==0: return 1.0
    i=good.max(); return float(c[i])
res={}
for model in ['logreg','tree','rf','lgbm','mlp']:
    fs=sorted(glob.glob(f'out/{model}_r*.npz'))
    if not fs: continue
    R=[]
    for f in fs:
        z=np.load(f,allow_pickle=True); lg=json.load(open(f.replace('.npz','.json')))
        cv,pv=z['Pva'].max(1),z['Pva'].argmax(1); okv=(pv==z['yva'])
        t=pick_cost(cv,okv)                       # threshold from VALIDATION only
        P=z['Pte']; ct,pt=P.max(1),P.argmax(1); y=z['yte']; ok=(pt==y); acc_mask=ct>=t
        Pc=np.clip(P,1e-7,1); Pc/=Pc.sum(1,keepdims=True)
        R.append(dict(round=lg['round'],t=t,train_acc=lg['train_acc'],val_acc=lg['val_acc'],test_acc=float(ok.mean()),
            macro_f1=float(f1_score(y,pt,average='macro')),weighted_f1=float(f1_score(y,pt,average='weighted')),
            logloss=float(log_loss(y,Pc,labels=np.arange(P.shape[1]))),
            coverage=float(acc_mask.mean()),acc_answered=float(ok[acc_mask].mean()),err_rate_all=float((acc_mask&~ok).mean()),cost_per_1000=float(1000*(FP*(acc_mask&~ok).mean()+FN*(~acc_mask).mean())),cost_no_threshold=float(1000*FP*(~ok).mean()),
            secs=lg['secs'],params=lg.get('params')))
    res[model]=R
    k=['test_acc','macro_f1','logloss','t','coverage','acc_answered','cost_per_1000']
    print(model,len(R),{x:(round(np.mean([r[x] for r in R]),4),round(np.std([r[x] for r in R]),4)) for x in k})
json.dump(res,open('out/summary.json','w'),indent=1)
