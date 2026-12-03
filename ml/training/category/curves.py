import numpy as np, glob, json
from sklearn.preprocessing import LabelEncoder
import pandas as pd
names={'logreg':'Logistic Regression','tree':'Decision Tree','rf':'Random Forest','lgbm':'LightGBM','mlp':'Neural network'}
rows=[]; S=json.load(open('out/summary.json'))
for m in names:
    fs=sorted(glob.glob(f'out/{m}_r*.npz'))
    if not fs: continue
    c=[];o=[]
    for f in fs:
        z=np.load(f,allow_pickle=True); P=z['Pte']; c.append(P.max(1)); o.append(P.argmax(1)==z['yte'])
    c=np.concatenate(c); o=np.concatenate(o); idx=np.argsort(-c); oc=np.cumsum(o[idx]); n=len(c)
    for cov in range(10,101,5):
        k=int(n*cov/100); rows.append(dict(model=names[m],coverage=cov,accuracy=round(100*oc[k-1]/k,2)))
    op=dict(model=names[m],cov=round(100*np.mean([r['coverage'] for r in S[m]]),1),acc=round(100*np.mean([r['acc_answered'] for r in S[m]]),1))
    print(op)
json.dump(rows,open('out/curves.json','w'))
print(len(rows))
# per-class for mlp
le=LabelEncoder().fit(pd.read_parquet('data/model.parquet',columns=['label']).label.dropna())
y=[];p=[];c=[]
for f in sorted(glob.glob('out/mlp_r*.npz')):
    z=np.load(f,allow_pickle=True); y.append(z['yte']); p.append(z['Pte'].argmax(1)); c.append(z['Pte'].max(1))
y=np.concatenate(y);p=np.concatenate(p);c=np.concatenate(c)
t=np.median([r['t'] for r in S['mlp']])
from sklearn.metrics import precision_recall_fscore_support
pr,rc,f1,sup=precision_recall_fscore_support(y,p)
df=pd.DataFrame({'group':le.classes_,'n':sup,'precision':pr,'recall':rc,'f1':f1})
ans=c>=t
df['coverage']=[ans[y==i].mean() for i in range(len(le.classes_))]
df['acc_answered']=[ (p[(y==i)&ans]==i).mean() for i in range(len(le.classes_))]
print(df.sort_values('f1').round(3).to_string())
cm=pd.crosstab(le.classes_[y],le.classes_[p])
pairs=[(a,b,cm.loc[a,b]) for a in cm.index for b in cm.columns if a!=b]
print(sorted(pairs,key=lambda x:-x[2])[:10])
df.to_csv('out/mlp_per_class.csv',index=False)
