import sys, json, time; sys.path.insert(0,'src')
from common import *
from sklearn.preprocessing import LabelEncoder
model=sys.argv[1]
S=json.load(open('out/summary.json'))[model]
t=float(np.median([r['t'] for r in S]))
d=load(); kn=d[d.label.notna()].reset_index(drop=True); un=d[d.label.isna()].reset_index(drop=True); del d
le=LabelEncoder().fit(kn.label); y=le.transform(kn.label)
fz=Featurizer().fit(kn)
X=lambda x: sp.hstack([fz.text(x),sp.csr_matrix(fz.nut_scaled(x))]).tocsr()
Xk,Xu=X(kn),X(un)
t0=time.time()
if model=='mlp':
    from sklearn.neural_network import MLPClassifier
    ep=int(np.median([r['params']['best_epoch'] for r in S]))
    m=MLPClassifier(hidden_layer_sizes=(256,),alpha=1e-4,batch_size=256,learning_rate_init=1e-3,random_state=0)
    for e in range(ep):
        idx=np.random.RandomState(e).permutation(Xk.shape[0])
        for i in range(0,len(idx),20000): m.partial_fit(Xk[idx[i:i+20000]],y[idx[i:i+20000]],classes=np.arange(len(le.classes_)))
        print('epoch',e,flush=True)
elif model=='logreg':
    from sklearn.linear_model import LogisticRegression
    m=LogisticRegression(C=2.0,max_iter=300,solver='saga',tol=1e-3).fit(Xk,y)
P=m.predict_proba(Xu); conf=P.max(1); pred=le.inverse_transform(P.argmax(1))
top2=le.inverse_transform(np.argsort(-P,1)[:,1])
out=un[['code','product_name','brands','categories_tags']].copy()
out['predicted_food_group']=np.where(conf>=t,pred,'unknown')
out['model_top_guess']=pred; out['confidence']=conf.round(4); out['second_guess']=top2
out.to_csv('out/filled_categories.csv.gz',index=False)
full=pd.concat([kn[['code','product_name','brands','label']].assign(source='original'),
  out[['code','product_name','brands']].assign(label=out.predicted_food_group.values,source=np.where(conf>=t,'model','unknown'))])
full.rename(columns={'label':'food_group'}).to_csv('out/all_products_food_group.csv.gz',index=False)
info={'model':model,'threshold':t,'n_missing':len(un),'n_filled':int((conf>=t).sum()),'n_unknown':int((conf<t).sum()),'secs':time.time()-t0,
 'filled_by_group':out.predicted_food_group.value_counts().to_dict()}
json.dump(info,open('out/fill_info.json','w'),indent=1); print({k:v for k,v in info.items() if k!='filled_by_group'})
