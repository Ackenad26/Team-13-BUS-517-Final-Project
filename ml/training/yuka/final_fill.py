"""Train chosen model on ALL scored products, predict unscored ones, apply cost-aware 'unknown' gate.
Gate (error-size model + residual shape) is fit on pooled validation-fold predictions from the 5 rounds;
lambda = median of the per-round tuned values."""
import sys, json, glob, time, copy; sys.path.insert(0,'src')
from common import *
import tune
import lightgbm as lgb
model=sys.argv[1]
logs=[json.load(open(f)) for f in sorted(glob.glob(f'out/{model}_r?.json'))]
lam=float(np.median([json.load(open(f))['lambda'] for f in sorted(glob.glob(f'out/tuned_{model}_r?.json'))]))
# --- gate from pooled validation predictions
F=[];R=[];P=[]
for f in sorted(glob.glob(f'out/{model}_r?.npz')):
    z=dict(np.load(f,allow_pickle=True))
    for s in ('va','vam'):
        F.append(tune.feats(z,s,z['code_va'])); R.append(z['y_'+s]-z['p_'+s])
F=np.vstack(F); R=np.concatenate(R)
em=lgb.LGBMRegressor(n_estimators=300,learning_rate=0.05,num_leaves=31,min_child_samples=100,verbose=-1,n_jobs=4).fit(F,np.abs(R))
Z=np.quantile(R/np.maximum(em.predict(F),0.5),tune.QZ)
# --- final model
d=load(); kn=d[d.yuka_score.notna()].reset_index(drop=True); un=d[d.yuka_score.isna()].reset_index(drop=True)
pats=miss_patterns(un); rng=np.random.default_rng(99); kn['masked']=0.0
tr=pd.concat([kn,apply_mask(kn.sample(frac=0.25,random_state=99),pats,rng)],ignore_index=True)
y=tr.yuka_score.values.astype(np.float32)
fz=Featurizer().fit(tr); t0=time.time()
if model=='mlp':
    from sklearn.neural_network import MLPRegressor
    ep=int(np.median([l['params']['best_epoch'] for l in logs]))
    Xtr=fz.linear(tr); Xun=fz.linear(un)
    m=MLPRegressor(hidden_layer_sizes=(256,),alpha=1e-4,batch_size=256,learning_rate_init=1e-3,random_state=0)
    for e in range(ep):
        idx=np.random.RandomState(e).permutation(Xtr.shape[0])
        for i in range(0,len(idx),20000): m.partial_fit(Xtr[idx[i:i+20000]],y[idx[i:i+20000]]/100)
        print('epoch',e,time.time()-t0,flush=True)
    p=np.clip(100*m.predict(Xun),0,100)
elif model=='lgbm':
    from sklearn.feature_selection import f_regression, SelectKBest
    T=fz.text(tr); sel=SelectKBest(f_regression,k=1000).fit(T,y)
    it=int(np.median([l['params']['best_iteration'] for l in logs]))
    m=lgb.LGBMRegressor(n_estimators=it,learning_rate=0.25,num_leaves=63,max_bin=63,min_child_samples=20,colsample_bytree=0.3,subsample=0.8,subsample_freq=1,reg_lambda=1.0,n_jobs=4,verbose=-1,random_state=0)
    m.fit(fz.tree(tr,sel,T),y); p=np.clip(m.predict(fz.tree(un,sel)),0,100)
p=p.astype(np.float32)
np.save('out/final_p_un.npy',p)   # keep raw predictions so the gate can be re-run without retraining
miss=un[MASKCOLS].isna().sum(axis=1).values
zz={'p_un':p,'miss_un':miss}
Fu=tune.feats(zz,'un',un.code.values); sh=np.maximum(em.predict(Fu),0.5)
q,ec=tune.decide(p,sh,Z); ans=ec*lam<tune.UNK
out=un[['code','product_name','brands','food_group']].copy()
out['predicted_yuka_score']=np.where(ans,q.astype(int).astype(str),'unknown')
out['model_raw_estimate']=p.round(1); out['expected_error_points']=sh.round(1)
out['expected_cost_if_answered']=ec.round(4); out['nutrients_missing']=miss
out.to_csv('out/filled_yuka_scores.csv.gz',index=False)
info={'model':model,'lambda':lam,'unscored':len(un),'filled':int(ans.sum()),'unknown':int((~ans).sum()),
      'filled_by_nutrients_missing':out.assign(a=ans).groupby('nutrients_missing').a.agg(['size','mean']).round(3).to_dict(),
      'band_share_filled':pd.Series(bands(q[ans])).value_counts(normalize=True).sort_index().round(3).to_dict(),'secs':time.time()-t0}
json.dump(info,open('out/fill_info.json','w'),indent=1); print(info)
full=pd.concat([kn[['code','product_name','brands','food_group','yuka_score']].assign(yuka_source='original'),
    out.assign(yuka_score=pd.to_numeric(out.predicted_yuka_score,errors='coerce'),
               yuka_source=np.where(ans,'model','unknown'))[['code','product_name','brands','food_group','yuka_score','yuka_source']]])
full.to_csv('out/all_products_yuka.csv.gz',index=False)
