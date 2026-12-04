"""Cost-aware decision layer, per model & round. No peeking:
 - val fold split by brand into A/B; A fits an error-size model + residual shape; B tunes the 'unknown' cutoff.
 - test fold is touched once, at the end."""
import sys, json, glob; sys.path.insert(0,'src')
from common import *
import lightgbm as lgb
OVER,UNDER,BETTER,WORSE,UNK=0.01,0.003,0.74,0.56,0.15
def cost(q,y):
    dq=q-y; bq,by=bands(q),bands(y)
    return np.where(dq>0,OVER*dq,-UNDER*dq)+BETTER*np.maximum(bq-by,0)+WORSE*np.maximum(by-bq,0)
meta=pd.read_parquet('data/all.parquet',columns=['code','group','ingredients_text','product_name','food_group_source'])
meta['ing_len']=meta.ingredients_text.fillna('').str.len(); meta['name_len']=meta.product_name.fillna('').str.len()
meta['fgs']=meta.food_group_source.map({'original':0,'model':1,'unknown':2}).fillna(2)
meta=meta.drop_duplicates('code').set_index('code')[['group','ing_len','name_len','fgs']]
OFFS=np.arange(-15,6); QZ=np.linspace(0.01,0.99,49)
def feats(z,s,codes):
    m=meta.loc[codes]
    F=[z['p_'+s],z['miss_'+s],m.ing_len.values,m.name_len.values,m.fgs.values]
    if 'std_'+s in z: F.append(z['std_'+s])
    return np.column_stack(F).astype(np.float32)
def decide(p,shat,Z):
    """for each row choose q minimising expected cost under y ~ p + shat*Z; return q, expected cost"""
    best_q=np.zeros_like(p); best_c=np.full(len(p),np.inf)
    Y=np.clip(p[:,None]+shat[:,None]*Z[None,:],0,100).astype(np.float32)
    for o in OFFS:
        q=np.clip(np.round(p+o),0,100)
        c=cost(q[:,None],Y).mean(1)
        upd=c<best_c; best_c[upd]=c[upd]; best_q[upd]=q[upd]
    return best_q,best_c
def evaluate(q,ec,y,lam):
    ans=ec*lam<UNK
    c=np.where(ans,cost(q,y),UNK)
    return dict(cost_per_1000=float(1000*c.mean()),answered=float(ans.mean()),
        mae_answered=float(np.abs(q-y)[ans].mean()) if ans.any() else None,
        band_acc_answered=float((bands(q)==bands(y))[ans].mean()) if ans.any() else None,
        better_band_errors_per_1000=float(1000*((bands(q)>bands(y))&ans).mean()),
        worse_band_errors_per_1000=float(1000*((bands(q)<bands(y))&ans).mean()),
        answer_all_cost_per_1000=float(1000*cost(np.round(q),y).mean()))
def run(f):
    z=dict(np.load(f,allow_pickle=True))
    cva=np.concatenate([z['code_va'],z['code_va']])
    V={k:np.concatenate([z[k+'_va'],z[k+'_vam']]) for k in ('p','y','miss')}
    if 'std_va' in z: V['std']=np.concatenate([z['std_va'],z['std_vam']])
    Fv=np.vstack([feats(z,'va',z['code_va']),feats(z,'vam',z['code_va'])])
    g=meta.loc[cva,'group'].values; A=pd.util.hash_array(g.astype(object))%2==0; B=~A
    r=V['y']-V['p']
    em=lgb.LGBMRegressor(n_estimators=300,learning_rate=0.05,num_leaves=31,min_child_samples=100,verbose=-1,n_jobs=4)
    em.fit(Fv[A],np.abs(r[A]))
    sA=np.maximum(em.predict(Fv[A]),0.5); Z=np.quantile(r[A]/sA,QZ)
    sB=np.maximum(em.predict(Fv[B]),0.5); qB,ecB=decide(V['p'][B],sB,Z)
    lams=np.exp(np.linspace(np.log(0.3),np.log(3),40))
    vb=[evaluate(qB,ecB,V['y'][B],l)['cost_per_1000'] for l in lams]
    lam=float(lams[int(np.argmin(vb))])
    out={'lambda':lam,'val_cost_per_1000':float(min(vb))}
    for s in ('te','tem'):
        F=feats(z,s,z['code_te']); sh=np.maximum(em.predict(F),0.5)
        q,ec=decide(z['p_'+s],sh,Z); out[s]=evaluate(q,ec,z['y_'+s],lam)
        out[s]['raw_mae']=float(np.abs(z['p_'+s]-z['y_'+s]).mean())
    return out
if __name__=='__main__':
    import os
    res={}
    for f in sorted(glob.glob('out/*_r*.npz')):
        k=f.split('/')[-1][:-4]; cf=f'out/tuned_{k}.json'
        if os.path.exists(cf) and os.path.getmtime(cf)>os.path.getmtime(f): res[k]=json.load(open(cf)); continue
        res[k]=run(f); json.dump(res[k],open(cf,'w'))
        print(k,'lam %.2f'%res[k]['lambda'],{s:{m:round(v,3) for m,v in res[k][s].items() if v is not None} for s in ('te','tem')},flush=True)
    json.dump(res,open('out/tuned.json','w'),indent=1)
