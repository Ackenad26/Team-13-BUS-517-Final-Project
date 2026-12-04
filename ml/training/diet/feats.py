import sys, time, os, pickle; sys.path.insert(0,'src')
from common import *
rnd=int(sys.argv[1]); K=5
d,Y=load(); te_f=rnd; va_f=(rnd+1)%K
tr=(Y.fold!=te_f)&(Y.fold!=va_f); va=Y.fold==va_f; te=Y.fold==te_f
t0=time.time(); fz=Featurizer().fit(d[tr])     # vocab/idf from TRAIN fold only
os.makedirs('feat',exist_ok=True)
for k,m in (('tr',tr),('va',va),('te',te)):
    sp.save_npz(f'feat/r{rnd}_{k}.npz',fz.transform(d[m]),compressed=False)
H=hard_rules(d)
meta={'names':fz.names(),'keep':{t:fz.keep_cols(t) for t in T},'idx':{k:np.where(m)[0] for k,m in (('tr',tr),('va',va),('te',te))},
      'hard':{t:(a,b) for t,(a,b) in H.items()}}
pickle.dump(meta,open(f'feat/r{rnd}_meta.pkl','wb'))
print('round',rnd,'features',len(meta['names']),'secs',time.time()-t0,flush=True)
