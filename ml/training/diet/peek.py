import sys; sys.path.insert(0,'src')
from common import *
import json
z=np.load('out/logreg_r0.npz',allow_pickle=True); J=json.load(open('out/logreg_r0.json'))['targets']
d=pd.read_parquet('data/base.parquet',columns=['code','product_name','brands','ingredients_text','allergens','traces_tags']).set_index('code')
rs=np.random.RandomState(23)
for t in ['vegan','pescetarian','gluten','tree_nut','dairy','fish']:
    p=z[t+'_pte']; y=z[t+'_yte']; c=z[t+'_code_te']; dec=decide(p,J[t]['t_safe'],J[t]['t_notsafe'])
    groups={'FALSE SAFE':(dec==1)&(y==0),'FALSE NOT SAFE':(dec==0)&(y==1),'UNKNOWN':dec==-1,'CORRECT SAFE':(dec==1)&(y==1),'CORRECT NOT SAFE':(dec==0)&(y==0)}
    print('=====',t)
    for g,mk in groups.items():
        idx=np.where(mk)[0]; 
        for i in rs.choice(idx,min(4,len(idx)),replace=False):
            r=d.loc[c[i]]
            print(f"[{g}] p_safe={p[i]:.3f} true={'safe' if y[i] else 'NOT'} | {r.product_name[:50]} ({r.brands[:20]}) | ing: {r.ingredients_text[:230]!r} | allerg: {r.allergens[:60]} traces: {r.traces_tags[:60]}")
