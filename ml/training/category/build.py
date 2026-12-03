import pandas as pd, numpy as np, re, unicodedata, json
df=pd.read_parquet('data/scope.parquet')
d=df[(df.ingredients_text.fillna('').str.len()>=10)&(df.ingredients_tags.fillna('').str.len()>0)].copy(); del df
print('scope',len(d))
g=d.pnns_groups_2.fillna('').str.strip()
merge={'Baby milks':'Baby foods','Fruit nectars':'Fruit juices','Offals':'Meat'}
g=g.replace(merge)
d['label']=g.where(~g.isin(['','unknown']),None)
# brand normalisation
SUF=r'\b(inc|incorporated|llc|ltd|limited|co|corp|corporation|company|plc|gmbh|sa|the|brand|brands|foods?)\b'
def norm(b):
    if not isinstance(b,str) or not b.strip(): return ''
    b=b.split(',')[0]
    b=unicodedata.normalize('NFKD',b).encode('ascii','ignore').decode().lower()
    b=re.sub(r'^[a-z]{2}:','',b.strip())
    b=b.replace('&',' and ')
    b=re.sub(r"[^a-z0-9 ]",' ',b); b=re.sub(SUF,' ',b); b=re.sub(r'\s+','',b)
    return b
raw=d.brands.fillna('')
d['brand_norm']=[norm(x) for x in raw]
print('raw brands',raw.str.split(',').str[0].str.strip().str.lower().replace('',np.nan).nunique(),'normalised',d.brand_norm.replace('',np.nan).nunique())
print('no brand',(d.brand_norm=='').mean())
d['group']=np.where(d.brand_norm!='', 'b:'+d.brand_norm, 'c:'+d.code)
cols=['code','product_name','generic_name','brands','brand_norm','group','ingredients_text','label','categories_tags','energy-kcal_100g','fat_100g','saturated-fat_100g','carbohydrates_100g','sugars_100g','fiber_100g','proteins_100g','salt_100g']
d[cols].reset_index(drop=True).to_parquet('data/model.parquet')
k=d.label.notna(); print('known',k.sum(),k.mean(),'missing',(~k).sum())
print('cat tags present but no group',((~k)&(d.categories_tags.fillna('').str.len()>0)&(d.categories_tags!='en:null')).sum())
print(d.label.value_counts().to_string())
