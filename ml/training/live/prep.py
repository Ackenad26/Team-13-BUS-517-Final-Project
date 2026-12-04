import pandas as pd, numpy as np, re, unicodedata
d=pd.read_csv('/mnt/project-files/ml-category/luckybite_merged.csv.gz',low_memory=False,dtype={'code':str})
d=d.drop_duplicates('code').reset_index(drop=True)
SUF=r'\b(inc|incorporated|llc|ltd|limited|co|corp|corporation|company|plc|gmbh|sa|the|brand|brands|foods?)\b'
def norm(b):
    if not isinstance(b,str) or not b.strip(): return ''
    b=b.split(',')[0]; b=unicodedata.normalize('NFKD',b).encode('ascii','ignore').decode().lower()
    b=re.sub(r'^[a-z]{2}:','',b.strip()).replace('&',' and ')
    b=re.sub(r"[^a-z0-9 ]",' ',b); b=re.sub(SUF,' ',b); return re.sub(r'\s+','',b)
d['brand_norm']=[norm(x) for x in d.brands.fillna('')]
d['group']=np.where(d.brand_norm!='','b:'+d.brand_norm,'c:'+d.code)
# food group label = original OFF group only (same as category model)
d['fg_label']=np.where(d.food_group_source=='original',d.food_group,None)
f=pd.read_csv('/mnt/project-files/ml-diet/diet_flags_all_products.csv.gz',dtype=str)
T=['vegan','vegetarian','pescetarian','dairy','gluten','soy','egg','tree_nut','peanut','sesame','fish','shellfish']
for t in T:
    lab=f[t].where(f[t+'_source'].isin(['label','matched']))
    f['y_'+t]=lab.map({'safe':1.0,'not safe':0.0})
d=d.merge(f[['code']+['y_'+t for t in T]],on='code',how='left')
keep=['code','product_name','generic_name','brands','group','ingredients_text','fg_label','yuka_score','labels_tags',
 'energy-kcal_100g','fat_100g','saturated-fat_100g','carbohydrates_100g','sugars_100g','fiber_100g','proteins_100g','salt_100g']+['y_'+t for t in T]
d[keep].to_parquet('all.parquet')
print(len(d), d.fg_label.notna().sum(), d.yuka_score.notna().sum(), {t:int(d['y_'+t].notna().sum()) for t in T})
