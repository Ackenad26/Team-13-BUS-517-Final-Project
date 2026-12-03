import pandas as pd, numpy as np, re, unicodedata
df=pd.read_csv('/mnt/project-files/ml-category/luckybite_merged.csv.gz',low_memory=False,dtype={'code':str})
SUF=r'\b(inc|incorporated|llc|ltd|limited|co|corp|corporation|company|plc|gmbh|sa|the|brand|brands|foods?)\b'
def norm(b):
    if not isinstance(b,str) or not b.strip(): return ''
    b=b.split(',')[0]
    b=unicodedata.normalize('NFKD',b).encode('ascii','ignore').decode().lower()
    b=re.sub(r'^[a-z]{2}:','',b.strip()); b=b.replace('&',' and ')
    b=re.sub(r"[^a-z0-9 ]",' ',b); b=re.sub(SUF,' ',b); return re.sub(r'\s+','',b)
df['brand_norm']=[norm(x) for x in df.brands.fillna('')]
df['group']=np.where(df.brand_norm!='','b:'+df.brand_norm,'c:'+df.code)
df.to_parquet('data/all.parquet')
k=df.yuka_score.notna()
for c in ['nutriscore_score','nova_group','food_group','labels_tags','energy-kcal_100g','sugars_100g']:
    print(c, 'known%.3f'%df.loc[k,c].notna().mean(), 'missing%.3f'%df.loc[~k,c].notna().mean())
print('organic',df.labels_tags.fillna('').str.contains('organic').mean())
print(df[['yuka_score','nutriscore_score']].corr())
print(df.ingredients_text.fillna('').str.contains(r'\be\d{3}',case=False).mean())
