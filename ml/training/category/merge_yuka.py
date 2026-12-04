import gzip, pandas as pd, numpy as np, json
NUT=['energy-kcal_100g','fat_100g','saturated-fat_100g','carbohydrates_100g','sugars_100g','fiber_100g','proteins_100g','salt_100g','sodium_100g','energy-kj_100g']
keep=['code','yuka_proportional_score']+NUT
rows=[]
with gzip.open('data/yuka.csv.gz','rt',encoding='utf-8',errors='replace',newline='') as f:
    h=f.readline().rstrip('\n').split('\t'); idx=[h.index(k) for k in keep]; H=len(h)
    for line in f:
        p=line.rstrip('\n').split('\t')
        if len(p)<H: p+=['']*(H-len(p))
        rows.append([p[i] for i in idx])
y=pd.DataFrame(rows,columns=keep); del rows
for c in keep[1:]: y[c]=pd.to_numeric(y[c],errors='coerce')
print('yuka rows',len(y),'with score',y.yuka_proportional_score.notna().sum(),'dup codes',y.code.duplicated().sum())
y=y.drop_duplicates('code')
y.to_parquet('data/yuka.parquet')
