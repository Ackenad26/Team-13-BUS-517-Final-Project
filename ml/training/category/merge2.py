import pandas as pd, numpy as np, json
df=pd.read_parquet('data/scope.parquet')
d=df[(df.ingredients_text.fillna('').str.len()>=10)&(df.ingredients_tags.fillna('').str.len()>0)].reset_index(drop=True); del df
m=pd.read_parquet('data/model.parquet',columns=['code','label','brand_norm'])
f=pd.read_csv('out/filled_categories.csv.gz',dtype={'code':str})
assert (m.code.values==d.code.values).all(); d['label']=m.label.values
print('dups in original',d.code.duplicated().sum(), len(d))
f=f.drop_duplicates('code').set_index('code')
d['food_group']=d.label
d['food_group_source']=np.where(d.label.notna(),'original',None)
mi=d.label.isna()
d.loc[mi,'food_group']=d.loc[mi,'code'].map(f.predicted_food_group).fillna('unknown')
d.loc[mi,'food_group_source']=np.where(d.loc[mi,'food_group']=='unknown','unknown','model')
d.loc[mi,'food_group_confidence']=d.loc[mi,'code'].map(f.confidence)
d=d.drop(columns=['label'])
y=pd.read_parquet('data/yuka.parquet').set_index('code')
matched=d.code.isin(y.index)
# fallback: strip leading zeros
yz=y.copy(); yz.index=yz.index.str.lstrip('0'); yz=yz[~yz.index.duplicated()]
key=np.where(matched,d.code,d.code.str.lstrip('0'))
src=pd.DataFrame(index=d.index)
Y=y.reindex(d.code.where(matched).values); Y.index=d.index
Z=yz.reindex(pd.Series(key).where(~matched)); Z.index=d.index
Yc=Y.combine_first(Z)
matched2=matched|Z.yuka_proportional_score.notna()|Z['fat_100g'].notna()
print('matched exact',matched.sum(),'after zero-strip',(Yc.notna().any(axis=1)).sum())
d['yuka_score']=Yc.yuka_proportional_score.values
stats={'products':len(d),'matched_barcode':int(Yc.notna().any(axis=1).sum()),'with_yuka_score':int(d.yuka_score.notna().sum())}
NUT=['energy-kcal_100g','fat_100g','saturated-fat_100g','carbohydrates_100g','sugars_100g','fiber_100g','proteins_100g','salt_100g']
fills={}; diffs={}
for c in NUT:
    before=d[c].isna(); add=before&Yc[c].notna()
    both=d[c].notna()&Yc[c].notna(); diffs[c]=int((both&((d[c]-Yc[c]).abs()>1e-6)).sum())
    d.loc[add,c]=Yc.loc[add,c]; d[c+'_filled_from_yuka']=add
    fills[c]={'missing_before':int(before.sum()),'filled':int(add.sum()),'missing_after':int(d[c].isna().sum())}
for c in ['sodium_100g','energy-kj_100g']:
    d[c]=Yc[c].values
d['nutrients_filled_from_yuka']=d[[c+'_filled_from_yuka' for c in NUT]].sum(1)
d=d.drop(columns=[c+'_filled_from_yuka' for c in NUT])
stats['fills']=fills; stats['values_that_differ_kept_original']=diffs
stats['products_with_any_fill']=int((d.nutrients_filled_from_yuka>0).sum())
stats['yuka_by_source']=d.groupby('food_group_source').yuka_score.apply(lambda s: [int(len(s)),int(s.notna().sum())]).to_dict()
print(json.dumps(stats,indent=1))
print(d.yuka_score.describe())
d.to_csv('out/luckybite_merged.csv.gz',index=False)
d.to_parquet('out/luckybite_merged.parquet')
json.dump(stats,open('out/merge_stats.json','w'),indent=1)
print(list(d.columns))
