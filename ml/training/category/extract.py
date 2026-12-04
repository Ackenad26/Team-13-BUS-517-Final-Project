import gzip, sys, pandas as pd
src, out = sys.argv[1], sys.argv[2]
keep = ["code","product_name","generic_name","brands","brands_tags","categories","categories_tags","categories_en","main_category","main_category_en","pnns_groups_1","pnns_groups_2",
 "food_groups_tags","labels_tags","countries_tags","ingredients_text","ingredients_tags","ingredients_analysis_tags","allergens","traces_tags","quantity",
 "nutriscore_score","nutriscore_grade","nova_group","energy-kcal_100g","fat_100g","saturated-fat_100g","carbohydrates_100g",
 "sugars_100g","fiber_100g","proteins_100g","salt_100g"]
markets=('en:united-states','en:united-kingdom','en:canada','en:australia','en:ireland','en:new-zealand')
rows=[]; n=0
with gzip.open(src,'rt',encoding='utf-8',errors='replace',newline='') as f:
    header=f.readline().rstrip('\n').split('\t'); idx=[header.index(k) for k in keep]; H=len(header)
    ci=header.index('countries_tags')
    for line in f:
        n+=1
        p=line.rstrip('\n').split('\t')
        if len(p)<H: p+=['']*(H-len(p))
        if not any(m in p[ci] for m in markets): continue
        rows.append([p[i] for i in idx])
print("rows",n,"kept",len(rows))
df=pd.DataFrame(rows,columns=keep); del rows
for c in keep[21:]: df[c]=pd.to_numeric(df[c],errors='coerce')
df.to_parquet(out)
