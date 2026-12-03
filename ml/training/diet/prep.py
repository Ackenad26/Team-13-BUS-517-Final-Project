import pandas as pd, numpy as np, re
from sklearn.model_selection import StratifiedGroupKFold
cols=['code','product_name','generic_name','brands','labels_tags','ingredients_text','ingredients_tags','ingredients_analysis_tags','allergens','traces_tags']
d=pd.read_csv('/mnt/project-files/ml-category/luckybite_merged.csv.gz',usecols=cols,dtype=str)
for c in cols: d[c]=d[c].fillna('')
low=lambda s: s.str.lower()
tags=d.ingredients_tags.str.lower(); ia=d.ingredients_analysis_tags.str.lower()
al=(d.allergens+','+d.traces_tags).str.lower()
# raw text incl. "may contain" (traces count as NOT safe for allergies); remove plant milks for dairy
txt=d.ingredients_text.str.lower().str.replace(r'(nutrition facts|supplement facts|daily value|smartlabel|% dv|per serving).*$',' ',regex=True)
def tagmatch(inc,exc):
    I=re.compile(inc); E=re.compile(exc) if exc else None
    out=np.zeros(len(d),bool)
    for i,row in enumerate(tags.values):
        for t in row.split(','):
            t=t.split(':',1)[-1].strip().replace(' ','-')
            if I.search(t) and not (E and E.search(t)): out[i]=True; break
    return out
def txtmatch(inc,exc=None):
    I=re.compile(inc); E=re.compile(exc) if exc else None
    return np.array([bool(I.search(E.sub(' ',s) if E else s)) for s in txt.values])
altok=[set(t.strip() for t in re.split(r'[,\s]+',s) if t.strip()) for s in al.values]
def alm(*keys): return np.array([any(k in S for k in keys) for S in altok])
R={}
plant=r'(coconut|cocoa|cacao|shea|almond|peanut|cashew|soy|soya|soybean|oat|rice|nut|seed|sunflower|hazelnut|pistachio|macadamia|walnut|pecan|quinoa|tiger ?nut|banana|potato|plant[- ]based|non[- ]dairy|dairy[- ]free|vegan|pea|hemp|flax|pumpkin|sesame|apple|mango|artificial|vegetable)\s*(milk|butter|cream|cheese|yog[h]?urt|creamer|drink)s?(?!\s*\(\s*milk)|dairy[- ]free|milk[- ]free|non[- ]dairy'
R['dairy']=tagmatch(r'milk|whey|cream|butter|cheese|casein|lactose|yog[h]?urt|ghee|curd|kefir|dairy|lactalbumin|lactoglobulin',
 r'coconut|cocoa|cacao|shea|almond|peanut|cashew|soy|(?:^|-)oat|rice|(?:^|-)nut|seed|non-dairy|non-dairy-ice-cream|dairy-free|sunflower|artificial|hazelnut|mango|apple|pistachio|tartar|plant|vegan|pea-|hemp|flax|lactose-free|lactic|lactate|milk-thistle|butterfly|buttercup|pumpkin|sesame|tahini|kokum|illipe|sal-|nutmeg|butternut|cream-of|creamer-non|quinoa|macadamia|walnut|pecan|tiger-?nut|banana|potato|vegetable-cream|vegetable-milk')|txtmatch(r'\b(milk|whey|cream|butter|cheese|casein|caseinate|lactose|yog[h]?urt|ghee|curds?|kefir|buttermilk|milkfat)\b',plant)|alm('en:milk')
R['gluten']=tagmatch(r'wheat|semolina|durum|barley|rye|spelt|malt|couscous|bulgur|farro|kamut|triticale|seitan|gluten|einkorn|emmer|freekeh',r'buckwheat|malt[oi]?-?dextrine?|maltose|maltitol|maltol|isomalt|gluten-substitute|gluten-free|corn-gluten|rice-gluten|ryegrass|without-gluten')|txtmatch(r'\b(wheat|semolina|durum|barley|rye|spelt|malt|malted|couscous|bulgur|farro|kamut|triticale|seitan|gluten)\b',r'buck\s*wheat|gluten[- ]free|free ?from gluten|malt[oi]? ?-?dextrine?|gluten substitute|(no|without|free from|free of) gluten|malto(dextrin|se)|rice malt')|alm('en:gluten')
R['soy']=tagmatch(r'(?:^|-)soy|soya|tofu|edamame|miso|tempeh|tamari|shoyu',r'soy-free|without-soy')|txtmatch(r'\b(soy|soya|soybeans?|tofu|edamame|miso|tempeh|tamari|shoyu)\b',r'soy[- ]free')|alm('en:soybeans','en:soy')
R['egg']=tagmatch(r'(?:^|-)eggs?(?:-|$)|albumen|ovalbumin|egg-white|egg-yolk|mayonnaise|meringue|lysozyme',r'eggplant|egg-free|egg-replacer|no-egg')|txtmatch(r'\b(eggs?|egg whites?|egg yolks?|albumen|ovalbumin|mayonnaise|meringue)\b',r'egg[- ]?free|eggplant')|alm('en:eggs')
R['tree_nut']=tagmatch(r'almond|cashew|hazelnut|filbert|walnut|pecan|pistachio|macadamia|brazil-nut|pine-nut|praline|marzipan|(?:^|-)nuts?(?:-|$)|chestnut',r'nutmeg|coconut|butternut|doughnut|donut|nutrition|nutritional|peanut|water-chestnut|nut-free|ground-nut|groundnut')|txtmatch(r'\b(almonds?|cashews?|hazelnuts?|filberts?|walnuts?|pecans?|pistachios?|macadamias?|brazil nuts?|pine nuts?|praline|marzipan|tree nuts?|chestnuts?|nuts)\b',r'(pea|ground|coco|dough|water ?chest)nuts?|nut[- ]free|free (of|from) [^.]*nuts')|alm('en:nuts')
R['peanut']=tagmatch(r'peanut|groundnut|arachis',r'peanut-free')|txtmatch(r'\b(peanuts?|groundnuts?|arachis)\b',r'peanut[- ]free|free (of|from) [^.]*peanuts?')|alm('en:peanuts')
R['sesame']=tagmatch(r'sesame|tahini|gomasio',None)|txtmatch(r'\b(sesame|tahini|gomasio)\b',r'sesame[- ]free')|alm('en:sesame','en:sesame-seeds')
fishre=r'fish|caviar|(?:^|-)roe(?:-|$)|(?:^|-)eel(?:-|$)|snapper|(?:^|-)sole(?:-|$)|plaice|(?:^|-)carp(?:-|$)|(?:^|-)pike(?:-|$)|(?:^|-)perch(?:-|$)|anchov|tuna|salmon|(?:^|-)cod(?:-|$)|sardine|mackerel|trout|tilapia|pollock|haddock|herring|halibut|bonito|catfish|swordfish|surimi|(?:^|-)hake'
FISHRE=fishre
R['fish']=tagmatch(fishre,r'goldfish|fish-shaped|starfish|shellfish|fish-free|fishless|fish-sauce-free|catfish-free')|txtmatch(r'\b(fish|whitefish|caviar|roe|eel|snapper|plaice|anchov(y|ies)|tuna|salmon|cod|sardines?|mackerel|trout|tilapia|pollock|haddock|herring|halibut|bonito|catfish|swordfish|surimi|hake)\b',r'shell ?fish|fish[- ]free')|alm('en:fish')
SHRE=shre=r'shrimp|prawn|(?:^|-)crab|lobster|crayfish|crawfish|shellfish|crustacean|oyster|mussel|(?:^|-)clams?(?:-|$)|scallop|squid|octopus|calamari|krill'
R['shellfish']=tagmatch(shre,r'oyster-mushroom|oyster-sauce-flavo|crab-apple|imitation')|txtmatch(r'\b(shrimps?|prawns?|crabs?|lobsters?|crayfish|crawfish|shellfish|crustaceans?|oysters?|mussels?|clams?|scallops?|squid|octopus|calamari|krill)\b',r'oyster mushrooms?|crab ?apples?')|alm('en:crustaceans','en:molluscs')
parsed=~ia.str.contains('en:vegan-status-unknown').values
Y=pd.DataFrame({'code':d.code})
for k,v in R.items():
    y=np.where(v,0.0,np.where(parsed,1.0,np.nan)); Y[k]=y
vg=np.where(ia.str.contains('en:non-vegan'),0.0,np.where(ia.str.contains(r'en:vegan(?:,|$)'),1.0,np.nan))
vt=np.where(ia.str.contains('en:non-vegetarian'),0.0,np.where(ia.str.contains(r'en:vegetarian(?:,|$)')|(vg==1),1.0,np.nan))
meat=tagmatch(r'beef|pork|chicken|turkey|(?:^|-)ham(?:-|$)|bacon|lamb|mutton|veal|gelatin|lard|tallow|(?:^|-)meats?(?:-|$)|sausage|pepperoni|salami|(?:^|-)duck|goose|venison|bison|chorizo|prosciutto|broth-beef|bone-broth|collagen',r'meat-free|meatless|plant-based|coconut-meat|beefsteak-tomato|vegan|vegetarian|flavou?r|seasoning|aroma|simulated|artifi')
meat=meat|txtmatch(r'\b(beef|pork|chicken|turkey|ham|bacon|lamb|mutton|veal|gelatine?|lard|tallow|meats?|sausages?|pepperoni|salami|duck|goose|venison|bison|chorizo|prosciutto|collagen|liver)\b',r'(meat|chicken|beef|pork|turkey|bacon|ham|brisket|sausage)( \w+){0,2}[- ]?(free|less|substitute|alternative|style|flavou?r(ed|ing|s)?|seasoning|aroma)|(artifi?c?ial|simulated|imitation)[- ](\w+ ){0,2}(chicken|beef|pork|bacon|meat)|(plant|soy|vegan|vegetarian|meatless|imitation)[- ](based )?(chicken|beef|meat|sausages?|bacon|ham)|coconut meat|beefsteak tomato|butter ?nut|nut liver')
honey=tagmatch(r'(?:^|-)honey',r'honeydew|honeycomb-flavou|honey-flavou')|txtmatch(r'\bhoney\b',r'honeydew')
meat_tags=tagmatch(r'beef|pork|chicken|turkey|(?:^|-)ham(?:-|$)|bacon|lamb|mutton|veal|gelatin|lard|tallow|(?:^|-)meats?(?:-|$)|sausage|pepperoni|salami|(?:^|-)duck|goose|venison|bison|chorizo|prosciutto|bone-broth|collagen|(?:^|-)liver',r'meat-free|meatless|plant-based|coconut-meat|beefsteak-tomato|vegan|vegetarian|flavou?r|seasoning|aroma|simulated|artifi|meat-substitute|meat-alternative|flavou?r')
# override OFF status only from the parsed ingredient list (not traces, not free text junk)
animal_flesh=meat_tags|tagmatch(FISHRE,r'shellfish|fish-free|fishless')|tagmatch(SHRE,r'oyster-mushroom|crab-apple|imitation')
# OFF status sometimes wrong (e.g. pork liver tagged vegan): our ingredient rules override it
print('OFF vegan but animal ingredient',int(((vg==1)&(animal_flesh|honey)).sum()),'OFF vegetarian but meat/fish',int(((vt==1)&animal_flesh).sum()))
dairy_egg=tagmatch(r'milk|whey|cheese|casein|butter|cream|yog[h]?urt|ghee|egg',r'coconut|cocoa|cacao|shea|almond|peanut|cashew|soy|oat|rice|nut|seed|plant|vegan|dairy-free|eggplant|non-dairy|quinoa|pea-|hemp|flax|lactic|lactate|lactitol-free|cream-of|butterfly|buttercup|butternut|tartar|egg-free|eggless')
vg=np.where((vg==1)&(animal_flesh|honey|dairy_egg),0.0,vg)
vt=np.where((vt==1)&animal_flesh,0.0,vt)
pe=np.where(vt==1,1.0,np.where(vt==0,np.where(meat,0.0,1.0),np.nan))
# Marc rule: "vegan" in the product name -> OK for vegan, vegetarian, pescetarian (ignore other words); not "non-vegan"/"not vegan"
vname=d.product_name.str.lower().str.contains(r'(?<!non-)(?<!non )(?<!not )\bvegan\b',regex=True).values
print('vegan-in-name products',vname.sum(),'changed vegan labels',int(((vg!=1)&vname).sum()))
vg=np.where(vname,1.0,vg); vt=np.where(vname,1.0,vt); pe=np.where(vname,1.0,pe)
# Marc rule: fish oil is fish -> never vegan/veg/pescetarian-safe? (pescetarian OK: fish is allowed); never fish-allergy safe
fo=tags.str.contains('fish-oil|cod-liver-oil|fish oil|omega-3-fish',regex=True).values|txt.str.contains(r'fish oil|cod liver oil',regex=True).values
fo=fo&~vname
print('fish-oil products',fo.sum(),'were vegan-safe',int((vg[fo]==1).sum()),'were fish-safe',int((Y.fish.values[fo]==1).sum()))
vg=np.where(fo,0.0,vg); vt=np.where(fo,0.0,vt); Y.loc[fo,'fish']=0.0
Y['vegan']=vg; Y['vegetarian']=vt; Y['pescetarian']=pe
b=d.brands.str.lower().str.split(',').str[0].str.replace(r'^\w\w:','',regex=True).str.strip()
grp=np.where(b=='', 'code:'+d.code, b)
strat=np.nan_to_num(vg,nan=2).astype(int)*3+np.nan_to_num(Y.gluten.values,nan=2).astype(int)
f=np.full(len(d),-1)
for i,(_,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(np.zeros(len(d)),strat,grp)): f[te]=i
Y['parsed']=parsed; Y['fold']=f; Y['group']=grp
d.to_parquet('/root/work/data/base.parquet'); Y.to_parquet('/root/work/data/labels.parquet')
T=['vegan','vegetarian','pescetarian','dairy','gluten','soy','egg','tree_nut','peanut','sesame','fish','shellfish']
for k in T:
    y=Y[k]; print(f"{k:12s} known {y.notna().sum():7d} safe {(y==1).sum():7d} not-safe {(y==0).sum():7d} missing {y.isna().sum():7d}")
print(pd.Series(f).value_counts().sort_index().tolist())
