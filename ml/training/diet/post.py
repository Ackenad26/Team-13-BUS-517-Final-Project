# Post-rules on the LightGBM fill (Marc 2026-12-03): no "not safe" diet call without an animal word; no "safe" allergy call on unreadable-ingredient products without a positive free-from signal.
import sys, json; sys.path.insert(0,'src')
from common import *
d=pd.read_parquet('data/base.parquet'); Y=pd.read_parquet('data/labels.parquet')
txt=(d.product_name+' '+d.generic_name+' '+d.ingredients_text+' '+d.ingredients_tags.str.replace('-',' ')).str.lower()
Mt=pd.read_parquet('data/matched.parquet'); assert (Mt.code.values==Y.code.values).all()
txt=txt+' '+Mt.en_text.str.lower()
from txtpat import P as TP
matched=Mt.matched.values; ent=Mt.en_text.str.lower()
rule_hit={k:ent.str.replace(b,' ',regex=True).str.contains(a,regex=True).values for k,(a,b) in TP.items()}
lab=d.labels_tags.str.lower(); nm=(d.product_name+' '+d.generic_name).str.lower()
MEAT=r'beef|pork|chicken|turkey|ham|bacon|lamb|mutton|veal|gelatine?|lard|tallow|meats?|sausages?|pepperoni|salami|duck|goose|venison|bison|chorizo|prosciutto|pancetta|collagen|liver|broth|stock|bone|rennet|jerky|hot ?dogs?|frankfurters?|burgers?|meatballs?|ribs?|steak|wings?|nuggets?|poultry|animal fat|suet'
FISH=r'fish|whitefish|caviar|roe|eel|snapper|plaice|anchov\w*|tuna|salmon|cod|sardines?|mackerel|trout|tilapia|pollock|haddock|herring|halibut|bonito|catfish|swordfish|surimi|hake|pike|omega ?3|worcestershire|caesar|dashi'
SHELL=r'shrimps?|prawns?|crabs?|lobsters?|crayfish|crawfish|shellfish|crustaceans?|oysters?|mussels?|clams?|scallops?|squid|octopus|calamari|krill'
DAIRYEGG=r'milk\w*|whey|cream|butter\w*|cheeses?|casein\w*|lactose|yog[h]?urts?|ghee|curds?|kefir|dairy|eggs?|albumen|mayo\w*|meringue|custard|honey|beeswax|carmine|cochineal|shellac|lanolin|d3|ice cream|chocolate|lactalbumin|paneer'
w=lambda r: txt.str.contains(r'\b(?:'+r+r')\b',regex=True).values
NONVEG=r'carmine|carminic|cochineal|e120|e904|e441|e542|e913|e966|shellac|confectioner ?s glaze|isinglass|bone char|animal'
has_meat=w(MEAT); has_fish=w(FISH)|w(SHELL)|w(NONVEG); has_de=w(DAIRYEGG)
animal={'vegan':has_meat|has_fish|has_de,'vegetarian':has_meat|has_fish,'pescetarian':has_meat}
L=lambda r: lab.str.contains(r,regex=True).values
N=lambda r: nm.str.contains(r,regex=True).values
vegan_sig=L(r'en:vegan\b|-vegan\b|vegan-society|vegan-action')|N(r'(?<!non-)(?<!non )(?<!not )\bvegan\b|plant[- ]based')
veg_sig=vegan_sig|L(r'en:vegetarian\b|vegetarian-society|vegetarian-union')|N(r'(?<!non-)(?<!non )\bvegetarian\b')
pos={'dairy':L(r'en:no-milk|en:dairy-free')|N(r'dairy[- ]free|milk[- ]free|non[- ]dairy')|vegan_sig,
 'egg':L(r'en:no-eggs')|N(r'egg[- ]free|eggless')|vegan_sig,
 'gluten':L(r'en:no-gluten|gluten-free')|N(r'gluten[- ]free'),
 'soy':L(r'en:no-soy')|N(r'soy[- ]free'),
 'tree_nut':L(r'en:no-nuts')|N(r'(?<!pea)nut[- ]free'),
 'peanut':L(r'en:no-peanuts|en:no-nuts')|N(r'peanut[- ]free|nut[- ]free'),
 'sesame':N(r'sesame[- ]free'),
 'fish':veg_sig,'shellfish':veg_sig}
# 1) honest check of the diet rule on the CV test folds (thresholds fixed from validation, as before)
idx=pd.Series(np.arange(len(d)),index=Y.code.values); idx=idx[~idx.index.duplicated()]
cv={}
for t in ['vegan','vegetarian','pescetarian']:
    b=[];a=[]
    for r in range(5):
        z=np.load(f'out/lgbm_r{r}.npz',allow_pickle=True); J=json.load(open(f'out/lgbm_r{r}.json'))['targets'][t]
        p,y=z[t+'_pte'],z[t+'_yte']; ii=idx.loc[z[t+'_code_te']].values
        dec=decide(p,J['t_safe'],J['t_notsafe']); b.append(cost(y,dec,t).mean()*1000)
        dec2=dec.copy(); dec2[(dec==0)&~animal[t][ii]]=-1; a.append(cost(y,dec2,t).mean()*1000)
    cv[t]=dict(before=round(float(np.mean(b)),2),after=round(float(np.mean(a)),2))
    print('CV',t,cv[t],flush=True)
# 2) apply to the fill
F=pd.read_csv('out/diet_flags_all_products.csv.gz',dtype=str,keep_default_na=False)
assert (F.code.values==Y.code.values).all()
info={}
for t in T:
    m=(F[t+'_source']=='model').values; v=F[t].values.copy()
    if t in animal: ch=m&(v=='not safe')&~animal[t]
    else: ch=m&(v=='safe')&~pos[t]&~matched
    v[ch]='unknown'
    if t not in animal:   # products we matched ourselves: same label rule as fully matched products; a model 'not safe' is kept
        mm=m&matched&(v!='not safe'); src=F[t+'_source'].values.copy()
        v[mm]=np.where(rule_hit[t][mm],'not safe','safe'); src[mm]='matched'; F[t+'_source']=src
    F[t]=v
    info[t]=dict(missing=int(m.sum()),filled_safe=int((m&(v=='safe')).sum()),filled_not_safe=int((m&(v=='not safe')).sum()),unknown=int((m&(v=='unknown')).sum()),changed_to_unknown=int(ch.sum()),matched_by_us=int((m&matched).sum()))
    print(t,info[t],flush=True)
F.to_csv('out/diet_flags_all_products.csv.gz',index=False)
old=json.load(open('out/fill_info.json'))
for t in T: old[t]['after_rules']=info[t]
old['_cv_diet_rule_test_cost_per_1000']=cv
json.dump(old,open('out/fill_info.json','w'),indent=1)
