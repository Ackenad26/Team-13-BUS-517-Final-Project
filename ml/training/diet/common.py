import pandas as pd, numpy as np, scipy.sparse as sp, re
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
T=['vegan','vegetarian','pescetarian','dairy','gluten','soy','egg','tree_nut','peanut','sesame','fish','shellfish']
ALLERGY={'dairy','gluten','soy','egg','tree_nut','peanut','sesame','fish','shellfish'}
C_UNK, C_FNS = 0.60, 1.80           # unknown; wrongly "not safe"
def c_fs(t): return 24.0 if t in ALLERGY else 12.0   # wrongly "safe"
OWN={'vegan':r'vegan','vegetarian':r'vegetarian','pescetarian':r'vegetarian'}
def load():
    d=pd.read_parquet('data/base.parquet'); Y=pd.read_parquet('data/labels.parquet')
    d['name_txt']=(d.product_name+' '+d.generic_name).str.lower()
    d['ing_txt']=d.ingredients_text.str.lower()
    d['info_txt']=(d.ingredients_analysis_tags+',ab:'+d.allergens.str.replace(',',',ab:')+',tr:'+d.traces_tags.str.replace(',',',tr:')+',lb:'+d.labels_tags.str.replace(',',',lb:')).str.lower()
    d['hint']=d.ing_txt.str.cat(d.name_txt,sep=' ').map(hints)
    return d, Y
HINTS=[(r'worcestershire|caesar|fish sauce|nam pla|anchov|bonito|dashi|surimi|kimchi|whitefish|\bpike\b|omega[- ]?3',' h_fish'),
 (r'oyster sauce|kimchi|shrimp paste|prawn|surimi',' h_shellfish'),
 (r'pesto|amaretto|marzipan|frangipane|praline|nougat|gianduja|baklava|bitter almond|almond extract|nut meats?|nutella',' h_treenut'),
 (r'satay|pad thai|groundnut|arachis|mole sauce',' h_peanut'),
 (r'whey|casein|caseinate|lactose|ghee|curds?|paneer|milk solids|milk powder|cream cheese|butter ?milk|lactalbumin|lactitol',' h_milk'),
 (r'mayonnaise|mayo|aioli|meringue|albumen|egg ?white|egg ?yolk|custard|hollandaise|tartare sauce|carbonara',' h_egg'),
 (r'soy sauce|teriyaki|tempura|panko|bread ?crumbs?|rusk|croutons?|seitan|malt vinegar|beer|couscous|bulgur|orzo|udon|ramen|phyllo|filo',' h_wheat'),
 (r'gelatine?|collagen|lard|tallow|bacon|pancetta|prosciutto|chorizo|salami|pepperoni|rennet|bone broth|chicken (stock|broth|fat)|beef (stock|broth|fat)',' h_meat'),
 (r'honey|beeswax|carmine|cochineal|shellac|lanolin|vitamin d3',' h_animal'),
 (r'\bvegan\b|plant[- ]based|dairy[- ]free|non[- ]dairy',' h_plant'),
 (r'may contain|traces? of|made (in|on) (a )?(facility|equipment|line)|produced in a|processed in a|same (equipment|line|machinery|factory)',' h_traces')]
HRE=[(re.compile(a),b) for a,b in HINTS]
def hints(s): return ''.join(b for a,b in HRE if a.search(s))
split_tags=lambda s: [t.strip() for t in s.split(',') if t.strip() and not t.strip().endswith(':')]
class Featurizer:
    def fit(self,d):
        tp=r'(?u)\b[a-z][a-z]+\b'
        self.vn=TfidfVectorizer(ngram_range=(1,2),min_df=3,max_features=20000,sublinear_tf=True,token_pattern=tp).fit(d.name_txt)
        self.vi=TfidfVectorizer(ngram_range=(1,2),min_df=3,max_features=40000,sublinear_tf=True,token_pattern=tp).fit(d.ing_txt)
        self.vt=CountVectorizer(tokenizer=split_tags,token_pattern=None,lowercase=True,binary=True,min_df=5,max_features=15000).fit(d.ingredients_tags)
        self.vh=CountVectorizer(token_pattern=r'h_\w+',binary=True).fit(d.hint)
        self.vw=CountVectorizer(token_pattern=r'(?u)\b[a-z][a-z]+\b',binary=True,min_df=5,max_features=8000).fit(d.ingredients_tags.str.lower().str.replace('-',' '))
        self.vf=CountVectorizer(tokenizer=split_tags,token_pattern=None,lowercase=False,binary=True,min_df=5).fit(d.info_txt)
        return self
    def transform(self,d):
        return sp.hstack([self.vn.transform(d.name_txt),self.vi.transform(d.ing_txt),self.vt.transform(d.ingredients_tags).astype(np.float32),self.vf.transform(d.info_txt).astype(np.float32),self.vh.transform(d.hint).astype(np.float32),self.vw.transform(d.ingredients_tags.str.lower().str.replace('-',' ')).astype(np.float32)]).tocsr().astype(np.float32)
    def names(self):
        return (['name:'+t for t in self.vn.get_feature_names_out()]+['ing:'+t for t in self.vi.get_feature_names_out()]
                +['tag:'+t for t in self.vt.get_feature_names_out()]+['info:'+t for t in self.vf.get_feature_names_out()]+['hint:'+t for t in self.vh.get_feature_names_out()]+['tagw:'+t for t in self.vw.get_feature_names_out()])
    def keep_cols(self,target):
        """drop the target's own OFF status tokens (that IS the label)"""
        n=self.names()
        # never use "how completely OFF parsed the ingredients" (status-unknown / maybe-*) - it encodes how labels were built
        bad=re.compile(r'^info:en:(.*-status-unknown|maybe-.*|.*-content-unknown)$')
        own=re.compile(r'^info:en:(non-)?'+OWN[target]+r'$') if target in OWN else None
        return np.array([i for i,x in enumerate(n) if not bad.match(x) and not (own and own.match(x))])
def decide(p, ts, tn):
    """p = P(safe). 1=safe, 0=not safe, -1=unknown"""
    return np.where(p>=ts,1,np.where(p<=tn,0,-1))
def cost(y, dec, target):
    return np.where(dec==-1,C_UNK,np.where((dec==1)&(y==0),c_fs(target),np.where((dec==0)&(y==1),C_FNS,0.0)))
def tune(p,y,target):
    best=None
    for ts in np.r_[np.linspace(0.5,0.99,50),np.linspace(0.99,0.9999,40)]:
        for tn in np.linspace(0.0,0.6,61):
            if tn>=ts: continue
            c=cost(y,decide(p,ts,tn),target).mean()
            if best is None or c<best[0]: best=(c,ts,tn)
    return best
def hard_rules(d):
    """Marc's explicit rules, applied on top of any model: returns dict target -> (force_safe mask, force_notsafe mask)"""
    nm=d.product_name.str.lower()
    vname=nm.str.contains(r'(?<!non-)(?<!non )(?<!not )\bvegan\b',regex=True).values
    fo=(d.ingredients_tags.str.lower().str.contains('fish-oil|cod-liver-oil|fish oil',regex=True)|d.ingredients_text.str.lower().str.contains(r'fish oil|cod liver oil',regex=True)).values&~vname
    z=np.zeros(len(d),bool)
    return {'vegan':(vname,fo),'vegetarian':(vname,fo),'pescetarian':(vname,z),'fish':(z,fo)}
