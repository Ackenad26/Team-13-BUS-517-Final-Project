# Our own ingredient matching for products Open Food Facts could not fully match (vegan-status-unknown).
# Uses OFF's multilingual ingredient taxonomy (GitHub copy) + every tag seen in fully matched products.
import re, unicodedata, json, collections, numpy as np, pandas as pd
def norm(s):
    s=unicodedata.normalize('NFKD',s.lower()); s=''.join(c for c in s if not unicodedata.combining(c))
    return re.sub(r'[^0-9a-zЀ-ӿͰ-Ͽ؀-ۿ一-鿿]+','-',s).strip('-')
# ---- taxonomy
syn={}; parent={}; name={}; allerg={}
blk=[]
def flush(b):
    if not b: return
    par=[l[1:].strip() for l in b if l.startswith('<')]; lines=[l for l in b if re.match(r'^[a-z]{2}(_[a-z]+)?:\s',l) and not l.startswith('<')]
    if not lines: return
    lg,v=lines[0].split(':',1); cid=lg+':'+norm(v.split(',')[0])
    en=[l for l in lines if l.startswith('en:')]
    name[cid]=en[0][3:].split(',')[0].strip().lower() if en else v.split(',')[0].strip().lower()
    for l in lines:
        lg,v=l.split(':',1)
        for w in v.split(','):
            k=norm(w)
            if k: syn.setdefault((lg,k),cid); syn.setdefault(('*',k),cid)
    parent[cid]=[p.split(':',1)[0]+':'+norm(p.split(':',1)[1]) for p in par if ':' in p]
    for l in b:
        if l.startswith('allergens:en:'): allerg[cid]=l.split(':',2)[2].strip()
for fn in ['tax/ing.txt','tax/additives.txt']:
  for line in open(fn,encoding='utf8'):
    line=line.rstrip('\n')
    if line.startswith('#'): continue
    if not line.strip(): flush(blk); blk=[]
    else: blk.append(line)
  flush(blk); blk=[]
def ancestors(c,seen=None):
    seen=seen or set()
    for p in parent.get(c,[]):
        p=syn.get(('en',p.split(':',1)[1]),p)
        if p not in seen: seen.add(p); ancestors(p,seen)
    return seen
def en_text(c): return ' '.join([name.get(c,c.split(':',1)[1])]+[allerg.get(a,'') for a in [c,*ancestors(c)]])  # own English name + inherited allergen property (ancestor names caused false hits, e.g. hazelnut milk -> milk)
QUAL=set('and or with of in from the a to for added contains contain less than more natural naturally organic raw pure filtered purified fresh dried dry whole halved sliced diced chopped ground roasted toasted sprouted cooked concentrate concentrated reconstituted artificial artificially colored coloured color colour red yellow green blue black white brown to preserve freshness promote retention maintain as an by added used quality preservative preservatives antioxidant processing aid aids trace traces amount amounts sufficient only crystal clear triple double vapor distilled carbonated sparkling still premium extra fine finely coarse cut pieces piece chunks chunk sectors bits flakes sugar water salt juice oil not if contains less e g eg i ii iii iv type grade style blend mix mixture flavor flavour flavoring flavouring flavored flavoured essence essenced extract extracts powder powdered syrup solids % mg g ml kg ingredients ingredient ingredients total storage store made product products imported australia may contain contains packed packaged per serving minimum min max approx at least'.split())
def match_tag(tag,vocab_en):
    lg,_,v=tag.partition(':'); k=norm(v)
    if not k or re.fullmatch(r'e?\d+[a-z]?',k): return 'en:'+k, True   # additive numbers are not allergens unless listed
    c=syn.get((lg,k)) or syn.get(('en',k)) or (syn.get(('*',k)) if len(k)>=6 else None)   # any-language fallback only for longer words (short ones collide, e.g. 'list' -> a fish)
    if c: return c, True
    if 'en:'+k in vocab_en: return 'en:'+k, True
    w=k.split('-'); cover=[x in QUAL or x.isdigit() for x in w]; found=[]
    for n in range(len(w),0,-1):            # cover the words with the longest known phrases
        for i in range(len(w)-n+1):
            if all(cover[i:i+n]) : continue
            ph='-'.join(w[i:i+n]); c=syn.get((lg,ph)) or syn.get(('en',ph)) or ('en:'+ph if 'en:'+ph in vocab_en else None)
            if c: found.append(c); cover[i:i+n]=[True]*n
    return (found or None), all(cover)
if __name__=='__main__':
    import sys; sys.path.insert(0,'src')
    d=pd.read_parquet('data/base.parquet'); Y=pd.read_parquet('data/labels.parquet')
    sp=lambda s:[t.strip() for t in s.lower().split(',') if t.strip()]
    vocab_en={t for s in d.ingredients_tags[Y.parsed.values] for t in sp(s) if t.startswith('en:')}
    u=np.where(~Y.parsed.values)[0]
    ok=np.zeros(len(d),bool); entext=np.array(['']*len(d),dtype=object); stats=collections.Counter(); bad=collections.Counter()
    for i in u:
        allok=True; parts=[]
        for t in sp(d.ingredients_tags.iat[i]):
            c,good=match_tag(t,vocab_en)
            if not good: allok=False; bad[t]+=1
            for x in ([c] if isinstance(c,str) else (c or [])): parts.append(en_text(x) if x in name or x in parent else x.split(':',1)[1].replace('-',' '))
            parts.append(t.split(':',1)[1].replace('-',' '))
        ok[i]=allok; entext[i]=' | '.join(parts)
    print('unparsed',len(u),'fully matched by us',int(ok[u].sum()))
    print('top unmatched',bad.most_common(40))
    pd.DataFrame({'code':Y.code,'matched':ok,'en_text':entext}).to_parquet('data/matched.parquet')
