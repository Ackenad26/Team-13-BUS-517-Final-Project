"""Ingredient-text rules for store pages (pure Python, shared by training and the app runtime).
Same word lists as the diet labels (txtpat.py / post.py)."""
import re
P = {
'dairy':(r'\b(milk|whey|cream|butter|cheese|casein|caseinate|lactose|yog[h]?urt|ghee|curds?|kefir|buttermilk|milkfat|dairy)\b', r'(coconut|cocoa|cacao|shea|almond|peanut|cashew|soy|soya|soybean|oat|rice|nut|seed|sunflower|hazelnut|pistachio|macadamia|walnut|pecan|quinoa|tiger ?nut|banana|potato|plant[- ]based|non[- ]dairy|dairy[- ]free|vegan|pea|hemp|flax|pumpkin|sesame|apple|mango|artificial|vegetable)\s*(milk|butter|cream|cheese|yog[h]?urt|creamer|drink)s?(?!\s*\(\s*milk)|dairy[- ]free|milk[- ]free|non[- ]dairy|cream of tartar|ice cream cone'),
'gluten':(r'\b(wheat|semolina|durum|barley|rye|spelt|malt|malted|couscous|bulgur|farro|kamut|triticale|seitan|gluten)\b', r'buck\s*wheat|gluten[- ]free|free ?from gluten|malt[oi]? ?-?dextrine?|gluten substitute|(no|without|free from|free of) gluten|malto(dextrin|se)|rice malt|corn gluten|rice gluten'),
'soy':(r'\b(soy|soya|soybeans?|tofu|edamame|miso|tempeh|tamari|shoyu)\b', r'soy[- ]free'),
'egg':(r'\b(eggs?|egg whites?|egg yolks?|albumen|ovalbumin|mayonnaise|meringue|lysozyme)\b', r'egg[- ]?free|eggplant'),
'tree_nut':(r'\b(almonds?|cashews?|hazelnuts?|filberts?|walnuts?|pecans?|pistachios?|macadamias?|brazil nuts?|pine nuts?|praline|marzipan|tree nuts?|chestnuts?|nuts)\b', r'(pea|ground|coco|dough|water ?chest)nuts?|nut[- ]free|free (of|from) [^.]*nuts|nutmeg'),
'peanut':(r'\b(peanuts?|groundnuts?|arachis)\b', r'peanut[- ]free|free (of|from) [^.]*peanuts?'),
'sesame':(r'\b(sesame|tahini|gomasio)\b', r'sesame[- ]free'),
'fish':(r'\b(fish|whitefish|caviar|roe|eel|snapper|plaice|anchov(y|ies)|tuna|salmon|cod|sardines?|mackerel|trout|tilapia|pollock|haddock|herring|halibut|bonito|catfish|swordfish|surimi|hake)\b', r'shell ?fish|fish[- ]free|goldfish'),
'shellfish':(r'\b(shrimps?|prawns?|crabs?|lobsters?|crayfish|crawfish|shellfish|crustaceans?|molluscs?|oysters?|mussels?|clams?|scallops?|squid|octopus|calamari|krill)\b', r'oyster mushrooms?|crab ?apples?|imitation'),
}
PRE = {k: (re.compile(a), re.compile(b)) for k, (a, b) in P.items()}
ANY_ALLERGEN = re.compile('|'.join(a for a, _ in P.values()))
ALLERGY = ['dairy', 'gluten', 'soy', 'egg', 'tree_nut', 'peanut', 'sesame', 'fish', 'shellfish']
DIET = ['vegan', 'vegetarian', 'pescetarian']
T = DIET + ALLERGY
# an allergen in the product makes these diets "not safe" too
ALLERGEN_DIETS = {'dairy': ['vegan'], 'egg': ['vegan'], 'fish': ['vegan', 'vegetarian'],
                  'shellfish': ['vegan', 'vegetarian', 'pescetarian']}
MEAT = r'beef|pork|chicken|turkey|ham|bacon|lamb|mutton|veal|gelatine?|lard|tallow|meats?|sausages?|pepperoni|salami|duck|goose|venison|bison|chorizo|prosciutto|pancetta|collagen|liver|broth|stock|bone|rennet|jerky|hot ?dogs?|frankfurters?|burgers?|meatballs?|ribs?|steak|wings?|nuggets?|poultry|animal fat|suet'
FISH = r'fish|whitefish|caviar|roe|eel|snapper|plaice|anchov\w*|tuna|salmon|cod|sardines?|mackerel|trout|tilapia|pollock|haddock|herring|halibut|bonito|catfish|swordfish|surimi|hake|pike|omega ?3|worcestershire|caesar|dashi'
SHELL = r'shrimps?|prawns?|crabs?|lobsters?|crayfish|crawfish|shellfish|crustaceans?|oysters?|mussels?|clams?|scallops?|squid|octopus|calamari|krill'
DAIRYEGG = r'milk\w*|whey|cream|butter\w*|cheeses?|casein\w*|lactose|yog[h]?urts?|ghee|curds?|kefir|dairy|eggs?|albumen|mayo\w*|meringue|custard|honey|beeswax|carmine|cochineal|shellac|lanolin|d3|ice cream|chocolate|lactalbumin|paneer'
NONVEG = r'carmine|carminic|cochineal|e120|e904|e441|e542|e913|e966|shellac|confectioner ?s glaze|isinglass|bone char|animal'
_w = lambda r: re.compile(r'\b(?:' + r + r')\b')
RE_MEAT, RE_FISH, RE_SHELL, RE_DE, RE_NONVEG = map(_w, (MEAT, FISH, SHELL, DAIRYEGG, NONVEG))
RE_VEGAN_NAME = re.compile(r'(?<!non-)(?<!non )(?<!not )\bvegan\b')
RE_FISH_OIL = re.compile(r'fish oil|cod liver oil')
# label text cut where nutrition panels start (same as the label builder)
RE_CUT = re.compile(r'(nutrition facts|supplement facts|daily value|smartlabel|% dv|per serving).*$')

def clean(ing):
    return RE_CUT.sub(' ', (ing or '').lower())

def allergen_hits(text):
    """allergens named in a lowercased text (ingredient list or a 'Contains:' line)"""
    out = []
    for k in ALLERGY:
        inc, exc = PRE[k]
        if inc.search(exc.sub(' ', text)): out.append(k)
    return out

def animal_words(name, ing):
    s = (name + ' ' + ing).lower()
    meat, fish = bool(RE_MEAT.search(s)), bool(RE_FISH.search(s) or RE_SHELL.search(s) or RE_NONVEG.search(s))
    return {'vegan': meat or fish or bool(RE_DE.search(s)), 'vegetarian': meat or fish, 'pescetarian': meat}

def hard_rules(name, ing):
    """Marc's rules: 'vegan' in the name -> safe for vegan/vegetarian/pescetarian; fish oil -> not vegan/vegetarian, not fish-safe.
    returns {target: 1 (safe) or 0 (not safe)}"""
    nm = (name or '').lower()
    if RE_VEGAN_NAME.search(nm):
        return {'vegan': 1, 'vegetarian': 1, 'pescetarian': 1}
    if RE_FISH_OIL.search((ing or '').lower()):
        return {'vegan': 0, 'vegetarian': 0, 'fish': 0}
    return {}

# Marc (2026-12-04): a full ingredient list with no animal ingredient is vegan (e.g. Oreo), even if
# Open Food Facts says "maybe vegan" (natural flavors, sugar). "May contain milk" doesn't change a diet.
RE_ANIMAL_EXTRA = re.compile(r'\b(honey|beeswax|carmine|carminic|cochineal|shellac|lanolin|vitamin d3|d3|isinglass|bone char|'
                             r'confectioner ?s glaze|e120|e904|e441|e542|e913|e966|animal|anchov\w*|gelatine?|lard|tallow|rennet|'
                             r'collagen|whey|casein\w*|lactose|ghee|albumen|egg\w*|milk\w*|butter ?fat|cream|cheese|yog[h]?urt)\b')
RE_TRACES = re.compile(r'(may contain|traces? of|made (in|on) (a )?(facility|equipment|line)|produced in a|processed in a|manufactured (in|on)).*$')


# Marc (2026-12-04): gummy bears (e.g. Haribo Goldbears) are not vegan (gelatin), Oreos are.
# Name rules for products whose ingredient list is missing or too short to tell.
RE_GELATIN_CANDY = re.compile(r'\b(gumm(y|i|ies)\w*|gold ?bears?|goldb(a|ae|\u00e4)ren|marshmallows?|jelly bab(y|ies))\b')
RE_OREO = re.compile(r'\boreos?\b')
RE_OREO_MILK = re.compile(r'fudge|covered|dipped|coated|white chocolate|milk|cheesecake|ice cream|cone|mcflurry|cake|pie|crumbs? cream|yog[h]?urt|bites? bark')
RE_PLANT_NAME = re.compile(r'vegan|plant[- ]based|vegetarian|gelatine?[- ]free|veggie')


def name_diet_rules(name):
    """{target: (1 safe | 0 not safe, reason, strong)} from the product name alone.
    strong=True: overrides an ingredient list (which may be partial); False: only fills a gap."""
    nm = (name or '').lower()
    if RE_PLANT_NAME.search(nm):
        return {}
    if RE_GELATIN_CANDY.search(nm):
        why = 'gummy candy / marshmallow: made with gelatin unless labelled vegan'
        return {t: (0, why, True) for t in ('vegan', 'vegetarian', 'pescetarian')}
    if RE_OREO.search(nm) and not RE_OREO_MILK.search(nm):
        why = 'Oreo cookies have no animal ingredient'
        return {t: (1, why, False) for t in ('vegan', 'vegetarian', 'pescetarian')}
    return {}


def diet_from_ingredients(name, ing):
    """{'vegan'|'vegetarian'|'pescetarian': 1} when the ingredient list has no ingredient that rules them out;
    {} when it can't tell (no list, or an animal ingredient is named)."""
    s = RE_TRACES.sub(' ', clean(ing))
    # a real ingredient list: at least 3 items, not a sentence like "contains colors free fruit and plant extract"
    if len(s.strip()) < 15 or len(re.findall(r'[,;]', s)) < 2 or re.match(r'\s*(contains|ingredients? ?: ?contains)\b', s):
        return {}
    nm = (name or '').lower()
    # the name names an animal product (e.g. "...sliced bacon" with an incomplete list): don't trust the list,
    # unless the name says it's a plant version
    if (RE_MEAT.search(nm) or RE_FISH.search(nm) or RE_SHELL.search(nm) or RE_ANIMAL_EXTRA.search(nm)) and \
            not re.search(r'vegan|plant[- ]based|meatless|veggie|vegetarian|dairy[- ]free|non[- ]dairy|meat[- ]free|imitation', nm):
        return {}
    for k in ('dairy', 'egg'):
        inc, exc = PRE[k]
        if inc.search(exc.sub(' ', s)):
            return {}
    meat = bool(RE_MEAT.search(s)); fish = bool(RE_FISH.search(s) or RE_SHELL.search(s))
    if meat:
        return {}
    if fish:
        return {}
    if RE_ANIMAL_EXTRA.search(P['dairy'][1] and re.sub(P['dairy'][1], ' ', s)):
        return {'vegetarian': 1, 'pescetarian': 1} if not RE_NONVEG.search(s) and not re.search(r'\b(gelatine?|lard|tallow|rennet|collagen|isinglass|anchov\w*|bone char|carmine|cochineal|e120)\b', s) else {}
    return {'vegan': 1, 'vegetarian': 1, 'pescetarian': 1}
