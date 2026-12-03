# allergen word patterns, same as the txtmatch() calls in prep.py, plus molluscs (taxonomy allergen name)
P={
'dairy':(r'\b(milk|whey|cream|butter|cheese|casein|caseinate|lactose|yog[h]?urt|ghee|curds?|kefir|buttermilk|milkfat|dairy)\b', r'(coconut|cocoa|cacao|shea|almond|peanut|cashew|soy|soya|soybean|oat|rice|nut|seed|sunflower|hazelnut|pistachio|macadamia|walnut|pecan|quinoa|tiger ?nut|banana|potato|plant[- ]based|non[- ]dairy|dairy[- ]free|vegan|pea|hemp|flax|pumpkin|sesame|apple|mango|artificial|vegetable)\s*(milk|butter|cream|cheese|yog[h]?urt|creamer|drink)s?(?!\s*\(\s*milk)|dairy[- ]free|milk[- ]free|non[- ]dairy'),
'gluten':(r'\b(wheat|semolina|durum|barley|rye|spelt|malt|malted|couscous|bulgur|farro|kamut|triticale|seitan|gluten)\b', r'buck\s*wheat|gluten[- ]free|free ?from gluten|malt[oi]? ?-?dextrine?|gluten substitute|(no|without|free from|free of) gluten|malto(dextrin|se)|rice malt|corn gluten|rice gluten'),
'soy':(r'\b(soy|soya|soybeans?|tofu|edamame|miso|tempeh|tamari|shoyu)\b', r'soy[- ]free'),
'egg':(r'\b(eggs?|egg whites?|egg yolks?|albumen|ovalbumin|mayonnaise|meringue|lysozyme)\b', r'egg[- ]?free|eggplant'),
'tree_nut':(r'\b(almonds?|cashews?|hazelnuts?|filberts?|walnuts?|pecans?|pistachios?|macadamias?|brazil nuts?|pine nuts?|praline|marzipan|tree nuts?|chestnuts?|nuts)\b', r'(pea|ground|coco|dough|water ?chest)nuts?|nut[- ]free|free (of|from) [^.]*nuts|nutmeg'),
'peanut':(r'\b(peanuts?|groundnuts?|arachis)\b', r'peanut[- ]free|free (of|from) [^.]*peanuts?'),
'sesame':(r'\b(sesame|tahini|gomasio)\b', r'sesame[- ]free'),
'fish':(r'\b(fish|whitefish|caviar|roe|eel|snapper|plaice|anchov(y|ies)|tuna|salmon|cod|sardines?|mackerel|trout|tilapia|pollock|haddock|herring|halibut|bonito|catfish|swordfish|surimi|hake)\b', r'shell ?fish|fish[- ]free|goldfish'),
'shellfish':(r'\b(shrimps?|prawns?|crabs?|lobsters?|crayfish|crawfish|shellfish|crustaceans?|molluscs?|oysters?|mussels?|clams?|scallops?|squid|octopus|calamari|krill)\b', r'oyster mushrooms?|crab ?apples?|imitation'),
}
