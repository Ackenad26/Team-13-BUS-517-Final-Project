import json,glob,numpy as np
S={}
for m in ['ridge','tree','rf','lgbm','mlp']:
    L=[json.load(open(f)) for f in sorted(glob.glob(f'out/{m}_r?.json'))]
    T=[json.load(open(f)) for f in sorted(glob.glob(f'out/tuned_{m}_r?.json'))]
    a=lambda xs: [round(float(np.mean(xs)),3),round(float(np.std(xs)),3)]
    S[m]={'folds':len(L),'params':[l['params'] for l in L],'secs':a([l['secs'] for l in L]),
      'train_mae':a([l['train_mae'] for l in L]),'val_mae':a([l['va_mae'] for l in L]),
      'test_mae':a([l['te_mae'] for l in L]),'test_masked_mae':a([l['tem_mae'] for l in L]),
      'test_band_acc':a([l['te_band_acc'] for l in L]),'test_masked_band_acc':a([l['tem_band_acc'] for l in L]),
      'lambda':a([t['lambda'] for t in T])}
    for s in ('te','tem'):
        for k in T[0][s]: S[m][f'{s}_{k}']=a([t[s][k] for t in T])
json.dump(S,open('out/summary.json','w'),indent=1)
for m,v in S.items(): print(m,{k:v[k] for k in v if k!='params'})
