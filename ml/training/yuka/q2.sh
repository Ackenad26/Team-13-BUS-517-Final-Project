for m in lgbm rf; do for r in 0 1 2 3 4; do
  [ -f out/${m}_r${r}.json ] && continue
  python3 -W ignore src/run.py $m $r > out/${m}_r${r}.log 2>&1 || echo "FAIL $m $r"
  grep "'model'" out/${m}_r${r}.log | python3 -c "import sys,ast;d=ast.literal_eval(sys.stdin.read());print(d['model'],d['round'],'te',round(d['te_mae'],2),'tem',round(d['tem_mae'],2),'band',round(d['te_band_acc'],3),int(d['secs']),'s')"
done; done
