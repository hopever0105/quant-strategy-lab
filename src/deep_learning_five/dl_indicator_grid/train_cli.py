# -*- coding: utf-8 -*-
"""학습 공용 실행기: python train_cli.py <시장> <태그> [키=값 ...]
키: kind(cnn / mlp / logit15 / logit225), seeds(0,1), ch(32,64,128), epochs, max_train, lr, batch, last_only(0/1), y(y21), t1(t1_21), grid(격자 태그, 기본 '')
예: python train_cli.py KR base kind=cnn seeds=0,1
출력: work/pred_<태그>_<시장>.pkl (블록마다 work/part_*.npy 저장 → 끊겨도 이어받기)
"""
import sys

import pandas as pd

import ig_lib as I

sys.stdout.reconfigure(encoding="utf-8")
name, tag = sys.argv[1], sys.argv[2]
kv = dict(a.split("=", 1) for a in sys.argv[3:])
kind = kv.get("kind", "cnn")
seeds = tuple(int(x) for x in kv.get("seeds", "0,1").split(","))
mk = I.C.market(name)
meta = pd.read_pickle(I.C.WORK / f"meta_{name}_20.pkl")
G = I.grids(mk, meta, name, kv.get("grid", ""))
kw = {}
if kind in ("cnn", "mlp"):
    kw = dict(epochs=int(kv.get("epochs", 6)), max_train=int(kv.get("max_train", 300000)), lr=float(kv.get("lr", 5e-4)),
              batch=int(kv.get("batch", 512)))
    if kind == "cnn":
        kw["ch"] = tuple(int(x) for x in kv.get("ch", "32,64,128").split(","))
    else:
        kw["last_only"] = kv.get("last_only", "0") == "1"
I.run_wf(G, meta, mk, tag, name, kind=kind, seeds=seeds, ycol=kv.get("y", "y21"), t1col=kv.get("t1", "t1_21"), **kw)
