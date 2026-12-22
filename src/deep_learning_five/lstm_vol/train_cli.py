# -*- coding: utf-8 -*-
"""학습: python train_cli.py <시장> <태그> [kind=lstm|har] [seeds=0,1] [hid=32] [epochs=5]
출력: work/pred_<태그>_<시장>.pkl (열 pv = 예측 변동성 순위), 블록마다 part 저장(이어받기)"""
import sys

import pandas as pd

import vl_lib as V

sys.stdout.reconfigure(encoding="utf-8")
name, tag = sys.argv[1], sys.argv[2]
kv = dict(a.split("=", 1) for a in sys.argv[3:])
mk = V.C.market(name)
meta = pd.read_pickle(V.C.WORK / f"meta_{name}_20.pkl")
S = V.LS.seqs(mk, meta, name)
tg = V.targets(mk, meta, name)
kind = kv.get("kind", "lstm")
kw = {} if kind == "har" else dict(hid=int(kv.get("hid", 32)), epochs=int(kv.get("epochs", 5)))
V.run_wf(S, meta, tg, mk, tag, name, kind=kind, seeds=tuple(int(x) for x in kv.get("seeds", "0,1").split(",")), **kw)
