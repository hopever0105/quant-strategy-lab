# -*- coding: utf-8 -*-
"""학습 실행기: python train_cli.py <시장> <태그> [키=값 ...]
키: kind(lstm / logitseq), seeds(0,1), hid(32), epochs(5), max_train(150000), lr(1e-3), batch(1024), shuf(0/1: 날짜 순서 섞기 위약)
출력: work/pred_<태그>_<시장>.pkl (블록마다 work/part_*.npy → 끊겨도 이어받기)
"""
import sys

import pandas as pd

import ls_lib as I

sys.stdout.reconfigure(encoding="utf-8")
name, tag = sys.argv[1], sys.argv[2]
kv = dict(a.split("=", 1) for a in sys.argv[3:])
kind = kv.get("kind", "lstm")
seeds = tuple(int(x) for x in kv.get("seeds", "0,1").split(","))
mk = I.C.market(name)
meta = pd.read_pickle(I.C.WORK / f"meta_{name}_20.pkl")
S = I.seqs(mk, meta, name)
kw = {}
if kind == "lstm":
    kw = dict(epochs=int(kv.get("epochs", 5)), max_train=int(kv.get("max_train", 150000)), lr=float(kv.get("lr", 1e-3)),
              batch=int(kv.get("batch", 1024)), hid=int(kv.get("hid", 32)), shuffle_time=kv.get("shuf", "0") == "1")
I.run_wf(S, meta, mk, tag, name, kind=kind, seeds=seeds, **kw)
