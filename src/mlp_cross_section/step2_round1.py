# -*- coding: utf-8 -*-
"""2회차(보완 1): 1회차에서 나온 보완점을 전부 한 번에
 1) 시장 특징 3개 추가(mkt: 지수/200일선, 지수 60일 변동성, 지수 21일 수익) — LightGBM판·조건부 오토인코더판 에서 한국 성과를 키운 정보
 2) 목표를 그달 횡단면 평균을 뺀 수익으로(yd) — 순위만 필요하므로 시장 전체 움직임을 맞추느라 쓰는 학습을 뺌
 3) 시장 특징 + yd 같이(mkt_yd)
 4) 은닉층 크기 주변값: 16(작게), 64-32-16(깊게)
 5) 드롭아웃 0.2(과적합 확인)
각 설정은 시드 0·1·2 평균, 1회차와 같은 표본·비용. 비교 기준은 1회차와 같음.
출력: results/2_전략.csv·2_R2.csv·2_IC연도별.csv, work/log2.txt
"""
import sys
import time

import pandas as pd

import importlib.util

import mx_lib as A

# 다른 전략 폴더에도 step1_base.py 가 있어 sys.path 충돌 → 이 폴더 파일을 경로로 직접 불러옴(2026-12-03 고침)
_sp = importlib.util.spec_from_file_location("mlp_step1", A.HERE / "step1_base.py")
S = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(S)

sys.stdout.reconfigure(encoding="utf-8")
M, T = A.M, A.T
p = A.p
t0 = time.time()
S.OUTP = "2"
CFG = [
    ("base", dict()),
    ("mkt", dict(mkt=True)),
    ("yd", dict(target="yd")),
    ("mkt_yd", dict(mkt=True, target="yd")),
    ("h16", dict(hidden=(16,))),
    ("h64_32_16", dict(hidden=(64, 32, 16))),
    ("drop02", dict(dropout=0.2)),
]
R2S = []
for name in ["KR", "US"]:
    mk = M.market(name)
    feats = T.feats_for(name)
    models = []
    for tag, kw in CFG:
        t1 = time.time()
        kw2 = dict(hidden=(32, 16), seeds=(0, 1, 2))
        kw2.update(kw)
        pr, dg = A.wf_mlp(mk, feats, tag=tag, **kw2)
        a = dg[dg["시드"] == "평균"]
        p(f"{name} {tag}: {time.time() - t1:.0f}초, 예측 R² 평균 {a['예측 R2'].mean():+.4f} (>0 {int((a['예측 R2'] > 0).sum())}/{len(a)})")
        R2S.append(dg)
        models.append((f"MLP {tag}", pr))
    S.compare(name, models)
    pd.DataFrame(S.ROWS).to_csv(A.OUT / "2_전략.csv", index=False, encoding="utf-8-sig")
pd.concat(R2S).to_csv(A.OUT / "2_R2.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(S.ICY).to_csv(A.OUT / "2_IC연도별.csv", index=False, encoding="utf-8-sig")
p(f"끝 {time.time() - t0:.0f}초")
