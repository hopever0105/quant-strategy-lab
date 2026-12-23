# -*- coding: utf-8 -*-
"""보완 3: 기준 = 보완 2 그대로(주가+재무+공시, 21일 목표·4주 리밸런싱, 상위 10%, 시드 0).
시도(각각 기준 대비 학습 샤프 +0.05 이상이면 채택):
 j 잎 최소 표본 500 → 1,000 (21일 목표는 표본 4분의 1만 매매 — 덜 과적합)
 k 2주마다 리밸런싱(21일 목표 그대로) — 공시 정보를 더 빨리 반영
 l 시장 국면 특징 3개(지수/200일선, 60일 변동성, 21일 수익) 추가 — 1-4 MKTF
출력: results/4_시도.csv, work/cfg_final.pkl
"""
import sys
import time

import numpy as np
import pandas as pd

import ds_lib as S
import run_lib as RL

sys.stdout.reconfigure(encoding="utf-8")
p = S.p
t0 = time.time()
df = S.frame()
PF = S.PRICE + S.FIN
base = dict(feats=PF + S.DISC, target="rk", every=4, buffer=None, filt=None)
MK = ["mkt_tr", "mkt_v60", "mkt_r21"]
rows = []


def go(tag, cfg, count=True):
    m, r, ic = RL.run(df, tag, cfg)
    m["시도 수에 셈"] = count
    rows.append(m)
    p(RL.line(m))
    return m, ic


m0, _ = go("기준(보완 2 그대로)", base, count=False)
trials = {
    "j 잎 최소 1,000": dict(base, prm={"min_child_samples": 1000}),
    "k 2주 리밸런싱": dict(base, every=2),
    "l 시장 국면 특징 추가": dict(base, feats=PF + S.DISC + MK),
}
keep = []
for tag, cfg in trials.items():
    m, _ = go(tag, cfg)
    gain = m["샤프"] - m0["샤프"]
    m["학습 샤프 개선"] = gain
    m["채택"] = gain >= 0.05
    p(f"   → 개선 {gain:+.3f} {'채택' if gain >= 0.05 else '버림'}")
    if gain >= 0.05:
        keep.append(tag[0])
cfg = dict(base)
if "j" in keep:
    cfg["prm"] = {"min_child_samples": 1000}
if "k" in keep:
    cfg["every"] = 2
if "l" in keep:
    cfg["feats"] = cfg["feats"] + MK
if len(keep) > 1:
    go("합침: " + "+".join(keep), cfg)
cpf = dict(cfg, feats=[f for f in cfg["feats"] if f not in S.DISC])
_, icpf = go("참고: 같은 설정 공시 뺌", cpf, count=False)
_, icd = go("참고: 같은 설정", cfg, count=False)
dl = (icd - icpf).dropna()
p(f"IC 차(공시 기여): {dl.mean():+.4f} (짝 t {dl.mean() / dl.std() * np.sqrt(len(dl)):.2f}, {len(dl)}개)")
rows.append({"설정": "IC 차 공시 기여", "IC": dl.mean(), "IC t": dl.mean() / dl.std() * np.sqrt(len(dl)), "시도 수에 셈": False})
p(f"채택: {keep}")
pd.to_pickle(dict(cfg=cfg, keep=keep), S.WORK / "cfg_final.pkl")
pd.DataFrame(rows).to_csv(S.OUT / "4_시도.csv", index=False, encoding="utf-8-sig")
p(f"끝 {time.time() - t0:.0f}초")
