# -*- coding: utf-8 -*-
"""보완 1: 1회차(주가+재무+공시, 매주 상위 10%, 5일 목표)를 기준으로 하나씩 바꿔 학습 구간(2017~2021) 샤프 비교.
채택 규칙: 기준보다 학습 샤프 +0.05 이상이면 채택(과최적화 막는 법 ①④). 채택한 것을 모두 합친 설정 = 보완 2 기준.
시도:
 a 버퍼 30%(상위 10% 들어온 종목은 상위 30% 밖으로 나갈 때까지 보유) — 회전율 35배 줄이기
 b 나쁜 공시 거름(직전 21거래일 나쁜 공시 또는 63거래일 희석 공시 종목은 매수 후보에서 뺌) — 가설 (2)
 c 정정 공시([기재정정] 등)를 특징 계산에서 뺌 — 같은 사건 두 번 세기 방지
 d 목표를 다음 21일 수익으로, 4주마다 리밸런싱 — 5일 목표는 비용(편도 0.25%)에 비해 짧음
 + 같은 변경을 주가+재무 모델에도 적용해 공시 기여(IC 차) 확인(판단용 아님, 시도 수에 안 셈)
출력: results/2_시도.csv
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
disc = S.disc_table()
df, NC = S.disc_var(df, disc, "nc_", sub=~disc["report_nm"].str.startswith("["))
PF = S.PRICE + S.FIN
base = dict(feats=PF + S.DISC, target="rk5", every=1, buffer=None, filt=None)
rows = []


def go(tag, cfg, count=True):
    m, r, ic = RL.run(df, tag, cfg)
    m["시도 수에 셈"] = count
    rows.append(m)
    p(RL.line(m))
    return m, ic


m0, ic0 = go("기준(1회차 주가+재무+공시)", base)
_, icpf = go("참고: 주가+재무", dict(base, feats=PF), count=False)
trials = {
    "a 버퍼 30%": dict(base, buffer=0.3),
    "b 나쁜 공시 거름": dict(base, filt=["neg21", "dil63"]),
    "c 정정 공시 제외": dict(base, feats=PF + NC),
    "d 21일 목표·4주 리밸런싱": dict(base, target="rk", every=4),
}
keep = []
for tag, cfg in trials.items():
    m, ic = go(tag, cfg)
    gain = m["샤프"] - m0["샤프"]
    ok = gain >= 0.05
    m["학습 샤프 개선"] = gain
    m["채택"] = ok
    p(f"   → 개선 {gain:+.3f} {'채택' if ok else '버림'}")
    if ok:
        keep.append(tag[0])
# 공시 기여 확인(채택 판단과 무관)
_, icpf_d = go("참고: 주가+재무 · 21일·4주", dict(base, feats=PF, target="rk", every=4), count=False)
_, icd = go("참고: 주가+재무+공시 · 21일·4주", dict(base, target="rk", every=4), count=False)
for a, b, nm in [(ic0, icpf, "5일"), (icd, icpf_d, "21일·4주")]:
    dl = (a - b).dropna()
    p(f"IC 차(공시 − 재무까지) {nm}: {dl.mean():+.4f} (짝 t {dl.mean() / dl.std() * np.sqrt(len(dl)):.2f}, {len(dl)}개)")
    rows.append({"설정": f"IC 차 공시 기여 {nm}", "IC": dl.mean(), "IC t": dl.mean() / dl.std() * np.sqrt(len(dl)), "시도 수에 셈": False})
# 합친 설정
cfg = dict(base)
if "a" in keep:
    cfg["buffer"] = 0.3
if "b" in keep:
    cfg["filt"] = ["neg21", "dil63"]
if "c" in keep:
    cfg["feats"] = PF + NC
if "d" in keep:
    cfg.update(target="rk", every=4)
if len(keep) > 1:
    m, _ = go("합침: " + "+".join(keep), cfg)
p(f"채택: {keep}")
pd.to_pickle(dict(cfg=cfg, keep=keep), S.WORK / "cfg_r1.pkl")
pd.DataFrame(rows).to_csv(S.OUT / "2_시도.csv", index=False, encoding="utf-8-sig")
p(f"끝 {time.time() - t0:.0f}초")
