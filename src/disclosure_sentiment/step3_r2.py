# -*- coding: utf-8 -*-
"""보완 2: 기준 = 보완 1 채택(주가+재무+공시, 21일 목표·4주 리밸런싱, 버퍼 없음 — a+d 합침은 d 대비 +0.031 이라 규칙 ④로 d 만).
시도(각각 기준 대비 학습 샤프 +0.05 이상이면 채택):
 e 공시 종류별 건수 특징 추가: 2015~2021 이벤트 분석(검증 구간 안 봄)에서 t2~t22 초과수익 |t| ≥ 3 이고 300건 이상인 종류
 f 공시 63거래일 창(감성 합·좋은 수·나쁜 수·전체 수) 추가 — 1회차 이벤트에서 표류가 21일까지 이어짐
 g 상위 20% 보유(10% → 20%) — 분산
 h 시드 3개 평균(0·1·2) — 예측 흔들림 줄이기
출력: results/3_시도.csv, results/3_종류선정.csv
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
PF = S.PRICE + S.FIN
base = dict(feats=PF + S.DISC, target="rk", every=4, buffer=None, filt=None)

# e: 종류 선정 — 2015~2021 이벤트만
ev = pd.read_pickle(S.WORK / "events.pkl")
ev = ev[ev["dt"] < "2022-01-01"]
sel = []
for k, g in ev.groupby("kind2"):
    if len(g) < 300:
        continue
    s = g.groupby("dt")["car21"].mean()
    t = s.mean() / s.std() * np.sqrt(len(s))
    if abs(t) >= 3:
        sel.append({"종류": k, "건수": len(g), "t2~22 평균": s.mean(), "t": t})
sel = pd.DataFrame(sel).sort_values("t")
sel.to_csv(S.OUT / "3_종류선정.csv", index=False, encoding="utf-8-sig")
p("선정 종류: " + ", ".join(f"{r['종류']}({r['t']:+.1f})" for _, r in sel.iterrows()))
kinds = {f"k{i:02d}": [k] for i, k in enumerate(sel["종류"])}
df, KC = S.disc_var(df, disc, "kd_", kinds=kinds)

# f: 63일 창
dates = pd.DatetimeIndex(sorted(df["d"].unique()))
dd = S.disc_daily(S.mkt(), disc)
add = []
for k, src in [("s63", "s"), ("pos63", "pos"), ("neg63", "neg"), ("n63", "n")]:
    add.append(dd[src].rolling(63, min_periods=1).sum().reindex(dates).stack().rename(k))
X = pd.concat(add, axis=1)
X.index.names = ["d", "code"]
df = df.merge(X.reset_index(), on=["d", "code"], how="left")
W63 = ["s63", "pos63", "neg63", "n63"]
for c in W63:
    df[c] = df[c].fillna(0.0)

rows = []


def go(tag, cfg, count=True):
    m, r, ic = RL.run(df, tag, cfg)
    m["시도 수에 셈"] = count
    rows.append(m)
    p(RL.line(m))
    return m, ic


m0, _ = go("기준(보완 1: 21일·4주)", base, count=False)
trials = {
    "e 종류별 건수 추가": dict(base, feats=PF + S.DISC + KC),
    "f 63일 창 추가": dict(base, feats=PF + S.DISC + W63),
    "g 상위 20%": dict(base, q=0.2),
    "h 시드 3개 평균": dict(base, seeds=(0, 1, 2)),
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
if "e" in keep:
    cfg["feats"] = cfg["feats"] + KC
if "f" in keep:
    cfg["feats"] = cfg["feats"] + W63
if "g" in keep:
    cfg["q"] = 0.2
if "h" in keep:
    cfg["seeds"] = (0, 1, 2)
if len(keep) > 1:
    go("합침: " + "+".join(keep), cfg)
# 공시 기여(판단 아님): 같은 설정에서 공시 열 모두 뺀 것
cpf = dict(cfg, feats=[f for f in cfg["feats"] if f in PF])
_, icpf = go("참고: 같은 설정 공시 뺌", cpf, count=False)
_, icd = go("참고: 같은 설정", cfg, count=False)
dl = (icd - icpf).dropna()
p(f"IC 차(공시 기여): {dl.mean():+.4f} (짝 t {dl.mean() / dl.std() * np.sqrt(len(dl)):.2f}, {len(dl)}개)")
rows.append({"설정": "IC 차 공시 기여", "IC": dl.mean(), "IC t": dl.mean() / dl.std() * np.sqrt(len(dl)), "시도 수에 셈": False})
p(f"채택: {keep}")
pd.to_pickle(dict(cfg=cfg, keep=keep, kinds=kinds, KC=KC, W63=W63), S.WORK / "cfg_r2.pkl")
pd.DataFrame(rows).to_csv(S.OUT / "3_시도.csv", index=False, encoding="utf-8-sig")
p(f"끝 {time.time() - t0:.0f}초")
