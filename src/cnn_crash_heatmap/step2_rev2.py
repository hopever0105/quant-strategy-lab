# -*- coding: utf-8 -*-
"""
보완 2 (보완 1 결과를 보고 고친 것 전부) - 기준: 다음 날 체결, 편도 0.05%, 현금 이자
 A) 같은 변동성 수준 안에서 CNN이 급락을 가르는지(20일 변동성 3분위 안 AUC) - '다른 자산 정보'가 남는지 마지막 확인
 B) 비중 조절: 넣고/빼기 대신 변동성 맞춤(목표 연 12%, 최대 1배) / VIX 맞춤 / CNN 순위로 줄이기
 C) 문턱 주변값: 분위 0.7·0.8·0.9 (20일 변동성·VIX·CNN), 이동평균 150·200·250일
 D) 재진입 지연: 위험이 낮아진 뒤 5일 연속 낮을 때만 다시 사기 (잦은 들락날락 줄이기)
 E) 정답 바꾸기: '10일 안 −5%' CNN(시드 3), 2010년부터 예측(시드 3) - CNN이 다른 정답·기간에선 나은지
 F) 블록 부트스트랩(63일 블록, 2,000번) 샤프 차이
"""
import os
import sys
import pickle

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hm_lib as H

out = []


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    out.append(s)


px = H.load_px()
D = H.build(px)
X, y, has_y, dates, ret = D["X"], D["y"], D["has_y"], D["dates"], D["ret"]
spy_ret = ret["SPY"]


def load_runs(name, seeds):
    r = {}
    for s in seeds:
        p = os.path.join(H.WORK, f"cnn_{name}_s{s}.pkl")
        if os.path.exists(p):
            r[s] = pickle.load(open(p, "rb"))
    return r


runs = load_runs("base", [42, 43, 44, 45, 46])
cnn = pd.DataFrame({s: r["prob"] for s, r in runs.items()}).rank(pct=True).mean(axis=1)
test = dates[cnn.notna().values]
idx = np.isin(dates, test)
mask = idx & has_y
cash = H.cash_daily(test)
vol20 = spy_ret.rolling(20).std().reindex(dates)
vix = H.load_vix(dates)


def hi_q(sc, q=0.8):
    s = pd.Series(np.asarray(sc, dtype=float), index=dates)
    return (s > s.expanding(250).quantile(q).shift(1)).values


def ma_above(n):
    return (px["SPY"] > px["SPY"].rolling(n).mean()).reindex(dates).fillna(False).values


rows, rets = {}, {}


def add(name, hold, cost=0.0005):
    h = np.asarray(hold, dtype=float)
    r, inm, ntr = H.bt(h[idx], spy_ret, test, cost=cost, delay=1, cash=cash)
    rets[name] = r
    st = H.perf(r)
    st["평균 비중"] = inm
    st["매매 횟수"] = ntr
    rows[name] = st
    return r


# A) 변동성 3분위 안 AUC
P("[A) 같은 변동성 수준 안 CNN 급락 AUC] (20일 변동성을 그날 전까지 확장 창 분위로 3등분)")
vq = pd.Series(vol20.values, index=dates).expanding(250).rank(pct=True).shift(1).values
arow = {}
for lab, lo, hi in (("낮음(하위 1/3)", 0, 1 / 3), ("중간", 1 / 3, 2 / 3), ("높음(상위 1/3)", 2 / 3, 1.01)):
    mk = mask & (vq >= lo) & (vq < hi)
    arow[lab] = {"날 수": int(mk.sum()), "급락 비율": y[mk].mean(), "CNN AUC": roc_auc_score(y[mk], cnn.values[mk]),
                 "20일 변동성 AUC": roc_auc_score(y[mk], vol20.values[mk]), "VIX AUC": roc_auc_score(y[mk], vix.values[mk])}
at = pd.DataFrame(arow).T
at.index.name = "변동성 구간"
at.to_csv(os.path.join(H.RES, "2_rev2_A_구간별AUC.csv"), encoding="utf-8-sig")
P(H.md_table(at, pct_cols=("급락 비율",)))

# 기준
ones = np.ones(len(dates))
above = ma_above(200)
add("SPY 보유", ones)
add("200일선 위에서만", above)
add("20일 변동성 낮을 때만(q0.8)", ~hi_q(vol20))
add("200일선 + CNN(표본 밖 q0.8)", above & ~hi_q(cnn))

# B) 비중 조절
ann = vol20 * np.sqrt(252)
w_vt = np.clip(0.12 / ann, 0, 1).fillna(0).values
add("변동성 맞춤(목표 12%, 최대 1배)", w_vt)
w_vix = np.clip(16.0 / vix, 0, 1).fillna(0).values
add("VIX 맞춤(16/VIX, 최대 1배)", w_vix)
cnn_pct = pd.Series(cnn.values, index=dates).expanding(250).rank(pct=True).shift(1).fillna(0.5).values
add("CNN 순위로 줄이기(1 − 위험 백분위의 절반)", 1 - 0.5 * cnn_pct)
add("변동성 맞춤 + 200일선", w_vt * above)
add("변동성 맞춤 x CNN 줄이기", w_vt * (1 - 0.5 * cnn_pct))

# C) 문턱·이동평균 주변값
crow = {}
for q in (0.7, 0.8, 0.9):
    for lab, sc in (("20일 변동성", vol20), ("VIX", vix), ("CNN", cnn)):
        r = add(f"{lab} 낮을 때만(q{q})", ~hi_q(sc, q))
        r2 = add(f"200일선 + {lab}(q{q})", above & ~hi_q(sc, q))
        crow[(lab, q)] = {"단독 샤프": H.perf(r)["샤프"], "단독 MDD": H.perf(r)["MDD"], "200일선과 함께 샤프": H.perf(r2)["샤프"], "200일선과 함께 MDD": H.perf(r2)["MDD"]}
for n in (150, 250):
    add(f"{n}일선 위에서만", ma_above(n))
    add(f"{n}일선 + 20일 변동성(q0.8)", ma_above(n) & ~hi_q(vol20))
ct = pd.DataFrame(crow).T
ct.index.names = ["지표", "분위"]
ct.to_csv(os.path.join(H.RES, "2_rev2_C_문턱주변값.csv"), encoding="utf-8-sig")
ctt = ct.reset_index()
ctt.index = ctt["지표"] + " q" + ctt["분위"].astype(str)
ctt = ctt.drop(columns=["지표", "분위"])
ctt.index.name = "지표 · 분위"
P("\n[C) 문턱 주변값] (다음 날 체결)")
P(H.md_table(ctt, pct_cols=("단독 MDD", "200일선과 함께 MDD")))


# D) 재진입 지연
def delay_reentry(hi_sig, n=5):
    lo = (~hi_sig).astype(int)
    run = pd.Series(lo).groupby((lo == 0).cumsum()).cumsum().values   # 연속 '낮음' 날 수
    return run >= n


for n in (3, 5, 10):
    add(f"20일 변동성(q0.8) · 재진입 {n}일 대기", delay_reentry(hi_q(vol20), n))
    add(f"200일선 + CNN(q0.8) · 재진입 {n}일 대기", above & delay_reentry(hi_q(cnn), n))

# E) 다른 정답·기간 CNN
P("\n[E) 정답·기간 바꾼 CNN]")
erow = {}
for name, lab in (("m5h10", "10일 안 −5% 정답"), ("s2010", "2010년부터 예측")):
    rr = load_runs(name, [42, 43, 44])
    if not rr:
        P(f"  {lab}: 예측 없음(건너뜀)")
        continue
    c = rr[list(rr)[0]]["cfg"]
    De = H.build(px, c["target"], c["horizon"], c["drop"])
    pe = pd.DataFrame({s: r["prob"] for s, r in rr.items()}).rank(pct=True).mean(axis=1)
    mk = pe.notna().values & De["has_y"]
    v20 = vol20.reindex(De["dates"]).values
    vx = vix.reindex(De["dates"]).values
    erow[lab] = {"시드 수": len(rr), "날 수": int(mk.sum()), "급락 비율": De["y"][mk].mean(), "CNN AUC": roc_auc_score(De["y"][mk], pe.values[mk]),
                 "시드별 AUC 평균": np.mean([roc_auc_score(De["y"][mk], r["prob"].values[mk]) for r in rr.values()]),
                 "20일 변동성 AUC": roc_auc_score(De["y"][mk], v20[mk]), "VIX AUC": roc_auc_score(De["y"][mk], vx[mk])}
    if name == "s2010":
        te2 = De["dates"][pe.notna().values]
        id2 = np.isin(dates, te2)
        s_ = pd.Series(pe.reindex(dates).values, index=dates)
        h2 = (s_ > s_.expanding(250).quantile(0.8).shift(1)).values
        for nm, hold in (("2010~ 200일선 위에서만", above), ("2010~ 200일선 + CNN", above & ~h2), ("2010~ 20일 변동성 낮을 때만", ~hi_q(vol20)), ("2010~ SPY 보유", ones)):
            r, inm, ntr = H.bt(np.asarray(hold, float)[id2], spy_ret, te2, cost=0.0005, delay=1, cash=H.cash_daily(te2))
            rets[nm] = r
            rows[nm] = {**H.perf(r), "평균 비중": inm, "매매 횟수": ntr}
et = pd.DataFrame(erow).T
et.index.name = "설정"
et.to_csv(os.path.join(H.RES, "2_rev2_E_정답기간.csv"), encoding="utf-8-sig")
if len(et):
    P(H.md_table(et, pct_cols=("급락 비율",)))

tab = pd.DataFrame(rows).T
tab.index.name = "전략 (다음 날 체결, 편도 0.05%, 현금 이자)"
for k in tab.index:
    if k.startswith("2010~"):
        continue
    tab.loc[k, "SPY 대비 연초과"], tab.loc[k, "SPY 대비 t"] = H.diff_t(rets[k], rets["SPY 보유"])
    tab.loc[k, "200일선 대비 연초과"], tab.loc[k, "200일선 대비 t"] = H.diff_t(rets[k], rets["200일선 위에서만"])
tab = tab.sort_values("샤프", ascending=False)
tab.to_csv(os.path.join(H.RES, "2_rev2_성과.csv"), encoding="utf-8-sig")
pd.DataFrame(rets).to_csv(os.path.join(H.RES, "2_rev2_일수익.csv"), encoding="utf-8-sig")
P("\n[보완 2 성과] (샤프 높은 순)")
P(H.md_table(tab[["CAGR", "변동성", "샤프", "MDD", "평균 비중", "매매 횟수", "SPY 대비 연초과", "SPY 대비 t", "200일선 대비 연초과", "200일선 대비 t"]],
             pct_cols=("CAGR", "변동성", "MDD", "평균 비중", "SPY 대비 연초과", "200일선 대비 연초과"), digits=3))

# F) 블록 부트스트랩
rng = np.random.default_rng(5)


def boot(a, b, n=2000, block=63):
    df = pd.concat([a, b], axis=1).dropna().values
    T = len(df)
    nb = int(np.ceil(T / block))
    o = []
    for _ in range(n):
        st = rng.integers(0, T - block + 1, nb)
        ix = np.concatenate([np.arange(s, s + block) for s in st])[:T]
        x = df[ix]
        sh = x.mean(axis=0) / x.std(axis=0, ddof=1) * np.sqrt(252)
        o.append(sh[0] - sh[1])
    o = np.array(o)
    return np.percentile(o, 2.5), np.percentile(o, 97.5), float((o > 0).mean())


P("\n[F) 블록 부트스트랩] 63일 블록 2,000번, 샤프 차이")
frow = {}
for a, b in (("20일 변동성 낮을 때만(q0.8)", "200일선 위에서만"), ("20일 변동성 낮을 때만(q0.8)", "SPY 보유"), ("200일선 위에서만", "SPY 보유"),
             ("200일선 + CNN(표본 밖 q0.8)", "200일선 위에서만"), ("변동성 맞춤(목표 12%, 최대 1배)", "SPY 보유"), ("변동성 맞춤 x CNN 줄이기", "변동성 맞춤(목표 12%, 최대 1배)")):
    lo, hi_, p_ = boot(rets[a], rets[b])
    frow[f"{a} − {b}"] = {"샤프 차이": H.perf(rets[a])["샤프"] - H.perf(rets[b])["샤프"], "95% 하한": lo, "95% 상한": hi_, "차이>0 비율": p_}
ft = pd.DataFrame(frow).T
ft.index.name = "비교"
ft.to_csv(os.path.join(H.RES, "2_rev2_F_부트스트랩.csv"), encoding="utf-8-sig")
P(H.md_table(ft, pct_cols=("차이>0 비율",)))

yk = ["SPY 보유", "200일선 위에서만", "20일 변동성 낮을 때만(q0.8)", "변동성 맞춤(목표 12%, 최대 1배)", "변동성 맞춤 x CNN 줄이기", "200일선 + CNN(표본 밖 q0.8)", "20일 변동성(q0.8) · 재진입 5일 대기"]
yt = H.yearly({k: rets[k] for k in yk})
yt.to_csv(os.path.join(H.RES, "2_rev2_연도별.csv"), encoding="utf-8-sig")
P("\n[연도별]\n" + H.md_table(yt, pct_cols="all"))
with open(os.path.join(H.RES, "2_rev2_console.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(out))
print("[완료]")
