# -*- coding: utf-8 -*-
"""최종 실행(보완 3)
① 칼만 잡음 5일 평균을 −1일·−5일 반전 5일 평균 둘 다로 통제
② 연도별 비용 전 롱숏, 2000~2012 / 2013~2019 / 2020~2026
③ 손익분기 편도 비용(bp)
④ 5거래일마다 리밸런싱(그 사이 보유) → 비용 뒤
⑤ BRAIN 근사식(칼만 대신 5일·10일 단순평균과의 차이) — 미국·한국
⑥ 최종 표(볼린저·듀얼 원래 vs 칼만 연도별) + 차트 5장
출력: results/4_*.csv, charts/*.png
"""
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import dn_lib as L
import importlib.util  # noqa: E402
# dual_momentum 폴더에도 step3_round2.py 가 있어(sys.path 앞쪽) 이 폴더 파일을 경로로 직접 불러옴
_sp = importlib.util.spec_from_file_location("dn_step3", L.HERE / "step3_round2.py")
_m3 = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(_m3)
xs2, summ = _m3.xs2, _m3.summ

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
B, E = L.B, L.E
t0 = time.time()
PER = [("2000~2012", None, "2013-01-01"), ("2013~2019", "2013-01-01", "2020-01-01"), ("2020~2026", "2020-01-01", None)]


def hold_k(alpha, k=5):
    """k 거래일마다 신호를 새로 읽고 그 사이에는 그대로 둠(리밸런싱 주기 k)"""
    a = alpha.copy()
    keep = np.arange(len(a)) % k == 0
    a.iloc[~keep] = np.nan
    return a.ffill(limit=k - 1)


rows1, rows2, rows3, rows4, rows5, yr_ls = [], [], [], [], [], {}
for name in ["KR", "US"]:
    mk = L.market(name)
    cost = mk["cost"]
    U = mk["U"]
    LC = np.log(mk["C"].ffill().astype("float64"))
    vol = mk["R"].astype("float64").rolling(20, min_periods=15).std()
    kal = L.denoised(mk, "kalman", lam=0.1)
    nz = -(LC - np.log(kal.astype("float64"))) / vol
    cand = nz.rolling(5, min_periods=5).mean()
    r1a = (-(LC - LC.shift(1)) / vol).rolling(5, min_periods=5).mean()
    r5a = (-(LC - LC.shift(5)) / (vol * np.sqrt(5))).rolling(5, min_periods=5).mean()
    m = U & cand.notna() & r1a.notna() & r5a.notna()
    # ① 두 반전 동시 통제
    res2 = L.resid(L.resid(cand, r1a, m), r5a, m)
    for lab, a in [("칼만 잡음 5일 평균", cand), ("−1일 반전 5일 평균으로 설명 안 되는 부분", L.resid(cand, r1a, m)),
                   ("−1일·−5일 반전 5일 평균 둘 다로 설명 안 되는 부분", res2)]:
        df = xs2(mk, a)
        for pl, a_, b_ in [("전체", None, None)] + PER:
            s = summ(df, cost, start=None if a_ is None else pd.Timestamp(a_), end=None if b_ is None else pd.Timestamp(b_))
            s.update({"시장": name, "신호": lab, "구간": pl})
            rows1.append(s)
    # ② 연도별 (비용 전 롱숏, 롱온리)
    df = xs2(mk, cand)
    yr_ls[f"{name} 롱숏(비용 전)"] = df["ls"].groupby(df.index.year).sum()
    yr_ls[f"{name} 롱온리(비용 전)"] = df["lo"].groupby(df.index.year).sum()
    pd.to_pickle(df, L.WORK / f"cand_{name}.pkl")
    # ③ 손익분기 편도 비용
    for pl, a_, b_ in [("전체", None, None)] + PER:
        d = df
        if a_ is not None:
            d = d[d.index >= a_]
        if b_ is not None:
            d = d[d.index < b_]
        rows3.append({"시장": name, "구간": pl, "롱숏 손익분기 편도(bp)": d["ls"].mean() / (2 * (d["tv_t"] + d["tv_b"]).mean()) * 1e4,
                      "롱온리 손익분기 편도(bp)": d["lo"].mean() / (2 * d["tv_t"].mean()) * 1e4, "실제 편도 가정(bp)": cost * 1e4})
    # ④ 5거래일마다 리밸런싱
    for k in [1, 5, 10, 21]:
        for lab, a in [("칼만 잡음 5일 평균", cand), ("−5일 반전 5일 평균", r5a)]:
            d = xs2(mk, hold_k(a, k) if k > 1 else a)
            for pl, kw in [("전체", {}), ("2013~", dict(start=pd.Timestamp("2013-01-01")))]:
                s = summ(d, cost, **kw)
                s.update({"시장": name, "신호": lab, "리밸런싱(거래일)": k, "구간": pl})
                rows4.append(s)
    print(name, "①~④ 끝", round(time.time() - t0), flush=True)
    # ⑤ BRAIN 근사식: noise ≈ (log close − ts_mean(log close, n)) / ts_std_dev(returns, 20)
    for n in [3, 5, 10]:
        px = -(LC - LC.rolling(n, min_periods=n).mean()) / vol
        a = px.rolling(5, min_periods=5).mean()
        mm = U & a.notna() & cand.notna()
        c = a.where(mm).corrwith(cand.where(mm), axis=1).mean()
        d = xs2(mk, a)
        s = summ(d, cost)
        s2 = summ(d, cost, start=pd.Timestamp("2013-01-01"))
        rows5.append({"시장": name, "근사식": f"−ts_mean((log close − ts_mean(log close, {n})) / ts_std_dev(returns, 20), 5)",
                      "칼만 신호와 상관": c, "롱숏 bp": s["롱숏 일평균 bp"], "롱숏 t": s["롱숏 t"], "2013~ 롱숏 bp": s2["롱숏 일평균 bp"],
                      "2013~ t": s2["롱숏 t"], "상위 하루 회전율": s["상위 하루 회전율"]})
    print(name, "⑤ 끝", round(time.time() - t0), flush=True)

R1 = pd.DataFrame(rows1); R1.to_csv(L.OUT / "4_두반전통제.csv", index=False, encoding="utf-8-sig")
YR = pd.DataFrame(yr_ls); YR.to_csv(L.OUT / "4_후보_연도별.csv", encoding="utf-8-sig")
R3 = pd.DataFrame(rows3); R3.to_csv(L.OUT / "4_손익분기비용.csv", index=False, encoding="utf-8-sig")
R4 = pd.DataFrame(rows4); R4.to_csv(L.OUT / "4_리밸런싱주기.csv", index=False, encoding="utf-8-sig")
R5 = pd.DataFrame(rows5); R5.to_csv(L.OUT / "4_BRAIN근사.csv", index=False, encoding="utf-8-sig")

# ⑥ 최종 표: 볼린저·듀얼 원래 vs 칼만 연도별 (1회차 수익 재사용)
rets = pd.read_pickle(L.WORK / "rets1.pkl")
keys = ["KR|bb|raw", "KR|bb|kalman", "KR|dm|S4 상위20%|raw", "KR|dm|S4 상위20%|kalman", "KR|ew",
        "US|bb|raw", "US|bb|kalman", "US|dm|S4 상위20%|raw", "US|dm|S4 상위20%|kalman", "US|ew"]
yr = E.yearly({k: rets[k] for k in keys})
for name in ["KR", "US"]:
    mk = L.market(name)
    b = mk["bench"].loc[rets[f"{name}|bb|raw"].index[0]:]
    yr[f"{name}|{mk['bench_name']}"] = (1 + b).groupby(b.index.year).prod() - 1
yr.to_csv(L.OUT / "4_최종_연도별.csv", encoding="utf-8-sig")

pd.set_option("display.width", 320); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 60)
sh = ["시장", "신호", "구간", "롱숏 일평균 bp", "롱숏 t", "롱숏 비용 뒤 연율", "롱온리(상위−동일가중) 일평균 bp", "롱온리(상위−동일가중) t", "롱온리(상위−동일가중) 비용 뒤 연율", "상위 하루 회전율"]
print(R1[sh].round(3).to_string())
print((YR * 100).round(1).to_string())
print(R3.round(2).to_string())
print(R4[["시장", "신호", "리밸런싱(거래일)", "구간"] + sh[3:]].round(3).to_string())
print(R5.round(3).to_string())
print((yr * 100).round(1).to_string())

# ---------------------------------------------------------------- 차트
# 1) 잡음 제거 예시: 한국 삼성전자 2020-01~2020-06, 미국 표본 종목
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, name, code, a, b in [(axes[0], "KR", "005930", "2020-01-01", "2020-06-30"), (axes[1], "US", "AAPL", "2020-01-01", "2020-06-30")]:
    mk = L.market(name)
    if code not in mk["C"].columns:
        code = mk["C"].loc[a:b].notna().sum().idxmax()
    C = mk["C"][code].loc[a:b]
    ax.plot(C.index, C, color="#999999", lw=1.0, label="실제 종가")
    for meth, kw, lab, col in [("med5", {}, "5일 중앙값", "#2e75b6"), ("kalman", {"lam": 0.1}, "칼만(한쪽)", "#c00000"),
                               ("wave", {}, "웨이블릿(한쪽)", "#548235"), ("wave2s", {}, "웨이블릿 양쪽(미래정보)", "#7030a0")]:
        P = L.denoised(mk, meth, **kw)[code].loc[a:b]
        ax.plot(P.index, P, lw=1.3, label=lab, color=col, ls="--" if meth == "wave2s" else "-")
    ax.set_title(f"{'한국' if name == 'KR' else '미국'} {code} 2020년 상반기")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(L.CHART / "1_잡음제거_예시.png", dpi=150)
plt.close(fig)

# 2) 누적: 볼린저·듀얼 S4 원래 vs 칼만
fig, axes = plt.subplots(2, 2, figsize=(12, 7))
for i, name in enumerate(["KR", "US"]):
    mk = L.market(name)
    for j, (kind, lab) in enumerate([("bb", "볼린저 하단 되돌림"), ("dm|S4 상위20%", "듀얼 모멘텀 S4")]):
        ax = axes[i, j]
        for meth, l2, col in [("raw", "원래 가격", "#1f4e79"), ("kalman", "칼만 정제 가격", "#c00000")]:
            r = rets[f"{name}|{kind}|{meth}"]
            ax.plot(r.index, np.log10((1 + r).cumprod()), label=l2, color=col, lw=1.2)
        b = mk["bench"].loc[r.index]
        ax.plot(b.index, np.log10((1 + b).cumprod()), label=mk["bench_name"], color="#999999", lw=1.0)
        ax.set_title(f"{'한국' if name == 'KR' else '미국(생존편향 있음)'} · {lab}")
        ax.set_ylabel("누적 가치(log10)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(L.CHART / "2_누적_원래vs칼만.png", dpi=150)
plt.close(fig)

# 3) 잡음 되돌림 후보 누적 롱숏(비용 전·후)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, name in zip(axes, ["KR", "US"]):
    d = pd.read_pickle(L.WORK / f"cand_{name}.pkl")
    c = 0.0025 if name == "KR" else 0.001
    ax.plot(d.index, d["ls"].cumsum(), label="롱숏 비용 전", color="#1f4e79")
    ax.plot(d.index, (d["ls"] - (d["tv_t"] + d["tv_b"]) * 2 * c).cumsum(), label="롱숏 비용 뒤", color="#c00000")
    ax.plot(d.index, d["lo"].cumsum(), label="상위 10% − 동일가중 비용 전", color="#548235")
    ax.plot(d.index, (d["lo"] - d["tv_t"] * 2 * c).cumsum(), label="상위 10% − 동일가중 비용 뒤", color="#ed7d31")
    ax.axvline(pd.Timestamp("2013-01-01"), color="#999999", ls=":")
    ax.set_title(f"{'한국' if name == 'KR' else '미국'} · 칼만 잡음 되돌림 5일 평균 (누적 합)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(L.CHART / "3_잡음되돌림_누적.png", dpi=150)
plt.close(fig)

# 4) 미래정보 시연: 양쪽 웨이블릿 늦추기
W7 = pd.read_csv(L.OUT / "2_양쪽웨이블릿_늦추기.csv")
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, col, ttl in [(axes[0], "볼린저 t", "볼린저 −z 매일 순위 t값"), (axes[1], "잡음 되돌림 t", "잡음 되돌림 매일 순위 t값")]:
    for name, c in [("KR", "#1f4e79"), ("US", "#c00000")]:
        x = W7[W7["시장"] == name]
        ax.plot(x["늦춘 날"].astype(str), x[col], marker="o", label="한국" if name == "KR" else "미국", color=c)
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xlabel("양쪽 웨이블릿 정제가를 늦춰 쓴 날 수")
    ax.set_title(ttl)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(L.CHART / "4_미래정보_시연.png", dpi=150)
plt.close(fig)

# 5) 정제 강도(lam) vs 신호
P2 = pd.read_csv(L.OUT / "2_파라미터.csv")
P2 = P2[P2["방법"].str.startswith("kalman")]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, name in zip(axes, ["KR", "US"]):
    x = P2[P2["시장"] == name]
    lab = x["방법"].str.replace("kalman lam=", "lam ")
    ax.plot(lab, x["볼린저 횡단면 t"], marker="o", label="볼린저 −z t", color="#1f4e79")
    ax.plot(lab, x["잡음 되돌림 t"], marker="o", label="잡음 되돌림 t", color="#c00000")
    ax2 = ax.twinx()
    ax2.plot(lab, x["잡음 되돌림 회전율"] * 100, marker="s", ls="--", color="#999999", label="잡음 되돌림 하루 회전율(%)")
    ax.set_title(f"{'한국' if name == 'KR' else '미국'} · 칼만 정제 강도(작을수록 매끈)")
    ax.legend(fontsize=7, loc="upper left")
    ax2.legend(fontsize=7, loc="upper right")
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(L.CHART / "5_정제강도.png", dpi=150)
plt.close(fig)
print("총", round(time.time() - t0), "초")
