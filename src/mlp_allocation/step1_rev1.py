# -*- coding: utf-8 -*-
"""
보완 1 (기본 결과를 보고 고친 것 전부)
 1) 동점 처리: 앙상블 점수(순위 합)는 동점이 잦아 CSV 1비트 차이로도 샤프가 0.03 바뀜 -> 경계 동점은 비중을 똑같이 나눔
 2) 다음 날 진입: 월말 종가 신호 -> 다음 거래일 종가 체결 (미래정보 규칙). 원본은 신호 종가 = 체결 종가
 3) 시드 잡음: MLP 기본·순위정답을 시드 10개로 따로 학습 -> 시드 1개짜리 결과의 흩어짐, 10개 평균
 4) 선형 대조: 같은 특성으로 릿지 회귀 -> 신경망(비선형)이 더해 주는 게 있는지
 5) 무작위 대조: 고를 수 있는 자산 중 무작위 3개 x 1,000번 (매달 / 3개월 보유) -> 백분위
 6) 비용 2배(0.20%)
 7) 요인 노출 표(주식·규모·가치·모멘텀·채권·원자재·금)
입력: work/wf_base_s42~51.pkl, work/wf_rank_s42~51.pkl (wf_worker.py), 1-3 점수패널(비교용)
"""
import os
import sys
import glob
import json

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ma_lib as L

out = []


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    out.append(s)


px = L.load_px()
pm = L.month_index(px)
nxt = pd.Series(pm.index[1:], index=pm.index[:-1])
fwd0 = L.fwd_returns(px, 0)
fwd1 = L.fwd_returns(px, 1)
panel, xmac, xid = L.build_panel(px, fwd0)
SEEDS = list(range(42, 52))

# ---------------- 예측 모으기
def load_seeds(model):
    d = {}
    for s in SEEDS:
        p = os.path.join(L.WORK, f"wf_{model}_s{s}.pkl")
        if os.path.exists(p):
            d[s] = pd.read_pickle(p).iloc[:, 0]
    return pd.DataFrame(d)


pb = load_seeds("base")
pr = load_seeds("rank")
P(f"[예측] MLP 기본 시드 {pb.shape[1]}개, 순위정답 시드 {pr.shape[1]}개, 표본 {len(pb)}개 ({pb.index.get_level_values('date').min().date()}~{pb.index.get_level_values('date').max().date()})")
old = pd.read_csv(os.path.join(L.OLD13, "점수패널.csv"), parse_dates=["date"], float_precision="round_trip").set_index(["date", "asset"]).sort_index()
m3 = pb[[42, 43, 44]].mean(axis=1)
j = pd.concat([m3, old["p_MLP 기본"]], axis=1).dropna()
P(f"[재현] 새로 학습한 시드 42·43·44 평균 vs 1-3 예측: 상관 {j.corr().iloc[0, 1]:.4f}, 최대 차이 {np.abs(j.iloc[:, 0] - j.iloc[:, 1]).max():.4f} (TensorFlow 버전·스레드가 달라 완전히 같지 않을 수 있음)")

# 릿지 (빠름, 시드 없음)
rb = L.walk_forward(panel, L.XBASE, "target", [0], 2005, kind="ridge", cache_name="ridge_base").iloc[:, 0]
rr = L.walk_forward(panel, L.XBASE, "target_rank", [0], 2005, kind="ridge", cache_name="ridge_rank").iloc[:, 0]

idx = pb.index
base = pd.DataFrame(index=idx)
base["ret12"] = panel["ret12"].reindex(idx)
sc = {}
sc["MLP 기본(10시드)"] = L.xs_rank(pb.mean(axis=1))
sc["MLP 순위정답(10시드)"] = L.xs_rank(pr.mean(axis=1))
sc["릿지 기본"] = L.xs_rank(rb.reindex(idx))
sc["릿지 순위정답"] = L.xs_rank(rr.reindex(idx))
sc["모멘텀"] = L.xs_rank(base["ret12"])
sc["앙상블(MLP기본10+모멘텀)"] = sc["MLP 기본(10시드)"] + sc["모멘텀"]
sc["앙상블(MLP순위10+모멘텀)"] = sc["MLP 순위정답(10시드)"] + sc["모멘텀"]
sc["앙상블(릿지기본+모멘텀)"] = sc["릿지 기본"] + sc["모멘텀"]
sc["앙상블(MLP기본 1-3예측+모멘텀)"] = old["r_MLP 기본"].reindex(idx) + sc["모멘텀"]
avail = base["ret12"].notna().unstack("asset").reindex(columns=L.ASSETS)

dg = L.load_macro_daily(["DGS3MO"])["DGS3MO"].ffill()
cash_m = L.month_end(dg).reindex(pm.index).ffill() / 100 / 12


def run(w, fwd, cost):
    r, to, tos = L.port(w, fwd, cost=cost, cash_m=cash_m, next_idx=nxt)
    return r, to


def rules(score, tie=True):
    w1 = L.w_topk_tie(score, 3, tie_split=tie)
    return {"매달": w1, "3개월보유": L.w_hold(w1, 3)}


# ---------------- 1) 동점 처리 효과 (원래 체결)
P("\n[1) 동점 처리] 앙상블(1-3 예측+모멘텀): 앞 자산 먼저 vs 동점 나눔")
for tie in (False, True):
    for rn, w in rules(sc["앙상블(MLP기본 1-3예측+모멘텀)"], tie).items():
        r, to = run(w, fwd0, 0.001)
        P(f"  {'동점 나눔' if tie else '앞 자산 먼저'} · {rn}: 샤프 {L.perf(r)['샤프']:.3f}, CAGR {L.perf(r)['CAGR'] * 100:.2f}%, 회전율 {to * 100:.1f}%")
n_tie = 0
S = sc["앙상블(MLP기본 1-3예측+모멘텀)"].unstack("asset")
for _, row in S.iterrows():
    v = row.dropna().sort_values(ascending=False).values
    if len(v) > 3 and abs(v[2] - v[3]) < 1e-9:
        n_tie += 1
P(f"  3등과 4등 점수가 같은 달: {n_tie} / {len(S)}개월 ({n_tie / len(S) * 100:.1f}%)")

# ---------------- 2)~6) 전체 표: 점수 x 규칙 x 체결(원래/다음 날) x 비용(0.10/0.20)
rows = {}
rets = {}
for sname, s in sc.items():
    for rn, w in rules(s).items():
        for fn, fw in (("월말체결", fwd0), ("다음날체결", fwd1)):
            for c in (0.001, 0.002):
                r, to = run(w, fw, c)
                key = f"{sname} · {rn} · {fn} · 비용{c * 100:.2f}%"
                rets[key] = r
                st = L.perf(r)
                st["월평균 회전율"] = to
                rows[key] = st
ew_w = L.w_ew(avail.index, avail)
for fn, fw in (("월말체결", fwd0), ("다음날체결", fwd1)):
    for c in (0.001, 0.002):
        r, to = run(ew_w, fw, c)
        key = f"10개 같은 비중 · {fn} · 비용{c * 100:.2f}%"
        rets[key] = r
        st = L.perf(r)
        st["월평균 회전율"] = to
        rows[key] = st
    wspy = pd.DataFrame(0.0, index=avail.index, columns=L.ASSETS)
    wspy["SPY"] = 1.0
    r, to = run(wspy, fw, 0.001)
    rets[f"SPY 보유 · {fn}"] = r
    rows[f"SPY 보유 · {fn}"] = {**L.perf(r), "월평균 회전율": 0.0}
tab = pd.DataFrame(rows).T
tab.index.name = "점수 · 규칙 · 체결 · 비용"

# 벤치마크 대비 (같은 체결·비용의 같은 비중·모멘텀 매달)
ff = L.ff_monthly()
X = pd.DataFrame({"주식(Mkt-RF)": ff["Mkt-RF"], "규모(SMB)": ff["SMB"], "가치(HML)": ff["HML"], "모멘텀(MOM)": ff["Mom"],
                  "채권(IEF-RF)": L.month_end(px["IEF"]).pct_change() - ff["RF"],
                  "원자재(DBC-RF)": L.month_end(px["DBC"]).pct_change() - ff["RF"],
                  "금(GLD-RF)": L.month_end(px["GLD"]).pct_change() - ff["RF"]})
for key in tab.index:
    parts = key.split(" · ")
    if key.startswith("SPY"):
        continue
    fn, cst = parts[-2], parts[-1]
    ew_r = rets[f"10개 같은 비중 · {fn} · {cst}"]
    mo_r = rets[f"모멘텀 · 매달 · {fn} · {cst}"]
    tab.loc[key, "같은비중 대비 연초과"], tab.loc[key, "같은비중 대비 t"] = L.diff_t(rets[key], ew_r)
    tab.loc[key, "모멘텀(매달) 대비 연초과"], tab.loc[key, "모멘텀(매달) 대비 t"] = L.diff_t(rets[key], mo_r)
    if fn == "다음날체결" and cst == "비용0.10%":
        a, t, cf, tv, r2, n = L.reg_alpha(rets[key] - ff["RF"].reindex(rets[key].index), X)
        tab.loc[key, "7요인 알파"], tab.loc[key, "7요인 알파 t"] = a, t
tab.to_csv(os.path.join(L.RES, "1_rev1_성과전체.csv"), encoding="utf-8-sig")
pd.DataFrame(rets).to_csv(os.path.join(L.RES, "1_rev1_월수익.csv"), encoding="utf-8-sig")

show = tab[[("다음날체결" in i and "비용0.10%" in i) or i.startswith("SPY 보유 · 다음날") for i in tab.index]].sort_values("샤프", ascending=False)
P("\n[보완 1 성과] 다음 날 체결, 비용 0.10%, 동점 나눔, 현금 0 (샤프 높은 순)")
P(L.md_table(show[["CAGR", "변동성", "샤프", "MDD", "월평균 회전율", "같은비중 대비 연초과", "같은비중 대비 t", "모멘텀(매달) 대비 연초과", "모멘텀(매달) 대비 t", "7요인 알파", "7요인 알파 t"]],
             pct_cols=("CAGR", "변동성", "MDD", "월평균 회전율", "같은비중 대비 연초과", "모멘텀(매달) 대비 연초과", "7요인 알파"), digits=2))

P("\n[체결 시점·비용 영향] 주요 조합 샤프")
keys = ["앙상블(MLP기본10+모멘텀) · 3개월보유", "앙상블(MLP기본10+모멘텀) · 매달", "MLP 기본(10시드) · 매달", "릿지 기본 · 매달", "앙상블(릿지기본+모멘텀) · 3개월보유", "모멘텀 · 매달", "모멘텀 · 3개월보유"]
for k in keys:
    P("  " + k + ": " + " / ".join(f"{fn}·{c}: {tab.loc[f'{k} · {fn} · 비용{c}', '샤프']:.3f}" for fn in ("월말체결", "다음날체결") for c in ("0.10%", "0.20%")))

# ---------------- 3) 시드 잡음
P("\n[3) 시드 잡음] 시드 1개로만 학습했을 때 (다음 날 체결, 비용 0.10%)")
seed_rows = {}
for s in pb.columns:
    one = L.xs_rank(pb[s])
    for rn, w in rules(one).items():
        r, _ = run(w, fwd1, 0.001)
        seed_rows.setdefault(f"MLP 기본 · {rn}", []).append(L.perf(r)["샤프"])
    for rn, w in rules(one + sc["모멘텀"]).items():
        r, _ = run(w, fwd1, 0.001)
        seed_rows.setdefault(f"앙상블(MLP기본 1시드+모멘텀) · {rn}", []).append(L.perf(r)["샤프"])
for s in pr.columns:
    one = L.xs_rank(pr[s])
    for rn, w in rules(one).items():
        r, _ = run(w, fwd1, 0.001)
        seed_rows.setdefault(f"MLP 순위정답 · {rn}", []).append(L.perf(r)["샤프"])
seed_tab = pd.DataFrame({k: {"시드 수": len(v), "샤프 평균": np.mean(v), "샤프 표준편차": np.std(v, ddof=1), "최소": np.min(v), "최대": np.max(v)} for k, v in seed_rows.items()}).T
seed_tab.index.name = "점수 · 규칙 (시드 1개)"
P(L.md_table(seed_tab))
seed_tab.to_csv(os.path.join(L.RES, "1_rev1_시드잡음.csv"), encoding="utf-8-sig")
pd.DataFrame(seed_rows).to_csv(os.path.join(L.RES, "1_rev1_시드별샤프.csv"), encoding="utf-8-sig")
# 시드끼리 예측 상관
cc = pb.corr().values
P(f"  시드끼리 예측 상관 평균 {cc[np.triu_indices_from(cc, 1)].mean():.3f} (MLP 기본), "
  f"월별 순위 상관 평균 {np.mean([pb.loc[d].rank().corr(method='pearson').values[np.triu_indices(pb.shape[1], 1)].mean() for d in pb.index.get_level_values('date').unique()]):.3f}")

# ---------------- 5) 무작위 대조
P("\n[5) 무작위 대조] 고를 수 있는 자산 중 무작위 3개 x 1,000번 (다음 날 체결, 비용 0.10%)")
rng = np.random.default_rng(2026)
A = avail.values
rand_sh = {"매달": [], "3개월보유": []}
rand_cagr = {"매달": [], "3개월보유": []}
for i in range(1000):
    Srand = np.where(A, rng.random(A.shape), np.nan)
    W = L.topk_np(Srand, 3, tie_split=False)
    w1 = pd.DataFrame(W, index=avail.index, columns=L.ASSETS)
    for rn, w in (("매달", w1), ("3개월보유", L.w_hold(w1, 3))):
        r, _ = run(w, fwd1, 0.001)
        st = L.perf(r)
        rand_sh[rn].append(st["샤프"])
        rand_cagr[rn].append(st["CAGR"])
pd.DataFrame(rand_sh).to_csv(os.path.join(L.RES, "1_rev1_무작위샤프.csv"), encoding="utf-8-sig")
rand_rows = {}
for k in ["앙상블(MLP기본10+모멘텀) · 3개월보유", "앙상블(MLP기본10+모멘텀) · 매달", "MLP 기본(10시드) · 매달", "MLP 기본(10시드) · 3개월보유",
          "MLP 순위정답(10시드) · 3개월보유", "릿지 기본 · 매달", "앙상블(릿지기본+모멘텀) · 3개월보유", "모멘텀 · 매달", "모멘텀 · 3개월보유"]:
    rn = k.split(" · ")[-1]
    sh = tab.loc[f"{k} · 다음날체결 · 비용0.10%", "샤프"]
    rand_rows[k] = {"샤프": sh, "무작위 샤프 평균": np.mean(rand_sh[rn]), "무작위 95% 상단": np.percentile(rand_sh[rn], 95),
                    "백분위": float((np.array(rand_sh[rn]) < sh).mean())}
rand_tab = pd.DataFrame(rand_rows).T
rand_tab.index.name = "점수 · 규칙"
P(L.md_table(rand_tab, pct_cols=("백분위",)))
ewsh = tab.loc["10개 같은 비중 · 다음날체결 · 비용0.10%", "샤프"]
P(f"  같은 비중 샤프 {ewsh:.3f} (무작위 3개 평균과 비교: 분산이 더 넓어 보통 더 높음)")

# ---------------- 7) 요인 노출 (주 후보, 다음 날 체결)
MAIN = "앙상블(MLP기본10+모멘텀) · 3개월보유"
P(f"\n[7) 요인 노출] {MAIN} · 다음날체결 · 비용0.10% / 모멘텀 · 매달 / 같은 비중")
fx_rows = {}
for k in [f"{MAIN} · 다음날체결 · 비용0.10%", "모멘텀 · 매달 · 다음날체결 · 비용0.10%", "MLP 기본(10시드) · 매달 · 다음날체결 · 비용0.10%", "10개 같은 비중 · 다음날체결 · 비용0.10%"]:
    a, t, cf, tv, r2, n = L.reg_alpha(rets[k] - ff["RF"].reindex(rets[k].index), X)
    row = {"연 알파": a, "알파 t": t, "R2": r2, "달 수": n}
    for c in X.columns:
        row[c] = cf[c]
        row[c + " t"] = tv[c]
    fx_rows[k] = row
fx = pd.DataFrame(fx_rows).T
fx.index.name = "전략"
fx.to_csv(os.path.join(L.RES, "1_rev1_요인노출.csv"), encoding="utf-8-sig")
P(L.md_table(fx[["연 알파", "알파 t", "R2"] + list(X.columns)], pct_cols=("연 알파",), digits=2))
P("  계수 t값: " + " | ".join(f"{k.split(' · ')[0]}: " + ", ".join(f"{c.split('(')[0]} {fx.loc[k, c + ' t']:.1f}" for c in X.columns) for k in fx.index))

# 연도별 (다음 날 체결 0.10%)
yk = [f"{MAIN} · 다음날체결 · 비용0.10%", "앙상블(MLP기본10+모멘텀) · 매달 · 다음날체결 · 비용0.10%", "MLP 기본(10시드) · 매달 · 다음날체결 · 비용0.10%",
      "릿지 기본 · 매달 · 다음날체결 · 비용0.10%", "모멘텀 · 매달 · 다음날체결 · 비용0.10%", "10개 같은 비중 · 다음날체결 · 비용0.10%", "SPY 보유 · 다음날체결"]
yt = L.yearly({k.replace(" · 다음날체결 · 비용0.10%", "").replace(" · 다음날체결", ""): rets[k] for k in yk})
yt.to_csv(os.path.join(L.RES, "1_rev1_연도별.csv"), encoding="utf-8-sig")
P("\n[연도별] 다음 날 체결, 비용 0.10%\n" + L.md_table(yt, pct_cols="all"))

with open(os.path.join(L.RES, "1_rev1_console.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(out))
print("[완료] results/1_rev1_console.txt")
