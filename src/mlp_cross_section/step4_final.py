# -*- coding: utf-8 -*-
"""4회차(보완 3, 최종): 보완 2 결과를 보고 떠오른 보완점 전부 — 최종 후보의 강건성·수익 원천
후보 = MLP mkt_yd 시드 6개 평균(0~5), 버퍼 0.3 (비교: 묶음 3모델, LightGBM판 트리+시장, 조건부 오토인코더판 CA mkt600, 저변동 규칙)
1. 파라미터 주변: 버퍼 0 / 0.3 / 0.5, 상위 10% / 20%
2. 비용 2배·3배
3. 기간: 앞/뒤 절반(strat 에 포함), 2025~2026 제외, 2008·2020 위기 해 제외
4. 무작위 대조: 예측 대신 무작위 점수(시드 30개) → 동일가중 대비 t 분포에서 후보 위치
5. 상위 5% 종목·월 제거: 보유 종목·월의 다음 21일 수익 중 가장 큰 5% 를 0 으로 바꿨을 때 남는 월 초과(월 단위 근사)
6. 시드별 흔들림: 시드 0~5 각각 단독(3개 묶음 두 개를 시드별로 다시 학습하지 않고, 0·1·2 와 3·4·5 묶음 두 개 비교)
7. 차트: 누적 수익(로그), 연도별 동일가중 대비 초과, 연도별 월 IC, 무작위 대조 분포
출력: results/4_*.csv, charts/*.png, work/log4.txt
"""
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import mx_lib as A  # noqa: E402

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
sys.stdout.reconfigure(encoding="utf-8")
M, E, CB, T = A.M, A.E, A.CB, A.T
p = A.p
t0 = time.time()
ROWS, YR, RND, TOP = [], [], [], []
NAMEK = {"KR": "한국", "US": "미국"}


def run(mk, pr, ew, tag, buffer=0.3, q=0.1, cost_mult=1.0, extra=None):
    met, res, W, WS = T.strat(mk, pr, ew, tag, q=q, buffer=buffer, cost_mult=cost_mult)
    met.update({"버퍼": buffer, "상위": q, "비용배수": cost_mult})
    if extra:
        met.update(extra)
    ROWS.append(met)
    p(f"{mk['name']} {tag:24s} 연 {met['연수익(CAGR)']:.1%} 샤프 {met['샤프']:.2f} 낙폭 {met['최대낙폭']:.0%} "
      f"동일가중대비 {met['동일가중 대비 알파']:+.1%}(t {met['동일가중 대비 t']:.2f}) 앞t {met['앞 동일가중 대비 t']:.2f} 뒤t {met['뒤 동일가중 대비 t']:.2f} "
      f"회전 {met['연 회전율(편도)']:.1f} IC {met['월 IC']:.3f}")
    return met, res, W


def ex_t(r, ew, mask=None):
    ex = (r - ew.reindex(r.index).fillna(0))
    if mask is not None:
        ex = ex[mask(ex.index)]
    m = (1 + ex).groupby(ex.index.to_period("M")).prod() - 1
    return m.mean() * 12, m.mean() / (m.std() / np.sqrt(len(m)))


def rank_avg(prs):
    out = None
    for i, x in enumerate(prs):
        y = x[["d", "code", "ret", "rk", "t1", "p"]].copy()
        y[f"q{i}"] = y.groupby("d")["p"].rank(pct=True)
        y = y.drop(columns="p")
        out = y if out is None else out.merge(y[["d", "code", f"q{i}"]], on=["d", "code"], how="inner")
    out["p"] = out[[f"q{i}" for i in range(len(prs))]].mean(axis=1)
    return out[["d", "code", "ret", "rk", "t1", "p"]]


fig_cum, axc = plt.subplots(1, 2, figsize=(13, 4.8))
fig_yr, axy = plt.subplots(2, 1, figsize=(12, 7.5))
fig_ic, axi = plt.subplots(1, 2, figsize=(13, 4.2))
fig_rd, axr = plt.subplots(1, 2, figsize=(12, 4))
MKTS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["KR", "US"]
SUF = "" if len(MKTS) == 2 else "_" + MKTS[0]
for k, name in enumerate(["KR", "US"]):
    if name not in MKTS:
        continue
    mk = M.market(name)
    feats = T.feats_for(name)
    base, _ = A.wf_mlp(mk, feats, tag="base")
    tree = A.restrict(A.tree_pred(name, "reg_all"), base)
    a = A.restrict(A.wf_mlp(mk, feats, tag="mkt_yd")[0], tree)
    b = A.restrict(A.wf_mlp(mk, feats, tag="mkt_yd_s345")[0], tree)
    x = a.merge(b[["d", "code", "p"]].rename(columns={"p": "q"}), on=["d", "code"])
    x["p"] = (x["p"] + x["q"]) / 2
    cand = x.drop(columns=["q"])
    tm = A.restrict(A.tree_mkt_avg(name), cand)
    ca = A.restrict(A.ca_pred(name, "mkt600"), cand)
    ens = rank_avg([cand, tm, ca])
    lv = tree[["d", "code", "ret", "rk", "t1"]].merge(T.base_frame(mk)[["d", "code", "vol60"]], on=["d", "code"], how="left")
    lv["p"] = 1 - lv["vol60"]
    lv = lv.drop(columns="vol60")
    mm0 = CB.month_points(cand)
    ew = CB.ew_ret(mk, mm0["d"].min())

    # 본 결과 + 비교
    res_all = {}
    for tag, pr in [("MLP 최종(mkt_yd 시드6)", cand), ("MLP 시드 0·1·2", a), ("MLP 시드 3·4·5", b), ("묶음 3모델", ens),
                    ("LightGBM판 트리+시장", tm), ("조건부 오토인코더판 CA mkt600", ca), ("저변동 규칙", lv)]:
        met, res, W = run(mk, pr, ew, tag)
        res_all[tag] = (res, W)
    # 1. 파라미터 주변
    for bu in [0.0, 0.5]:
        run(mk, cand, ew, f"MLP 최종 버퍼 {bu}", buffer=bu)
    run(mk, cand, ew, "MLP 최종 상위 20%", q=0.2)
    # 2. 비용
    for cm in [2.0, 3.0]:
        run(mk, cand, ew, f"MLP 최종 비용 {cm:.0f}배", cost_mult=cm)
    # 3. 기간 제외
    r = res_all["MLP 최종(mkt_yd 시드6)"][0]["ret"]
    for lab, msk in [("2025~2026 제외", lambda ix: ix.year < 2025), ("2008·2020 제외", lambda ix: ~ix.year.isin([2008, 2020])),
                     ("전체", lambda ix: ix.year > 0)]:
        al, tt = ex_t(r, ew, msk)
        TOP.append({"시장": name, "점검": f"기간 {lab}", "동일가중 대비 연": round(al, 4), "t": round(tt, 2)})
        p(f"   기간 {lab}: 동일가중 대비 {al:+.1%}(t {tt:.2f})")
    # 4. 무작위 대조
    rng = np.random.default_rng(7)
    ts = []
    for s in range(30):
        rp = cand[["d", "code", "ret", "rk", "t1"]].copy()
        rp["p"] = rng.random(len(rp))
        met, _, _, _ = T.strat(mk, rp, ew, f"무작위{s}", buffer=0.3)
        ts.append(met["동일가중 대비 t"])
        RND.append({"시장": name, "시드": s, "동일가중 대비 t": met["동일가중 대비 t"], "연수익": met["연수익(CAGR)"]})
    ts = np.array(ts)
    ct = [m for m in ROWS if m.get("시장") == name and m.get("설정") == "MLP 최종(mkt_yd 시드6)"]
    ctv = ct[0]["동일가중 대비 t"] if ct else np.nan
    p(f"   무작위 30개 t 평균 {ts.mean():+.2f}, 최대 {ts.max():+.2f}, 후보 t {ctv:.2f} 보다 큰 것 {int((ts >= ctv).sum())}개")
    axr[k].hist(ts, bins=12, color="#9aa5b1")
    axr[k].axvline(ctv, color="#c0392b", lw=2, label=f"MLP 최종 t {ctv:.2f}")
    axr[k].set_title(f"{NAMEK[name]}: 무작위 점수 30개의 동일가중 대비 t")
    axr[k].legend()
    # 5. 상위 5% 종목·월 제거(월 단위 근사)
    W = res_all["MLP 최종(mkt_yd 시드6)"][1]
    hold = pd.concat([pd.DataFrame({"d": d, "code": w.index, "w": w.values}) for d, w in W.items()])
    hold = hold.merge(cand[["d", "code", "ret"]], on=["d", "code"], how="left")
    hold["ret"] = hold["ret"].fillna(0)
    uni = cand.groupby("d")["ret"].mean()
    def mon(h):  # noqa: E306
        g = h.groupby("d").apply(lambda z: (z["w"] * z["ret"]).sum() / z["w"].sum())
        e = g - uni.reindex(g.index)
        return e.mean() * 12, e.mean() / (e.std() / np.sqrt(len(e)))
    al0, t0_ = mon(hold)
    cut = hold["ret"].quantile(0.95)
    h2 = hold.copy()
    h2.loc[h2["ret"] >= cut, "ret"] = 0.0
    al1, t1_ = mon(h2)
    TOP.append({"시장": name, "점검": "월 단위 근사 초과(보유 종목 평균 − 표본 평균)", "동일가중 대비 연": round(al0, 4), "t": round(t0_, 2)})
    TOP.append({"시장": name, "점검": f"상위 5% 종목·월(다음 21일 {cut:+.0%} 이상) 0 으로", "동일가중 대비 연": round(al1, 4), "t": round(t1_, 2)})
    # 공정 비교: 같은 기준값 이상인 종목·월을 표본 평균에서도 0 으로(꼬리를 양쪽에서 같이 자름)
    c2 = cand[["d", "ret"]].copy()
    c2.loc[c2["ret"] >= cut, "ret"] = 0.0
    uni2 = c2.groupby("d")["ret"].mean()
    g2 = h2.groupby("d").apply(lambda z: (z["w"] * z["ret"]).sum() / z["w"].sum())
    e2 = g2 - uni2.reindex(g2.index)
    al2, t2_ = e2.mean() * 12, e2.mean() / (e2.std() / np.sqrt(len(e2)))
    TOP.append({"시장": name, "점검": f"같은 기준({cut:+.0%} 이상) 종목·월을 표본 평균에서도 0 으로", "동일가중 대비 연": round(al2, 4), "t": round(t2_, 2)})
    p(f"   월 단위 근사 초과 {al0:+.1%}(t {t0_:.2f}) → 상위 5% 제거 {al1:+.1%}(t {t1_:.2f}) → 양쪽 같이 자름 {al2:+.1%}(t {t2_:.2f})")
    # 연도별
    for tag in ["MLP 최종(mkt_yd 시드6)", "묶음 3모델", "LightGBM판 트리+시장", "조건부 오토인코더판 CA mkt600"]:
        rr = res_all[tag][0]["ret"]
        yr = (1 + rr).groupby(rr.index.year).prod() - 1
        YR.append(pd.DataFrame({"시장": name, "설정": tag, "연도": yr.index.values, "연도수익": yr.values}))
    ye = (1 + ew).groupby(ew.index.year).prod() - 1
    YR.append(pd.DataFrame({"시장": name, "설정": "유니버스 동일가중", "연도": ye.index.values, "연도수익": ye.values}))
    # 차트
    for tag, c in [("MLP 최종(mkt_yd 시드6)", "#c0392b"), ("LightGBM판 트리+시장", "#2e86c1"), ("조건부 오토인코더판 CA mkt600", "#27ae60")]:
        rr = res_all[tag][0]["ret"]
        axc[k].plot(np.log((1 + rr).cumprod()), label=tag, color=c, lw=1.3)
    axc[k].plot(np.log((1 + ew.loc[res_all["MLP 최종(mkt_yd 시드6)"][0]["ret"].index[0]:]).cumprod()), label="유니버스 동일가중", color="gray", lw=1)
    axc[k].set_title(f"{NAMEK[name]}: 누적 수익(로그, 비용 뒤)")
    axc[k].legend(fontsize=8)
    rr = res_all["MLP 최종(mkt_yd 시드6)"][0]["ret"]
    yr = (1 + rr).groupby(rr.index.year).prod() - 1
    exy = yr - ye.reindex(yr.index)
    axy[k].bar(exy.index, exy.values * 100, color=np.where(exy.values >= 0, "#c0392b", "#2e86c1"))
    axy[k].set_title(f"{NAMEK[name]}: MLP 최종의 연도별 동일가중 대비 초과(%p)")
    axy[k].axhline(0, color="k", lw=0.6)
    for tag, c in [("MLP 최종(mkt_yd 시드6)", "#c0392b"), ("LightGBM판 트리+시장", "#2e86c1")]:
        pr = cand if tag.startswith("MLP") else tm
        _, _, ic = T.month_ic(pr)
        icy = ic.groupby(ic.index.year).mean()
        axi[k].plot(icy.index, icy.values, marker="o", label=tag, color=c)
    axi[k].axhline(0, color="k", lw=0.6)
    axi[k].set_title(f"{NAMEK[name]}: 연도별 월 IC")
    axi[k].legend(fontsize=8)
    pd.DataFrame(ROWS).to_csv(A.OUT / f"4_최종_전략{SUF}.csv", index=False, encoding="utf-8-sig")
    pd.concat(YR).to_csv(A.OUT / f"4_최종_연도별{SUF}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(RND).to_csv(A.OUT / f"4_무작위대조{SUF}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(TOP).to_csv(A.OUT / f"4_기간_쏠림점검{SUF}.csv", index=False, encoding="utf-8-sig")

for fg, fn in [(fig_cum, "1_누적수익.png"), (fig_yr, "2_연도별_초과.png"), (fig_ic, "3_연도별_IC.png"), (fig_rd, "4_무작위대조.png")]:
    fg.tight_layout()
    fg.savefig(A.CHART / fn, dpi=130) if not SUF else None
p(f"끝 {time.time() - t0:.0f}초")
