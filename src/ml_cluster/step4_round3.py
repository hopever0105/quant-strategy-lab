# -*- coding: utf-8 -*-
"""4단계 보완 3(1-6 군집, 최종 회차) — 보완 2 결과를 보고 떠올린 보완점 전부
A. 배분
 ① 외톨이 20% 제외가 '저베타 빼기'·'고변동 빼기'의 다른 이름인지: 같은 20% 를 베타 낮은 순·변동성 높은 순·무작위(10번)로 빼고 역변동성
 ② 평균 상관을 베타·변동성으로 설명하고 남은 잔차로 20% 제외(군집 고유 정보만), 시장(동일가중) 상관으로 20% 제외(BRAIN 으로 옮길 수 있는 근사)
 ③ 차이 검정: 외톨이 20% 제외 + 역변동성 − 역변동성, − 저베타 20% 제외 + 역변동성 / 외톨이 20% 제외 + HRP − 외톨이 20% 제외 + 역변동성
 ④ 비용 2배(외톨이 20% 제외 + 역변동성·HRP), 연도별 수익, 2020년 이후(최근 구간) 따로
B. 신호
 ⑤ 평균 상관 잔차: 통제 특징을 늘림(+ 21일 최대 수익·21일 수익·5일 수익·52주 고점), 업종 안(한국), 창 126일 평균 상관
 ⑥ BRAIN 근사: 동일가중 시장 수익과의 252일 상관(그대로·잔차)
 ⑦ 상위 5%·20% 매수
 ⑧ 수익 원천: 요인 회귀(시장·규모·가치·모멘텀·저변동), 연도별 상위 매수 초과·롱숏, 상위 5% 거래 제거, 무작위 신호 20번 대조
 ⑨ 매수 조합 최종 후보(1-4 후보 외톨이 제외 + 버퍼) 요인 회귀·연도별
진행 중 대기열 상태를 단계마다 갱신(규칙 8). 출력: results/4_*.csv, work/ret4_<시장>.pkl
"""
import io
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd

import cl_lib as C

sys.stdout.reconfigure(encoding="utf-8")
T, K, M, E, L, D, CB = C.T, C.K, C.M, C.E, C.L, C.D, C.CB
p = C.p
t0 = time.time()
QUEUE = C.JOB / "04_포트폴리오_작업원본" / "01_퀀트" / "이틀_일괄실행_대기열.md"


def beat(msg):
    """대기열 1-6 상태 칸을 '실행중 <지금> (msg)'로"""
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = io.open(QUEUE, encoding="utf-8").read().split("\n")
    for i, ln in enumerate(lines):
        if ln.startswith("| 1-6 |"):
            cells = ln.split("|")
            cells[-2] = f" 실행중 {now} (4단계 보완 3 계산 중: {msg}) strategies/ml_cluster "
            lines[i] = "|".join(cells)
    io.open(QUEUE, "w", encoding="utf-8", newline="").write("\n".join(lines))
    p(f"  [기록 {now}] {msg} {time.time() - t0:.0f}초")


def yearly(rets, bench):
    out = {}
    for k, r in rets.items():
        out[k] = (1 + r).groupby(r.index.year).prod() - 1
    b = bench.reindex(next(iter(rets.values())).index).fillna(0)
    out["지수"] = (1 + b).groupby(b.index.year).prod() - 1
    return pd.DataFrame(out)


def seg_stats(r, ew, rf, s0):
    rs = r[r.index >= s0]
    es = ew.reindex(rs.index).fillna(0)
    a, t = L.alpha_vs(rs, es, rf)
    return (1 + rs).prod() ** (252 / len(rs)) - 1, a, t


def resid_cs(mm, ycol, ctrl):
    res = np.full(len(mm), np.nan)
    for d, g in mm.groupby("d"):
        Xc = g[ctrl].fillna(0.5).values - 0.5
        Xc = np.column_stack([np.ones(len(g)), Xc])
        y = g[ycol].values
        ok = np.isfinite(y)
        if ok.sum() < 30:
            continue
        b_, *_ = np.linalg.lstsq(Xc[ok], y[ok], rcond=None)
        r_ = np.full(len(g), np.nan)
        r_[ok] = y[ok] - Xc[ok] @ b_
        res[mm.index.get_indexer(g.index)] = r_
    return res


ROWS_A, DIFF, YA, ROWS_B, FREG, YB, LSY, TRIM, RND, CHK = [], [], [], [], [], [], [], [], [], []
SEG = "2020-01-01"

for name in ["KR", "US"]:
    mk = M.market(name)
    rf = mk["rf"]
    pp = L.dm_prep(mk, mk["C"].ffill())
    ctA = C.cluster_table(mk, pp["uni"], tag="me")
    pp["uni"] = {t: u for t, u in pp["uni"].items() if t in ctA}
    ff = CB.factors(mk)
    ew_base = L.ew_uni(mk, pp)["ret"]
    beat(f"{name} A 통제 표")

    # ---------------- A: 통제용 제외 기준 표
    ctl = {"beta": {}, "vol": {}, "res": {}, "mkt": {}}
    rnd = {s: {} for s in range(10)}
    for t, tb in ctA.items():
        X, ok, sd = C.window(mk, t, list(tb.index))
        m = X.mean(axis=1)
        beta = (X * m[:, None]).sum(axis=0) / (m * m).sum()
        mc = (X * m[:, None]).sum(axis=0) / (np.sqrt((X * X).sum(axis=0)) * np.sqrt((m * m).sum()))
        idx = pd.Index(ok, name="code")
        ac = tb["avg_corr"].reindex(idx)
        g = pd.DataFrame({"ac": ac.rank(pct=True), "b": pd.Series(beta, idx).rank(pct=True),
                          "v": pd.Series(sd, idx).rank(pct=True)})
        Xc = np.column_stack([np.ones(len(g)), g["b"] - 0.5, g["v"] - 0.5])
        okr = g["ac"].notna().values
        bb, *_ = np.linalg.lstsq(Xc[okr], g["ac"].values[okr], rcond=None)
        rr = pd.Series(np.nan, idx)
        rr[okr] = g["ac"].values[okr] - Xc[okr] @ bb
        ctl["beta"][t] = pd.DataFrame({"avg_corr": beta}, index=idx)
        ctl["vol"][t] = pd.DataFrame({"avg_corr": -sd}, index=idx)
        ctl["res"][t] = pd.DataFrame({"avg_corr": rr.values}, index=idx)
        ctl["mkt"][t] = pd.DataFrame({"avg_corr": mc}, index=idx)
        for s in range(10):
            rng = np.random.default_rng(1000 * s + t.month + t.year)
            rnd[s][t] = pd.DataFrame({"avg_corr": rng.random(len(idx))}, index=idx)
    # 평균 상관과 베타·변동성의 관계(A 날짜 평균 순위 상관)
    rc_b = np.mean([ctA[t]["avg_corr"].reindex(ctl["beta"][t].index).corr(ctl["beta"][t]["avg_corr"], method="spearman") for t in ctl["beta"]])
    rc_v = np.mean([ctA[t]["avg_corr"].reindex(ctl["vol"][t].index).corr(-ctl["vol"][t]["avg_corr"], method="spearman") for t in ctl["vol"]])
    rc_m = np.mean([ctA[t]["avg_corr"].reindex(ctl["mkt"][t].index).corr(ctl["mkt"][t]["avg_corr"], method="spearman") for t in ctl["mkt"]])
    CHK.append({"시장": name, "항목": "A 평균 상관과 순위 상관: 베타 / 변동성 / 시장 상관", "값": f"{rc_b:+.2f} / {rc_v:+.2f} / {rc_m:+.2f}"})
    p(f"  {name} 평균 상관 순위 상관: 베타 {rc_b:+.2f} 변동성 {rc_v:+.2f} 시장 상관 {rc_m:+.2f}")
    beat(f"{name} A 배분")

    rets = pd.read_pickle(C.WORK / f"ret3_{name}.pkl")      # 보완 2 의 ew·iv·hrp_wr 일간 수익
    rows, r_, _ = C.run_alloc(mk, pp, ["ew", "iv", "hrp_wr"], ctA, ew_base, ff=ff, excl=0.2, ctab_excl=ctA, tagp="외톨이20%제외_")
    ROWS_A += rows
    rets.update(r_)
    rows, r_, _ = C.run_alloc(mk, pp, ["iv", "hrp_wr"], ctA, ew_base, ff=ff, excl=0.2, ctab_excl=ctA, cost_mult=2.0, tagp="비용2배_외톨이20%제외_")
    ROWS_A += rows
    rets.update(r_)
    for key, lab in [("beta", "저베타20%제외_"), ("vol", "고변동20%제외_"), ("res", "상관잔차20%제외_"), ("mkt", "시장상관20%제외_")]:
        rows, r_, _ = C.run_alloc(mk, pp, ["iv"], ctA, ew_base, ff=ff, excl=0.2, ctab_excl=ctl[key], tagp=lab)
        ROWS_A += rows
        rets.update(r_)
    beat(f"{name} A 무작위 제외")
    rr_ = []
    for s in range(10):
        rows, r_, _ = C.run_alloc(mk, pp, ["iv"], ctA, ew_base, excl=0.2, ctab_excl=rnd[s], tagp=f"무작위20%제외{s}_", log=None)
        rr_.append(rows[0])
        dm_, dt_ = L.diff_test(list(r_.values())[0], rets["iv"])
        RND.append({"시장": name, "구분": "A 무작위 20% 제외 + 역변동성", "시드": s, "동일가중 대비 t": rows[0]["동일가중 대비 t"],
                    "연수익": rows[0]["연수익(CAGR)"], "역변동성 대비 연 차이": dm_, "역변동성 대비 t": dt_})
    rz = pd.DataFrame([r for r in RND if r["시장"] == name and r["구분"].startswith("A")])
    p(f"  {name} 무작위 20% 제외 + iv: 연 {rz['연수익'].mean():.2%}(최대 {rz['연수익'].max():.2%}) EW대비 t 평균 {rz['동일가중 대비 t'].mean():.2f} 최대 {rz['동일가중 대비 t'].max():.2f}, iv 대비 t 평균 {rz['역변동성 대비 t'].mean():.2f} 최대 {rz['역변동성 대비 t'].max():.2f}")

    for a, b in [("외톨이20%제외_iv", "iv"), ("외톨이20%제외_ew", "ew"), ("외톨이20%제외_iv", "저베타20%제외_iv"),
                 ("외톨이20%제외_iv", "고변동20%제외_iv"), ("상관잔차20%제외_iv", "iv"), ("시장상관20%제외_iv", "iv"),
                 ("저베타20%제외_iv", "iv"), ("외톨이20%제외_hrp_wr", "외톨이20%제외_iv"), ("외톨이20%제외_hrp_wr", "hrp_wr")]:
        m_, t_ = L.diff_test(rets[a], rets[b])
        DIFF.append({"시장": name, "비교": f"{a} − {b}", "연 차이": m_, "t": t_})
        p(f"  차이 {name} {a} − {b}: 연 {m_:+.2%} t {t_:.2f}")
    keep = ["ew", "iv", "hrp_wr", "외톨이20%제외_ew", "외톨이20%제외_iv", "외톨이20%제외_hrp_wr", "상관잔차20%제외_iv"]
    y = yearly({k: rets[k] for k in keep}, mk["bench"])
    y.insert(0, "시장", name)
    YA.append(y.reset_index().rename(columns={"index": "연도"}))
    for k in keep:
        cg, a, t = seg_stats(rets[k], ew_base, rf, SEG)
        CHK.append({"시장": name, "항목": f"A 2020년 이후 {k}: 연수익 / 동일가중 대비 알파(t)", "값": f"{cg:.2%} / {a:+.2%}({t:.2f})"})
        p(f"  {name} 2020~ {k}: 연 {cg:.1%} EW대비 {a:+.1%}(t {t:.2f})")
    # 데이터 검사: 최종 배분 일간 상·하위 5일, 지수 대비 변동성 배수
    for k in ["외톨이20%제외_iv", "외톨이20%제외_hrp_wr"]:
        r = rets[k]
        b = mk["bench"].reindex(r.index)
        top = r.nlargest(5)
        bot = r.nsmallest(5)
        CHK.append({"시장": name, "항목": f"데이터 검사 {k} 상위 5일", "값": ", ".join(f"{d.date()} {v:+.1%}" for d, v in top.items())})
        CHK.append({"시장": name, "항목": f"데이터 검사 {k} 하위 5일", "값": ", ".join(f"{d.date()} {v:+.1%}" for d, v in bot.items())})
        CHK.append({"시장": name, "항목": f"데이터 검사 {k} 지수 대비 변동성 배수", "값": f"{r.std() / b.std():.2f}"})
        p(f"  데이터 검사 {name} {k}: 상위 {', '.join(f'{d.date()} {v:+.1%}' for d, v in top.items())} / 하위 {', '.join(f'{d.date()} {v:+.1%}' for d, v in bot.items())} / 변동성 배수 {r.std() / b.std():.2f}")
    pd.to_pickle(rets, C.WORK / f"ret4_{name}.pkl")
    for nm, obj in [("4_배분", ROWS_A), ("4_차이검정", DIFF), ("4_무작위", RND), ("4_점검", CHK)]:
        pd.DataFrame(obj).to_csv(C.OUT / f"{nm}.csv", index=False, encoding="utf-8-sig")
    pd.concat(YA).to_csv(C.OUT / "4_배분_연도별.csv", index=False, encoding="utf-8-sig")
    beat(f"{name} A 끝, B 시작")

    # ---------------- B
    df = K.frame(mk)
    mm = C.month_rows(df)
    ctB = C.cluster_table(mk, {}, tag="wm")
    pm = K.lgb_pred(name, K.LGB_MKT[name])
    mm = mm.merge(pm[["d", "code", "p"]].rename(columns={"p": "lgb"}), on=["d", "code"], how="left")
    ac = pd.concat([ctB[d][["avg_corr"]].assign(d=d) for d in ctB]).reset_index()
    mm = mm.merge(ac, on=["d", "code"], how="left")
    # 창 126일 평균 상관, 252일 시장(동일가중) 상관
    extra = []
    for d, tb in ctB.items():
        X, ok, sd = C.window(mk, d, list(tb.index), n=126, min_obs=100)
        if len(ok) >= 50:
            Cm = C.corr_from(X)
            extra.append(pd.DataFrame({"d": d, "code": ok, "ac126": (Cm.sum(axis=1) - 1) / (len(ok) - 1)}))
        X, ok, sd = C.window(mk, d, list(tb.index))
        m = X.mean(axis=1)
        mc = (X * m[:, None]).sum(axis=0) / (np.sqrt((X * X).sum(axis=0)) * np.sqrt((m * m).sum()))
        extra.append(pd.DataFrame({"d": d, "code": ok, "mcorr": mc}))
    ex = pd.concat(extra)
    ex = ex.groupby(["d", "code"]).first().reset_index()
    mm = mm.merge(ex, on=["d", "code"], how="left")
    for c in ["avg_corr", "ac126", "mcorr"]:
        mm[c + "_r"] = mm.groupby("d")[c].rank(pct=True)
    mm["acorr"] = mm["avg_corr_r"]
    ew = CB.ew_ret(mk, mm["d"].min())
    p(f"  {name} B 표본 {len(mm)} 평균 상관 있음 {mm['avg_corr'].notna().mean():.1%} 126일 {mm['ac126'].notna().mean():.1%} 시장 상관 {mm['mcorr'].notna().mean():.1%}")

    ctrl = ["beta", "vol60", "ivol", "liq20", "amihud", "mom12_1"] + (["mcap"] if name == "KR" else [])
    ctrl2 = ctrl + ["max21", "r21", "r5", "hi52"]
    mm["res1"] = resid_cs(mm, "acorr", ctrl)
    mm["res2"] = resid_cs(mm, "acorr", ctrl2)
    mm["res126"] = resid_cs(mm, "ac126_r", ctrl)
    mm["mres"] = resid_cs(mm, "mcorr_r", ctrl)
    preds = {}
    for tag, col in [("평균상관잔차", "res1"), ("평균상관잔차_통제추가", "res2"), ("평균상관잔차_창126", "res126"),
                     ("시장상관_그대로", "mcorr_r"), ("시장상관_잔차", "mres")]:
        mm["_s"] = mm[col]
        preds[tag] = C.pr_from(df, mm, C.neutralize(mm, "_s", None, "raw"))
    if name == "KR":
        mm["_s"] = mm["res1"]
        preds["평균상관잔차_업종안"] = C.pr_from(df, mm, C.neutralize(mm, "_s", None, "sec", sector=C.kr_sector()))
    lone = mm["acorr"] <= 0.1
    mm["_s"] = mm["lgb"]
    v = C.neutralize(mm, "_s", None, "raw")
    preds["1-4후보_외톨이제외"] = C.pr_from(df, mm, np.where(lone, np.nan, v))
    preds["1-4후보"] = C.pr_from(df, mm, v)
    beat(f"{name} B 신호")
    rets_b = {}
    for tag, pr in preds.items():
        for bf in (None, 0.3):
            tt = tag + ("" if bf is None else " +버퍼")
            met, res, W, WS = T.strat(mk, pr, ew, tt, buffer=bf)
            met2, _, _, _ = T.strat(mk, pr, ew, tt, buffer=bf, cost_mult=2.0)
            met["비용 2배 연"] = met2["연수익(CAGR)"]
            cg, a, t = seg_stats(res["ret"], ew, rf, SEG)
            met.update({"2020~ 연수익": cg, "2020~ 동일가중 대비 알파": a, "2020~ 동일가중 대비 t": t})
            ROWS_B.append(met)
            rets_b[tt] = res["ret"]
            p(f"{name} {tt:24s} 연 {met['연수익(CAGR)']:.1%} 샤프 {met['샤프']:.2f} 낙폭 {met['최대낙폭']:.0%} EW대비 {met['동일가중 대비 알파']:+.1%}(t {met['동일가중 대비 t']:.2f}) "
              f"앞t {met['앞 동일가중 대비 t']:.2f} 뒤t {met['뒤 동일가중 대비 t']:.2f} 2020~ t {t:.2f} 회전 {met['연 회전율(편도)']:.1f} 비용2배 {met['비용 2배 연']:.1%} "
              f"롱숏 {met['롱숏 월(비용 전)']:+.2%}(t {met['롱숏 t']:.2f}) 비용뒤 {met['롱숏 연 비용 뒤']:+.1%} IC {met['월 IC']:.3f}(t {met['월 IC t']:.1f})")
    # ⑦ 상위 5%·20%
    for q in (0.05, 0.2):
        for bf in (None, 0.3):
            tt = f"평균상관잔차 상위{int(q * 100)}%" + ("" if bf is None else " +버퍼")
            met, res, _, _ = T.strat(mk, preds["평균상관잔차"], ew, tt, q=q, buffer=bf)
            ROWS_B.append(met)
            p(f"{name} {tt:24s} 연 {met['연수익(CAGR)']:.1%} EW대비 {met['동일가중 대비 알파']:+.1%}(t {met['동일가중 대비 t']:.2f}) 롱숏 {met['롱숏 월(비용 전)']:+.2%}(t {met['롱숏 t']:.2f})")
    pd.DataFrame(ROWS_B).to_csv(C.OUT / "4_신호.csv", index=False, encoding="utf-8-sig")
    beat(f"{name} B 원천 분해")

    # ⑧ 요인 회귀·연도별
    f, cols = ff
    for tt in ["평균상관잔차 +버퍼", "평균상관잔차", "시장상관_잔차 +버퍼", "1-4후보_외톨이제외 +버퍼", "1-4후보 +버퍼"]:
        fr = CB.freg(rets_b[tt], f, cols)
        frb = CB.freg(ew.reindex(rets_b[tt].index).fillna(0), f, cols)
        row = {"시장": name, "전략": tt}
        row.update({k: v for k, v in fr.items()})
        row["(비교) 동일가중 요인 알파(연)"] = frb["알파(연)"]
        row["(비교) 동일가중 요인 알파t"] = frb["알파t"]
        FREG.append(row)
        p(f"  요인 {name} {tt}: 알파 {fr['알파(연)']:+.1%}(t {fr['알파t']:.2f}) R2 {fr['R2']:.2f} " + " ".join(f"{c} {fr.get(c, np.nan):+.2f}" for c in cols)
          + f" | 동일가중 알파 {frb['알파(연)']:+.1%}(t {frb['알파t']:.2f})")
    y = yearly({k: rets_b[k] for k in ["평균상관잔차 +버퍼", "1-4후보_외톨이제외 +버퍼", "1-4후보 +버퍼"]}, mk["bench"])
    y["동일가중"] = (1 + ew).groupby(ew.index.year).prod().reindex(y.index) - 1
    y.insert(0, "시장", name)
    YB.append(y.reset_index().rename(columns={"index": "연도"}))
    # 롱숏 연도별(월말 다음 21일 수익, 겹치지 않음, 비용 전)
    for col in ["res1", "acorr"]:
        x = mm[["d", "ret", col]].dropna().copy()
        x["q"] = x.groupby("d")[col].rank(pct=True)
        g = x.groupby("d")
        ls = g.apply(lambda z: z.loc[z["q"] > 0.9, "ret"].mean() - z.loc[z["q"] <= 0.1, "ret"].mean())
        tp = g.apply(lambda z: z.loc[z["q"] > 0.9, "ret"].mean() - z["ret"].mean())
        for yr, s in ls.groupby(ls.index.year):
            LSY.append({"시장": name, "신호": col, "연도": yr, "롱숏 월평균": s.mean(), "상위10% − 전체 월평균": tp[tp.index.year == yr].mean(), "달 수": len(s)})
        # ⑧ 상위 거래 제거: 상위 10% 보유 (날짜·종목) 다음 21일 초과수익 중 가장 큰 5% 제거
        h = x[x["q"] > 0.9].copy()
        h["ex"] = h["ret"] - x.groupby("d")["ret"].transform("mean").loc[h.index]
        a0 = h.groupby("d")["ex"].mean()
        cut = h["ex"].quantile(0.95)
        a1 = h[h["ex"] <= cut].groupby("d")["ex"].mean()
        m0, t0_ = E.nw_t(a0)
        m1, t1_ = E.nw_t(a1)
        TRIM.append({"시장": name, "신호": col, "상위10% 초과 월평균": m0, "t": t0_, "가장 큰 5% 거래 제거 뒤": m1, "제거 뒤 t": t1_, "거래 수": len(h)})
        p(f"  상위 거래 제거 {name} {col}: 상위10% 초과 월 {m0:+.2%}(t {t0_:.2f}) → 큰 5% 제거 {m1:+.2%}(t {t1_:.2f})")
    # ⑧ 무작위 신호 대조: 평균 상관 잔차를 날짜 안에서 섞음 20번(버퍼 0.3)
    beat(f"{name} B 무작위 대조")
    real = [r for r in ROWS_B if r["시장"] == name and r["설정"] == "평균상관잔차 +버퍼"][0]
    for s in range(20):
        rng = np.random.default_rng(s)
        sh = mm.groupby("d")["res1"].transform(lambda z: pd.Series(rng.permutation(z.values), index=z.index))
        mm["_s"] = sh
        met, _, _, _ = T.strat(mk, C.pr_from(df, mm, C.neutralize(mm, "_s", None, "raw")), ew, f"무작위 {s}", buffer=0.3)
        RND.append({"시장": name, "구분": "B 평균 상관 잔차 섞기 + 버퍼", "시드": s, "동일가중 대비 t": met["동일가중 대비 t"],
                    "연수익": met["연수익(CAGR)"], "롱숏 t": met["롱숏 t"], "월 IC t": met["월 IC t"]})
    rz = pd.DataFrame([r for r in RND if r["시장"] == name and r["구분"].startswith("B")])
    p(f"  무작위 {name}: 진짜 EW대비 t {real['동일가중 대비 t']:.2f} / 섞기 평균 {rz['동일가중 대비 t'].mean():.2f} 최대 {rz['동일가중 대비 t'].max():.2f}, "
      f"연 평균 {rz['연수익'].mean():.1%} 최대 {rz['연수익'].max():.1%}, 진짜보다 큰 비율 {(rz['동일가중 대비 t'] >= real['동일가중 대비 t']).mean():.0%}")
    rb = pd.read_pickle(C.WORK / f"ret4_{name}.pkl")
    rb.update({"B_" + k: v for k, v in rets_b.items()})
    rb["B_ew"] = ew
    pd.to_pickle(rb, C.WORK / f"ret4_{name}.pkl")
    for nm, obj in [("4_신호", ROWS_B), ("4_신호_요인", FREG), ("4_롱숏_연도별", LSY), ("4_상위제거", TRIM), ("4_무작위", RND), ("4_점검", CHK)]:
        pd.DataFrame(obj).to_csv(C.OUT / f"{nm}.csv", index=False, encoding="utf-8-sig")
    pd.concat(YB).to_csv(C.OUT / "4_신호_연도별.csv", index=False, encoding="utf-8-sig")
    beat(f"{name} 끝")

p(f"끝 {time.time() - t0:.0f}초")
