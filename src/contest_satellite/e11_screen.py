# -*- coding: utf-8 -*-
"""E11 2단계: 위성 후보 1차 거름 — 전체 일봉 2개월(40영업일) 구간 평균 초과 (2026-12-12).

틀은 E09 와 같음: 1999~2026 국내 일봉(ohlc_panel.load(), 상장폐지 포함), 기준 = 60일 거래대금 상위 500 동일가중,
왕복 비용 0.4% 차감, 20영업일 간격으로 구간 시작. 다른 점: 신호는 i일 종가까지, 매수는 i+1일 종가(하루 늦춤, 미래정보 없음).
후보마다 최대 5종목 동일가중(위성 크기). 후보 9(MSCI)는 과거 편입 예상 명단 자료가 없어 뺌.
실행: python e11_screen.py [--var <변형 이름>]  → 결과 1_거름_구간.csv(구간별), 1_거름_요약.csv, 1_거름_출력.txt
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import norm

H = Path(__file__).resolve().parent
ROOT = H.parents[4]                     # 송호빈
Q = ROOT / "2_포트폴리오" / "quant"
ST = ROOT / "2_포트폴리오" / "01_퀀트전략" / "strategies"
sys.path.insert(0, str(Q))
import ohlc_panel as O  # noqa: E402

K = 5
HOLD = 40
COST = 0.004
TAG = sys.argv[sys.argv.index("--var") + 1] if "--var" in sys.argv else "기본"

D = O.load(log=lambda *a: None)
c, amt = D["c"], D["amt"]
r = c.pct_change(fill_method=None).clip(-0.6, 3)
a60 = amt.rolling(60, min_periods=40).mean()
arank = a60.rank(axis=1, ascending=False)
bench = r.where(arank <= 500).mean(axis=1)
ex = r.sub(bench, axis=0).fillna(0)
cex = ex.cumsum()
idx = c.index
N = len(idx)
R5, R10, R20, R60 = (c / c.shift(n) - 1 for n in (5, 10, 20, 60))
vol60 = r.rolling(60, min_periods=40).std()

out_txt = []


def say(*a):
    t = " ".join(str(x) for x in a)
    print(t)
    out_txt.append(t)


def fwd(i, cols):
    """i일 신호 → i+1일 종가 매수 → HOLD일 보유 초과 합(비용 차감), 동일가중"""
    cols = [x for x in cols if x in cex.columns]
    if not cols:
        return np.nan
    a, b = i + 1, min(i + 1 + HOLD, N - 1)
    return float((cex.iloc[b][cols] - cex.iloc[a][cols]).mean()) - COST


def liq(i, n=300):
    s = arank.iloc[i]
    return s[s <= n].index


# ------------------------------------------------------------------ 자료
def ae51():
    ps = [pd.read_pickle(ST / "cond_autoencoder" / "work" / f) for f in ["pred_KR_mkt600.pkl", "pred_KR_mkt600_s345.pkl"]]
    out = []
    for p in ps:
        p = p.dropna(subset=["p"]).copy()
        p["rkp"] = p.groupby("d")["p"].rank(pct=True)
        out.append(p.set_index(["d", "code"])["rkp"])
    s = pd.concat(out, axis=1).mean(axis=1).unstack()
    return s.sort_index()


def tree37():
    TR = ST / "ml_tree_rank" / "work"
    ps = [pd.read_pickle(TR / f) for f in ["pred2_KR_reg_mkt.pkl", "pred3_KR_reg_mkt_s1.pkl", "pred3_KR_reg_mkt_s2.pkl"]]
    pr = ps[0][["d", "code"]].copy()
    pr["p"] = np.mean([x.groupby("d")["p"].rank(pct=True).values for x in ps], axis=0)
    return pr.dropna().pivot(index="d", columns="code", values="p").sort_index()


def backlog():
    k = pd.read_pickle(ST / "order_backlog" / "data" / "kr_panel.pkl")
    return k.dropna(subset=["gap", "filed"])


def db():
    import pymysql
    from dotenv import load_dotenv
    load_dotenv(Q / ".env")
    return pymysql.connect(host=os.getenv("DB_HOST", "127.0.0.1"), user=os.getenv("DB_USER"),
                           password=os.getenv("DB_PASSWORD") or os.getenv("DB_PASS"), db="stock_db", charset="utf8mb4")


def tw_signal():
    """대만 반도체업+전자부품업 월매출 합계 전년 대비, 매달 10일 발표 가정 → (공개일, 3개월 평균 YoY, 가속 여부)"""
    con = db()
    t = pd.read_sql("select 년월, sum(당월매출) m, sum(전년동월매출) p from tw_monthly_revenue "
                    "where 산업 in ('半導體業','電子零組件業') and 당월매출>0 and 전년동월매출>0 group by 년월 order by 년월", con)
    con.close()
    t["년월"] = pd.to_datetime(t["년월"])
    t["yoy"] = t.m / t.p - 1
    t["y3"] = t.yoy.rolling(3).mean()
    t["acc"] = t.y3 > t.y3.shift(3)
    t["known"] = t["년월"] + pd.Timedelta(days=11)
    return t.dropna(subset=["y3"])


def etf_inclusion():
    """월말 기준일마다 종목별 '담은 ETF 수'·비중 합 → 전월 대비 증가"""
    con = db()
    d = pd.read_sql("select max(기준일) d from kor_etf_pdf group by date_format(기준일,'%Y-%m')", con)
    ds = "','".join(str(x) for x in d.d)
    t = pd.read_sql(f"select 기준일 d, 구성코드 code, count(distinct ETF코드) n, sum(비중) w from kor_etf_pdf "
                    f"where 기준일 in ('{ds}') group by 기준일, 구성코드", con)
    con.close()
    t["d"] = pd.to_datetime(t.d)
    n = t.pivot(index="d", columns="code", values="n").fillna(0).sort_index()
    w = t.pivot(index="d", columns="code", values="w").fillna(0).sort_index()
    return n.diff(), w.diff()


# ------------------------------------------------------------------ 후보
def latest_row(M, t):
    j = M.index.searchsorted(t, side="right") - 1
    return None if j < 0 else M.iloc[j]


def run():
    sect = pd.read_csv(ROOT / "2_포트폴리오" / "04_투자대회" / "대회자료" / "모의투자" / "heikin_project" / "stock_universe.csv", dtype=str)
    sect = sect.set_index(sect.종목코드.str[1:]).섹터코드
    A51, T37, BL = ae51(), tree37(), backlog()
    TW = tw_signal()
    dN, dW = etf_inclusion()
    Qe = pd.read_pickle(ST / "winner_traits" / "work" / "quarters.pkl").dropna(subset=["filed"]).copy()
    Qe["i"] = idx.searchsorted(pd.to_datetime(Qe.filed.values))
    Qe["g"] = np.where(Qe.rev_py > 0, (Qe.op - Qe.op_py) / Qe.rev_py, np.nan)
    Qe = Qe.dropna(subset=["g"])
    Qe = Qe[(Qe.i > 3) & (Qe.i < N - 2)]
    Qe["s3"] = [cex.iat[i + 1, cex.columns.get_loc(cd)] - cex.iat[i - 2, cex.columns.get_loc(cd)] if cd in cex.columns else np.nan
                for cd, i in zip(Qe.code, Qe.i)]
    newhi = c > c.shift(1).rolling(250, min_periods=200).max()
    first = newhi & (newhi.shift(1).rolling(60, min_periods=1).sum() == 0)
    it_codes = set(sect[sect == "IT"].index)

    rows = []
    starts = list(range(260, N - HOLD - 2, 20))
    for i in starts:
        t = idx[i]
        u = liq(i)
        row = dict(d=t)
        # 기준: 무작위 5종목(상위 300) 20번 평균, v1 비슷(60일 모멘텀 + 52주 고점 16종목)
        rng = np.random.default_rng(i)
        row["기준_무작위5"] = np.mean([fwd(i, rng.choice(np.array(u), K, replace=False)) for _ in range(20)])
        hi52 = (c.iloc[i] / c.iloc[i - 249:i + 1].max()).reindex(u)
        sc = R60.iloc[i].reindex(u).rank(pct=True) + hi52.rank(pct=True)
        v1like = set(sc.nlargest(16).index)
        row["기준_v1비슷16"] = fwd(i, list(v1like))
        # 1 수주잔고: 최근 120일 안에 공시된 것 중 (수주잔고 증가율 − 매출 증가율) 상위 5, 거래대금 상위 500 안
        b = BL[(BL.filed <= t) & (BL.filed > t - pd.Timedelta(days=120))].sort_values("filed").groupby("code").tail(1)
        b = b[b.code.isin(liq(i, 500))]
        row["1_수주잔고"] = fwd(i, b.nlargest(K, "gap").code) if (t >= pd.Timestamp("2016-06-01") and len(b) >= 3) else np.nan
        # 2 오토인코더 + 국면 (월말 예측, 그날까지 나온 최신)
        a = latest_row(A51, t)
        row["2_오토인코더국면"] = fwd(i, a.reindex(u).dropna().nlargest(K).index) if a is not None and (t - A51.index[A51.index <= t][-1]).days < 40 else np.nan
        # 3 트리 + 국면 (주간)
        p = latest_row(T37, t)
        row["3_트리국면"] = fwd(i, p.reindex(u).dropna().nlargest(K).index) if p is not None and (t - T37.index[T37.index <= t][-1]).days < 14 else np.nan
        # 4·5 테마 묶음
        w = r.iloc[i - 59:i + 1][u].dropna(axis=1, thresh=55).fillna(0)
        if w.shape[1] >= 100:
            C = np.nan_to_num(np.corrcoef(w.values.T))
            lab = fcluster(linkage(squareform(np.clip(1 - C, 0, 2), checks=False), "average"), t=0.65, criterion="distance")
            L = pd.Series(lab, w.columns)
            sz = L.value_counts()
            good = sz[sz >= 4].index
            if len(good):
                m60 = R60.iloc[i].reindex(L.index).groupby(L).mean().reindex(good).sort_values(ascending=False)
                m10 = R10.iloc[i].reindex(L.index).groupby(L).mean()
                top = m60.index[:5]
                rest = [cl for cl in top if m10[cl] < 0]
                if rest:
                    cl = min(rest, key=lambda x: m10[x])
                    mem = L[L == cl].index
                    row["4_테마눌림대장"] = fwd(i, a60.iloc[i].reindex(mem).dropna().nlargest(4).index)
                mem = L[L == m60.index[0]].index
                row["5_테마저변동대장"] = fwd(i, vol60.iloc[i].reindex(mem).dropna().nsmallest(4).index)
                row["참고_테마1등대장"] = fwd(i, a60.iloc[i].reindex(mem).dropna().nlargest(4).index)
        # 6 52주 신고가 첫 돌파 5~10일 전 + 지금 고점 대비 3~10% 눌림
        fb = first.iloc[i - 10:i - 4][u].any()
        pull = c.iloc[i][u] / c.iloc[i - 10:i + 1][u].max()
        cand = fb[fb].index.intersection(pull[(pull >= 0.90) & (pull <= 0.97)].index)
        row["6_신고가눌림"] = fwd(i, a60.iloc[i].reindex(cand).nlargest(K).index) if len(cand) else np.nan
        row["6_후보수"] = len(cand)
        # 7 대만 월매출 가속 → 한국 IT 섹터 거래대금 상위 4 (가속 아닐 땐 비움). 같은 종목 무조건 보유도 같이
        it = [x for x in a60.iloc[i].reindex(list(it_codes)).dropna().nlargest(4).index]
        tw = TW[TW.known <= t]
        if len(tw) and t >= pd.Timestamp("2002-07-01"):
            row["참고_한국IT4_항상"] = fwd(i, it)
            row["7_대만매출가속"] = fwd(i, it) if bool(tw.acc.iloc[-1]) else np.nan
            row["7_대만매출감속"] = fwd(i, it) if not bool(tw.acc.iloc[-1]) else np.nan
        # 8 ETF 신규 편입: 전월 대비 담은 ETF 수 증가 상위(2개 이상), 같으면 비중 합 증가
        j = dN.index.searchsorted(t, side="right") - 1
        if j >= 1 and (t - dN.index[j]).days < 40:
            n_ = dN.iloc[j].reindex(u).dropna()
            w_ = dW.iloc[j].reindex(n_.index).fillna(0)
            s = (n_ + w_.rank(pct=True) * 0.5)[n_ >= 2]
            row["8_ETF신규편입"] = fwd(i, s.nlargest(K).index) if len(s) else np.nan
        # 10 전년 같은 분기 영업이익 개선 + 공시 뒤 덜 반응 (최근 20일 안에 공시, 반응 = 공시 전후 3일 초과)
        e = Qe[(Qe.i >= i - 20) & (Qe.i <= i - 1) & Qe.code.isin(liq(i, 500))]
        if len(e) >= 20:
            e = e[e.g >= e.g.quantile(0.8)]
            e = e[e.s3 <= e.s3.median()]
            row["10_이익개선덜반응"] = fwd(i, e.nlargest(K, "g").code)
            row["참고_이익개선만"] = fwd(i, Qe[(Qe.i >= i - 20) & (Qe.i <= i - 1) & Qe.code.isin(liq(i, 500))].nlargest(K, "g").code)
        # 코어와 겹침(위성이 코어와 다른 종목을 고르는지)
        rows.append(row)
    return pd.DataFrame(rows).set_index("d")


def stats(s, ntrial):
    s = s.dropna()
    n = len(s)
    if n < 10:
        return dict(n=n)
    m, sd = s.mean(), s.std()
    sr = m / sd                                  # 구간 샤프(40일)
    emax = (1 - 0.5772) * norm.ppf(1 - 1 / ntrial) + 0.5772 * norm.ppf(1 - 1 / (ntrial * np.e)) if ntrial > 1 else 0.0
    sr0 = emax / np.sqrt(n)                      # 시도 수만큼 운으로 나올 최대 샤프
    ann = np.sqrt(252 / HOLD)
    return dict(n=n, 평균초과=m * 100, 이긴비율=(s > 0).mean() * 100, t=m / sd * np.sqrt(n),
                샤프_연율=sr * ann, 깎은샤프_연율=(sr - sr0) * ann, 오등수준_25p=(s > 0.25).mean() * 100)


if __name__ == "__main__":
    R = run()
    R.to_csv(H / "1_거름_구간.csv", encoding="utf-8-sig")
    cand = [k for k in R.columns if k[0].isdigit() and not k.endswith("후보수")]
    ntrial = len(cand) + 3          # 후보 9개 + 참고 변형 3개(테마1등·이익개선만·IT 항상)
    out = []
    for k in [x for x in R.columns if not x.endswith("후보수")]:
        for nm, s in [("전체", R[k]), ("2016~", R[k][R.index >= "2016-01-01"]), ("2021~", R[k][R.index >= "2021-01-01"])]:
            out.append(dict(후보=k, 기간=nm, **stats(s, ntrial)))
    T = pd.DataFrame(out).round(2)
    T.to_csv(H / "1_거름_요약.csv", index=False, encoding="utf-8-sig")
    say(f"## E11 위성 후보 1차 거름 ({TAG}), 40일 보유·비용 0.4%·i+1일 매수, 시도 수 {ntrial}")
    say(T.to_string())
    say("6번 후보 수 중앙값", R["6_후보수"].median())
    (H / "1_거름_출력.txt").write_text("\n".join(out_txt), encoding="utf-8")
