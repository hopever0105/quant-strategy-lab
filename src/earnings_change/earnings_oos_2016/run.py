# 분기 이익 신호(장부 50번)를 2016-05~2019-04 신호에 그대로 적용. winner_traits/v2_step2·3 의 식을 옮겨 옴(asof 는 원래 함수를 직접 부름)
import _paths, sys, json, warnings, importlib.util as iu
import numpy as np, pandas as pd
warnings.filterwarnings("ignore"); sys.path.insert(0, str(_paths.STRAT / "winner_traits"))
import ap_lib as A, ohlc_panel, statsmodels.api as sm, v2_lib as V
H = _paths.HERE; RES = H / "results"; FEAT = "분기영업이익변화_매출"; ST = _paths.STRAT
def nw(x, l=3):
    x = pd.Series(x).dropna(); m = sm.OLS(x.values, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": l}); return float(m.params[0]), float(m.tvalues[0])
# ---------- 분기 표: 원래 load_quarters 와 같은 식, 구간만 2015~2019. filed_* 와 전년 값 접수일(py_filed)을 함께 보관
def quarters():
    fn = H / "work/quarters.pkl"
    if fn.exists(): return pd.read_pickle(fn)
    ids = ", ".join(repr(x) for x in V.OP_IDS + V.REV_IDS)
    r = A.sql(f"SELECT 종목코드, 사업연도, 보고서, 재무구분, 표구분, 계정ID, 당기금액, 당기누적금액, 접수일 FROM dart_fs_raw WHERE 사업연도<=2019 AND 표구분 IN ('IS','CIS') AND 계정ID IN ({ids})")
    r["항목"] = np.where(r["계정ID"].isin(V.OP_IDS), "op", "rev"); r["접수일"] = pd.to_datetime(r["접수일"])
    r["_o"] = (r["재무구분"] != "CFS").astype(int) * 2 + (r["표구분"] != "IS").astype(int)
    r = r.sort_values(["종목코드", "사업연도", "보고서", "항목", "_o"], kind="stable").dropna(subset=["당기금액"]).drop_duplicates(["종목코드", "사업연도", "보고서", "항목"])
    num = lambda s: pd.to_numeric(pd.Series([s]).astype(str).str.replace(",", ""), errors="coerce").iloc[0]
    P = []; chk = []
    for l in open(H / "work/prev.jsonl", encoding="utf-8"):
        j = json.loads(l); c, y, rp, fd = j["k"]; got = {}
        for x in sorted(j["v"], key=lambda x: x["sj_div"] != "IS"):
            it = "op" if x["account_id"] in V.OP_IDS else "rev"
            if it in got or pd.isna(num(x["thstrm_amount"])): continue
            q = num(x["frmtrm_q_amount"]); q = num(x["frmtrm_amount"]) if pd.isna(q) else q
            got[it] = (q, num(x["frmtrm_add_amount"]), num(x["thstrm_amount"]))
        for it, (q, cum, now) in got.items(): (P if y == 2016 else chk).append((c, y - 1, rp, it, q, cum, now))
    cols = ["종목코드", "사업연도", "보고서", "항목", "당기금액", "당기누적금액", "now"]
    P = pd.DataFrame(P, columns=cols); chk = pd.DataFrame(chk, columns=cols); chk.to_pickle(H / "work/chk.pkl"); P.to_pickle(H / "work/P.pkl")
    # 2016년 보고서에 적힌 전년 값 → 2015년 줄로. 접수일은 비워 두어 2015년 분기 자체는 신호로 쓰이지 않게 하고, 전년 비교에만 씀
    have = set(map(tuple, r[["종목코드", "사업연도", "보고서", "항목"]].values)); P = P[[tuple(k) not in have for k in P[cols[:4]].values]]
    r = pd.concat([r, P.drop(columns="now").dropna(subset=["당기금액"]).assign(접수일=pd.NaT)], ignore_index=True)
    rows = []
    for (code, y, it), g in r.groupby(["종목코드", "사업연도", "항목"]):
        g = g.set_index("보고서"); get = lambda k, c="당기금액": float(g.loc[k, c]) if k in g.index and pd.notna(g.loc[k, c]) else np.nan
        dte = lambda k: g.loc[k, "접수일"] if k in g.index else pd.NaT
        q1, q2, q3, cum = get("11013"), get("11012"), get("11014"), get("11014", "당기누적금액")
        if np.isnan(cum) and not any(np.isnan([q1, q2, q3])): cum = q1 + q2 + q3
        an = get("11011"); q4 = an - cum if not (np.isnan(an) or np.isnan(cum)) else np.nan
        for q, v, d, d2 in ((1, q1, dte("11013"), dte("11013")), (2, q2, dte("11012"), dte("11012")), (3, q3, dte("11014"), dte("11014")), (4, q4, dte("11011"), max([x for x in (dte("11011"), dte("11014")) if pd.notna(x)], default=pd.NaT))):
            if not np.isnan(v): rows.append((code, int(y), q, it, v, d, d2))
    Q = pd.DataFrame(rows, columns=["code", "y", "q", "item", "val", "filed", "last"]).pivot_table(index=["code", "y", "q"], columns="item", values=["val", "filed", "last"], aggfunc="first", dropna=False)
    Q = Q.dropna(how="all"); Q.columns = [f"{a}_{b}" for a, b in Q.columns]; Q = Q.reset_index()
    Q["filed"] = Q[["filed_op", "filed_rev"]].min(axis=1); Q["last"] = Q[["last_op", "last_rev"]].max(axis=1); Q["qi"] = Q.y * 4 + Q.q - 1
    Q = Q.rename(columns={"val_op": "op", "val_rev": "rev"})[["code", "y", "q", "qi", "op", "rev", "filed", "last"]]
    p = Q[["code", "qi", "op", "rev", "last"]].copy(); p["qi"] += 4
    Q = Q.merge(p.rename(columns={"op": "op_py", "rev": "rev_py", "last": "py_last"}), on=["code", "qi"], how="left"); Q.to_pickle(fn); return Q
o = ohlc_panel.load(log=lambda *a: None); c = o["c"].astype("float64").where(o["c"] > 0); amt20 = o["amt"].astype("float64").rolling(20, min_periods=10).mean(); days = c.index
sp = iu.spec_from_file_location("rr", _paths.QUANT / "strategies/risk_ratio_rank/data.py"); rr = iu.module_from_spec(sp); sp.loader.exec_module(rr)
info = rr.load_info(c.columns); common = (info["common"] & (info["market"].fillna("?") != "KONEX")).reindex(c.columns).fillna(False).values
def mcap(ds):
    q = ",".join(f"'{d:%Y-%m-%d}'" for d in ds); m = A.sql(f"SELECT BAS_DD d, ISU_CD code, MKTCAP v FROM krx_stock_daily WHERE BAS_DD IN ({q})"); m["d"] = pd.to_datetime(m.d); return m.drop_duplicates(["d", "code"]).pivot(index="d", columns="code", values="v").astype(float)
def build(lo, hi, Q):
    me = [days[days <= d][-1] for d in c.loc[lo:hi].resample("ME").last().index]; mc = mcap(me); M = {}
    for t in me:
        U = c.columns[c.loc[t].notna().values & (amt20.loc[t] >= 3e8).values & common]; a = V.asof(Q, t, codes=set(U)); d = pd.DataFrame(index=U)
        d[FEAT] = pd.to_numeric(a[FEAT], errors="coerce").reindex(U); d["시총"] = mc.loc[t].reindex(U) if t in mc.index else np.nan
        if "py_last" in Q:
            x = Q[(Q.filed < t) & Q.code.isin(U)].sort_values(["code", "qi"]).groupby("code").tail(1).set_index("code"); d["샘"] = ((x.py_last >= t) | (x["last"] >= t)).reindex(U).fillna(False)
        M[t] = d
    return M
def port(M, cost=.0025, hold=3, big=0, trim=False, noleak=False, shift=0):
    ms = sorted(M); en = {t: days[days.get_loc(t) + 1] for t in ms}; tr = []; rows = []
    for t, t1 in zip(ms[:-1], ms[1:]):
        d = M[t]; d = d.nlargest(big, "시총") if big else d; s = d[FEAT].dropna()
        if noleak: s = s[~d["샘"].reindex(s.index)]
        q = s.rank(pct=True); new = list(q[q > .8].index); tr.append(set(new)); i0, i1 = days.get_loc(en[t]), days.get_loc(en[t1])
        R = (c.iloc[i0:i1 + 1].ffill().iloc[-1] / c.iloc[i0] - 1)
        if trim: u = R.reindex(d.index); R = R.where(~(R > u.quantile(.99)))
        g = np.mean([R.reindex(sorted(x)).mean() if len(R.reindex(sorted(x)).dropna()) else 0. for x in tr[-hold:]]); prev = tr[-2] if len(tr) > 1 else set()
        turn = len(set(new) - prev) / max(len(new), 1) if prev else 1.; net = g - turn * cost * 2 / hold; r = R.reindex(d.index); qq = R.reindex(s.index).groupby(pd.qcut(s.rank(method="first"), 5, labels=False)).mean()
        rows.append(dict(월=t1, 신호월=t, 전략=net, 전체=r.mean(), 신호있는것=R.reindex(s.index).mean(), 자료없음=r.drop(s.index).mean(), 종목수=len(new), 대상=len(d), 신호=len(s), 회전=turn, q5q1=qq[4] - qq[0], **{f"Q{k+1}": qq[k] for k in range(5)}))
    return pd.DataFrame(rows).set_index("월").iloc[2:]
