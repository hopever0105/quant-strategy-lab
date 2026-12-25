# -*- coding: utf-8 -*-
"""BRAIN ⑩ 군집(클러스터링) — 공통 코드 (1-6)

재사용(규칙 9: 쓰기 전에 step0_check.py 로 기준값 점검)
- ml_knn_svm/ks_lib.py : 1-4 주간 표본(df_W)·월말 행 표시·1-4 예측 불러오기·전략 평가 묶음
- ml_tree_rank/tr_lib.py : strat(월 리밸런싱 상위 10%·버퍼·평가·월 IC)
- ml_cv_label/cv_bt.py : month_points·weights_from·evaluate·요인(factors, freg)
- denoise_lab/dn_lib.py : month_ends·uni_at·dm_prep·ew_uni·alpha_vs
- dual_momentum/engine.py : backtest·metrics

정의
- 수익 창: 리밸런싱일 t 의 '전날'까지 252거래일 일간 수익(하루 늦춤). 그 창에서 관측 200일 미만 종목은 '창 부족'.
- 상관: 종목별로 창 안 평균을 빼고 결측(거래 안 한 날)을 0 으로 채운 뒤 표본 상관.
- 거리: √(0.5 × (1 − 상관)). 계층 군집(scipy linkage, 기본 평균 연결) → fcluster(maxclust=K).
- HRP(López de Prado 2016): 거리로 단일 연결 군집 → 잎 순서(준대각화) → 둘로 나누며 각 쪽 '역분산 가중 묶음의 분산' 역수 비율로 몫.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.spatial.distance import squareform

HERE = Path(__file__).resolve().parent
STRAT = HERE.parent
sys.path.insert(0, str(STRAT / "ml_knn_svm"))
import ks_lib as K     # noqa: E402

T = K.T
M, E, CB, L, D = T.M, T.E, T.CB, T.L, T.D
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
CHART = HERE / "charts"
CHART.mkdir(exist_ok=True)
WORK = HERE / "work"
WORK.mkdir(exist_ok=True)
JOB = Path(os.environ.get("QUANT_HOME", "quant")).parent


def p(s):
    print(s, flush=True)


# ---------------------------------------------------------------- 수익 창·상관·군집
def window(mk, t, codes, n=252, min_obs=200, lag=1):
    """리밸런싱일 t 기준, t 에서 lag 거래일 앞까지 n 거래일 일간 수익(날짜 × 종목). 관측 부족 종목 제외.
    반환 (X: 평균 뺀·결측 0 채운 수익 ndarray, ok_codes, sd: 일간 표준편차(관측일 기준))"""
    C = mk["C"]
    R = mk["R"]
    i = C.index.get_loc(t)
    a, b = max(i - lag - n + 1, 0), i - lag + 1
    codes = [c for c in codes if c in R.columns]
    Rw = R.iloc[a:b][codes].astype("float64")
    Cw = C.iloc[a:b][codes]
    obs = Cw.notna() & Rw.notna()
    Rw = Rw.where(obs)
    cnt = obs.sum()
    ok = cnt[cnt >= min_obs].index
    Rw = Rw[ok]
    mu = Rw.mean()
    sd = Rw.std()
    ok2 = sd[sd > 0].index
    X = (Rw[ok2] - mu[ok2]).fillna(0.0).values
    return X, list(ok2), sd[ok2].values


def corr_from(X):
    s = X.std(axis=0)
    Z = X / s
    Cm = (Z.T @ Z) / len(Z)
    np.fill_diagonal(Cm, 1.0)
    return np.clip(Cm, -1.0, 1.0)


def dist_from(Cm):
    Dm = np.sqrt(np.clip(0.5 * (1.0 - Cm), 0.0, None))
    np.fill_diagonal(Dm, 0.0)
    return Dm


def link(Cm, method="average"):
    return linkage(squareform(dist_from(Cm), checks=False), method=method)


def clusters(Z, k):
    return fcluster(Z, t=k, criterion="maxclust")


def hrp_weights(cov, order):
    """재귀 이분(López de Prado). cov: 공분산, order: 준대각화 순서(잎 순서)"""
    w = pd.Series(1.0, index=order)
    items = [list(order)]
    while items:
        nxt = []
        for it in items:
            if len(it) <= 1:
                continue
            h = len(it) // 2
            a, b = it[:h], it[h:]
            va = _cvar(cov, a)
            vb = _cvar(cov, b)
            alpha = 1.0 - va / (va + vb)
            w[a] *= alpha
            w[b] *= 1.0 - alpha
            nxt += [a, b]
        items = nxt
    return w


def _cvar(cov, idx):
    c = cov[np.ix_(idx, idx)]
    iv = 1.0 / np.diag(c)
    iv = iv / iv.sum()
    return float(iv @ c @ iv)


def resid_market(X, n_pc=1):
    """시장 요인을 뺀 잔차: n_pc=1 이면 날짜별 종목 평균 수익(동일가중 시장)에 회귀한 잔차,
    n_pc>=2 면 상관행렬 주성분 앞 n_pc 개를 뺀 잔차(표준화 수익 기준)"""
    if n_pc == 1:
        m = X.mean(axis=1, keepdims=True)
        beta = (X * m).sum(axis=0) / (m * m).sum()
        return X - m * beta[None, :]
    s = X.std(axis=0)
    Z = X / s
    U_, S_, Vt = np.linalg.svd(Z, full_matrices=False)
    Zr = Z - (U_[:, :n_pc] * S_[:n_pc]) @ Vt[:n_pc]
    return Zr * s


def cluster_table(mk, dates_uni, ks=(5, 10, 20, 40), methods=("average",), tag="me", resid=0, log=p):
    """날짜마다 군집 번호(종목 × K·연결 방식) + 창 표준편차. 캐시 work/cl_<시장>_<tag>.pkl
    dates_uni: {t: 유니버스 종목 목록}. resid=n(>0) 이면 시장 요인(n=1 동일가중 시장, n>=2 주성분 n 개) 뺀 잔차 상관으로 군집"""
    fn = WORK / f"cl_{mk['name']}_{tag}.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    out = {}
    t0 = time.time()
    for j, (t, codes) in enumerate(sorted(dates_uni.items())):
        if mk["C"].index.get_loc(t) < 300:
            continue
        X, ok, sd = window(mk, t, list(codes))
        if len(ok) < 50:
            continue
        Cm = corr_from(resid_market(X, resid) if resid else X)
        df = pd.DataFrame({"sd": sd}, index=pd.Index(ok, name="code"))
        for m in methods:
            Z = link(Cm, m)
            for k in ks:
                df[f"{m[:2]}{k}"] = clusters(Z, k)
        df["avg_corr"] = (Cm.sum(axis=1) - 1) / (len(ok) - 1)
        out[t] = df
        if log and j % 40 == 0:
            log(f"  군집 {mk['name']} {tag} {t.date()} 종목 {len(ok)} 평균 상관 {df['avg_corr'].mean():.3f} {time.time() - t0:.0f}초")
    pd.to_pickle(out, fn)
    return out


# ---------------------------------------------------------------- A. 분산 포트폴리오
def alloc(mk, t, codes, kind, ctab=None, k=20, method="average", shrink=0.0, n=252, excl=None):
    """t 의 비중(Series). kind: ew / iv(역변동성) / cew(군집 동일가중) / civ(군집 몫 같게·군집 안 역변동성) /
    crp(군집 몫 = 군집 역분산, 군집 안 역변동성) / hrp / hrp_wa / hrp_wr.
    excl=q 이면 ctab[t] 의 종목 평균 상관(avg_corr) 하위 q 비율 종목을 먼저 뺌(외톨이 제외)"""
    codes = list(codes)
    if excl:
        ac = ctab[t]["avg_corr"].reindex(codes)
        codes = list(ac[ac > ac.quantile(excl)].index)
    X, ok, sd = window(mk, t, codes, n=n, min_obs=200 if n == 252 else int(n * 0.8))
    if kind == "ew":
        return pd.Series(1.0 / len(ok), index=ok)
    if kind == "iv":
        w = 1.0 / sd
        return pd.Series(w / w.sum(), index=ok)
    if kind in ("cew", "civ", "crp"):
        cl = ctab[t][f"{method[:2]}{k}"].reindex(ok).values
        s = pd.Series(1.0 / sd if kind != "cew" else np.ones(len(ok)), index=ok)
        w = s / s.groupby(cl).transform("sum")
        if kind == "crp":
            cov = np.cov(X, rowvar=False)
            share = {}
            for c in np.unique(cl):
                ix = np.where(cl == c)[0]
                wi = w.values[ix]
                share[c] = 1.0 / float(wi @ cov[np.ix_(ix, ix)] @ wi)
            sh = pd.Series(share)
            sh = sh / sh.sum()
            w = w * pd.Series(cl, index=ok).map(sh)
        else:
            w = w / len(np.unique(cl))
        return w / w.sum()
    if kind.startswith("hrp"):
        # hrp = 단일 연결(원 논문), hrp_wa = 와드 연결, hrp_wr = 시장 뺀 잔차 상관 + 와드 연결
        cov = np.cov(X, rowvar=False)
        if shrink > 0:
            cov = (1 - shrink) * cov + shrink * np.diag(np.diag(cov))
        if kind == "hrp_wr":
            Cm = corr_from(resid_market(X, 1))
        else:
            Cm = corr_from(X)
        order = list(leaves_list(link(Cm, "single" if kind == "hrp" else "ward")))
        w = hrp_weights(cov, order).sort_index().values
        return pd.Series(w / w.sum(), index=ok)
    raise ValueError(kind)


def run_alloc(mk, pp, kinds, ctab, ew_base, k=20, method="average", cost_mult=1.0, tagp="", lag_days=0, log=p, ff=None,
              n=252, shrink=0.0, excl=None, ctab_excl=None):
    """pp = L.dm_prep(...). 반환 (지표 행 목록, {이름: 일간 수익}, {이름: 비중 dict})"""
    R = mk["R"].astype("float64").fillna(0.0)
    cidx = mk["C"].index
    rows, rets, Ws = [], {}, {}
    for kind in kinds:
        t0 = time.time()
        W = {}
        for t, u in pp["uni"].items():
            if t not in ctab:
                continue
            if excl:
                u = [c for c in u if c in ctab_excl[t].index]
                ac = ctab_excl[t]["avg_corr"].reindex(u)
                u = list(ac[ac > ac.quantile(excl)].index)
            w = alloc(mk, t, u, kind, ctab, k=k, method=method, n=n, shrink=shrink)
            key = t if lag_days == 0 else cidx[cidx.get_loc(t) + lag_days]
            W[key] = w
        res = E.backtest(R, mk["rf"], W, cost=mk["cost"] * cost_mult, end=pp["end"])
        r = res["ret"]
        name = f"{tagp}{kind}"
        met = E.metrics(r, mk["rf"], bench=mk["bench"], turn=res["turn"], trades=res["trades"], name=name)
        a, tv = L.alpha_vs(r, ew_base, mk["rf"])
        neff = np.mean([1.0 / (w ** 2).sum() for w in W.values()])
        mxw = np.mean([w.max() for w in W.values()])
        met.update({"시장": mk["name"], "설정": name, "동일가중 대비 알파": a, "동일가중 대비 t": tv, "유효 종목 수": neff,
                    "최대 비중 평균": mxw, "보유 종목 수": np.mean([len(w) for w in W.values()])})
        if ff is not None:
            f, cols = ff
            fr = CB.freg(r, f, cols)
            met.update({"요인 알파(연)": fr["알파(연)"], "요인 알파 t": fr["알파t"], "LVOL 노출": fr.get("LVOL"),
                        "LVOL t": fr.get("LVOL_t"), "시장 노출": fr.get(cols[0])})
        for seg, s0, s1 in [("앞", "2005-01-01", "2013-01-01"), ("뒤", "2013-01-01", "2027-01-01")]:
            rs = r[(r.index >= s0) & (r.index < s1)]
            met[f"{seg} 연수익"] = (1 + rs).prod() ** (252 / len(rs)) - 1
            met[f"{seg} 변동성"] = rs.std() * np.sqrt(252)
        rows.append(met)
        rets[name] = r
        Ws[name] = W
        if log:
            log(f"{mk['name']} {name:14s} 연 {met['연수익(CAGR)']:.1%} 변동 {met['변동성']:.1%} 샤프 {met['샤프']:.2f} "
                f"낙폭 {met['최대낙폭']:.0%} EW대비 {a:+.1%}(t {tv:.2f}) 회전 {met.get('연 회전율(편도)', np.nan):.2f} "
                f"유효N {neff:.0f} 최대w {mxw:.2%} {time.time() - t0:.0f}초")
    return rows, rets, Ws


def risk_contrib_by_cluster(mk, W, ctab, k=20, method="average"):
    """리밸런싱일마다 포트폴리오 분산 중 가장 큰 군집이 차지하는 몫(창 공분산 기준) 평균"""
    out = []
    for t, w in W.items():
        if t not in ctab:
            continue
        X, ok, sd = window(mk, t, list(w.index))
        cov = np.cov(X, rowvar=False)
        wv = w.reindex(ok).fillna(0).values
        mrc = wv * (cov @ wv)
        tot = mrc.sum()
        cl = ctab[t][f"{method[:2]}{k}"].reindex(ok).values
        s = pd.Series(mrc, index=ok).groupby(cl).sum() / tot
        out.append({"d": t, "최대 군집 위험 몫": s.max(), "예측 변동성(연)": np.sqrt(tot * 252)})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- B. 군집 안 중립화
SIGS = {"rev5": ("r5", -1), "rev21": ("r21", -1), "lowivol": ("ivol", -1), "lowvol60": ("vol60", -1),
        "lowmax21": ("max21", -1), "mom12_1": ("mom12_1", 1), "hi52": ("hi52", 1)}


def kr_sector():
    """kor_sector 최신 기준일 업종(CMP_CD → SEC_NM_KOR). 2026-10~11 시점 표 하나뿐(과거 업종 변경·상장폐지 종목 없음)"""
    fn = WORK / "sector_KR.pkl"
    if fn.exists():
        return pd.read_pickle(fn)
    env = {}
    for line in (JOB / "quant" / ".env").read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.strip().startswith("#"):
            a, b = line.split("=", 1)
            env[a.strip()] = b.strip().strip('"').strip("'")
    from sqlalchemy import create_engine, text
    from urllib.parse import quote_plus
    eng = create_engine(f"mysql+pymysql://{env['DB_USER']}:{quote_plus(env['DB_PASSWORD'])}@{env['DB_HOST']}:{env.get('DB_PORT', 3306)}/{env['DB_NAME']}")
    with eng.connect() as c:
        s = pd.read_sql(text("SELECT CMP_CD, SEC_NM_KOR, 기준일 FROM kor_sector"), c)
    s = s.sort_values("기준일").drop_duplicates("CMP_CD", keep="last").set_index("CMP_CD")["SEC_NM_KOR"]
    pd.to_pickle(s, fn)
    return s


def month_rows(df):
    return df[df["is_m"].values & (df["d"] >= "2005-01-01").values].copy()


def neutralize(mm, col, ctab, kind, k=20, method="average", sector=None, min_size=1):
    """월말 행 mm 의 col(값이 클수록 매수)을 kind 별로 바꿈.
    raw = 날짜 평균만 뺌 / cl = 군집 안 평균 뺌 / sec = 업종 안 평균 뺌(업종 빈 종목은 날짜 평균만) /
    clz = 군집 안 평균 빼고 군집 안 표준편차로 나눔. 창 부족(군집 없음) 종목은 날짜 평균만.
    min_size: 이보다 작은 군집은 중립화하지 않음(날짜 평균만)"""
    x = mm[col].astype("float64")
    dm = x - mm.groupby("d")[col].transform("mean")
    if kind == "raw":
        return dm.values
    if kind == "sec":
        g = mm["code"].map(sector)
        has = g.notna()
        key = mm["d"].astype(str) + "|" + g.fillna("")
        gm = x.groupby(key).transform("mean")
        gn = x.groupby(key).transform("size")
        out = np.where(has & (gn >= max(min_size, 2)), x - gm, dm)
        return out
    cl = cluster_of(mm, ctab, k, method)
    has = cl.notna()
    key = mm["d"].astype(str) + "|" + cl.fillna(-1).astype(int).astype(str)
    gm = x.groupby(key).transform("mean")
    gn = x.groupby(key).transform("size")
    use = has & (gn >= max(min_size, 2))
    if kind == "clz":
        gs = x.groupby(key).transform("std").replace(0, np.nan)
        z = (x - gm) / gs
        return np.where(use & z.notna(), z * 0.29, dm)
    return np.where(use, x - gm, dm)


def cluster_of(mm, ctab, k=20, method="average"):
    col = f"{method[:2]}{k}"
    parts = []
    for d, g in mm.groupby("d"):
        if d in ctab:
            parts.append(g["code"].map(ctab[d][col]))
        else:
            parts.append(pd.Series(np.nan, index=g.index))
    return pd.concat(parts).reindex(mm.index)


def pr_from(df, mm, vals):
    """T.strat 입력(표본 DataFrame: d, code, ret, rk, t1, p — 월말 행만 p)"""
    out = mm[["d", "code", "ret", "rk", "t1"]].copy()
    out["p"] = vals
    return out
