# -*- coding: utf-8 -*-
"""E11 3단계: 코어 v1(한도 여유판) + 위성 + 현금, 대회 14개 채점 (2026-12-12).

코어 = E7/E10 의 v1(첫 주 삼성 20·하닉 15·모멘텀 → 5일 수익 <0% 리셋 → E4 + 51번 5항 수식 섞기), 한도 여유판(e11_check 와 같은 이중 차감 되돌림).
위성 = 1차 거름에서 살아남은 신호로 고른 종목(최대 K개 동일가중), 6일차(첫 주 공격 끝) 이후 freq 영업일마다 다시 고름.
  bl 수주잔고(최근 120일 안 공시, 수주잔고 증가율 − 매출 증가율 상위, 매수 가능 + 거래대금 상위 500)
  ae 조건부 오토인코더 + 국면(월말 예측 시드 6개 평균 순위, 40일 안에 나온 최신, 거래대금 상위 300)
  nh 52주 신고가 첫 돌파 5~10일 뒤 고점 대비 3~10% 눌림(거래대금 상위 300, 거래대금 큰 순)
현금 = 코스피가 60일 이동평균 아래면 전체 비중 × (1 − cash_dn), 위면 × (1 − cash_up). 6일차 이후만.
위성 비중 = sat × (코어 편입비 / 0.95), 코어는 (1 − sat) 로 줄임. 섹터 한도에 걸리면 다음 순위 종목.
학습 = 0~9회, 검증 = 10~13회. 실행: python e11_contest.py <단계 r0|a1|b1|...>
"""
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ["BUF"] = "1"
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parents[3]
ST = ROOT / "2_포트폴리오" / "01_퀀트전략" / "strategies"
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(EXP / "E10_코어위성"))
import e10_run as R10  # noqa: E402
import common_bt as X  # noqa: E402

X.sector_caps = R10._sc            # 이중 차감 되돌림(공용코드_버그기록 2026-12-12)
R7, R4, R5 = R10.R7, R10.R4, R10.R5
_mk = R10._mk7
CFG = {}
_C = {}


def _ae():
    if "ae" not in _C:
        out = []
        for f in ["pred_KR_mkt600.pkl", "pred_KR_mkt600_s345.pkl"]:
            p = pd.read_pickle(ST / "cond_autoencoder" / "work" / f).dropna(subset=["p"]).copy()
            p["rkp"] = p.groupby("d")["p"].rank(pct=True)
            out.append(p.set_index(["d", "code"])["rkp"])
        _C["ae"] = pd.concat(out, axis=1).mean(axis=1).unstack().sort_index()
    return _C["ae"]


def _bl():
    if "bl" not in _C:
        _C["bl"] = pd.read_pickle(ST / "order_backlog" / "data" / "kr_panel.pkl").dropna(subset=["gap", "filed"])
    return _C["bl"]


def _base():
    if "base" not in _C:
        P = X.panel()
        c = P["c"]
        a60 = P["amt"].rolling(60, min_periods=40).mean()
        newhi = c > c.shift(1).rolling(250, min_periods=200).max()
        first = newhi & (newhi.shift(1).rolling(60, min_periods=1).sum() == 0)
        k = P["kospi"]
        k = k.reindex(c.index).ffill() if isinstance(k, pd.Series) else k
        _C["base"] = dict(a60=a60, first=first, kdown=(k < k.rolling(60, min_periods=40).mean()))
    return _C["base"]


def pick(kind, t):
    P = X.panel()
    B = _base()
    i = P["c"].index.get_loc(t)
    el = P["elig"].loc[t]
    a = B["a60"].loc[t][el].dropna()
    u300, u500 = a.nlargest(300).index, a.nlargest(500).index
    if kind == "bl":
        b = _bl()
        b = b[(b.filed <= t) & (b.filed > t - pd.Timedelta(days=120))].sort_values("filed").groupby("code").tail(1)
        b = b[b.code.isin(u500)]
        return list(b.sort_values("gap", ascending=False).code)
    if kind == "ae":
        A = _ae()
        j = A.index.searchsorted(t, side="right") - 1
        if j < 0 or (t - A.index[j]).days >= 40:
            return []
        return list(A.iloc[j].reindex(u300).dropna().sort_values(ascending=False).index)
    if kind == "nh":
        c = P["c"]
        fb = B["first"].iloc[i - 10:i - 4][u300].any()
        pull = c.iloc[i][u300] / c.iloc[i - 10:i + 1][u300].max()
        cand = fb[fb].index.intersection(pull[(pull >= 0.90) & (pull <= 0.97)].index)
        return list(B["a60"].loc[t].reindex(cand).sort_values(ascending=False).index)
    if kind == "rnd":                         # 대조: 거래대금 상위 300 중 무작위
        rng = np.random.default_rng(t.toordinal() * 100 + CFG.get("seed", 0))
        return list(rng.permutation(np.array(u300)))
    raise ValueError(kind)


def make_strategy(**kw):
    inner_make = _mk(**kw)

    def make(ct):
        inner = inner_make(ct)
        st = {"core": None, "sat": pd.Series(dtype=float), "n": 0, "reg": None}

        def strat(t, i, cur_w):
            sat_kinds = CFG.get("sat", {})          # {"bl": 0.1, "ae": 0.1}
            share = sum(sat_kinds.values())
            K = CFG.get("K", 5)
            freq = CFG.get("freq", 5)
            cash_up, cash_dn = CFG.get("cash", (0.0, 0.0))
            sat_up_only = CFG.get("sat_up_only", False)
            if share <= 0 and cash_up == 0 and cash_dn == 0:
                return inner(t, i, cur_w)            # 위성·현금 없음 = v1 그대로
            active = i >= 5                         # 6일차부터 위성·현금
            down = bool(_base()["kdown"].loc[t]) if active else False
            s_now = share if (active and not (sat_up_only and down)) else 0.0
            expo_mult = (1 - (cash_dn if down else cash_up)) if active else 1.0
            sat_names = st["sat"].index
            core_cur = cur_w.drop([k for k in sat_names if k in cur_w.index], errors="ignore")
            scale = max(1e-9, (1 - s_now) * expo_mult)
            w = inner(t, i, core_cur / scale)
            changed = w is not None
            if w is not None:
                st["core"] = w
            if st["core"] is None:
                st["core"] = core_cur / scale
            reg = (down, s_now, expo_mult)
            if reg != st["reg"]:
                changed = True
                st["reg"] = reg
            if not active or s_now <= 0:
                if len(st["sat"]):
                    st["sat"] = pd.Series(dtype=float)
                    changed = True
                if not changed:
                    return None
                return X.apply_limits(st["core"] * scale, t)
            st["n"] += 1
            if st["n"] % freq == 1 or freq == 1 or not len(st["sat"]):
                core = st["core"]
                expo = min(1.0, core.sum() / 0.95)
                caps = X.sector_caps(t)
                sec = X.panel()["sector"]
                used = (core * scale).groupby(sec.reindex(core.index).fillna("확인필요")).sum()
                picks = {}
                for kind, sw in sat_kinds.items():
                    if sw <= 0:
                        continue
                    k_n = max(1, round(K * sw / share))
                    per = sw * expo * expo_mult / k_n
                    got = 0
                    for code in pick(kind, t):
                        if got >= k_n:
                            break
                        if code in picks:
                            continue
                        s = sec.get(code, "확인필요")
                        if used.get(s, 0) + per > caps.get(s, 0.10) + 1e-9:
                            continue
                        picks[code] = per
                        used[s] = used.get(s, 0) + per
                        got += 1
                st["sat"] = pd.Series(picks, dtype=float)
                changed = True
            if not changed:
                return None
            tot = (st["core"] * scale).add(st["sat"], fill_value=0)
            return X.apply_limits(tot, t)
        return strat
    return make


R4.make_strategy = make_strategy
R5.R4.make_strategy = make_strategy


def _task(args):
    name, cfg = args
    CFG.clear()
    CFG.update(cfg)
    X.BUY_COST, X.SELL_COST = 0.001 * cfg.get("costx", 1), 0.003 * cfg.get("costx", 1)
    d = R7._task((name, {}, R7.FIRST))
    for k in ["sat", "cash", "K", "freq", "sat_up_only"]:
        d[k] = json.dumps(cfg.get(k), ensure_ascii=False)
    return d


def summary(g):
    s = R7.summary(g)
    lr = g[g["round"] <= 9].groupby("설정", sort=False).pct.mean().round(1)
    vr = g[g["round"] >= 10].groupby("설정", sort=False).pct.mean().round(1)
    dn = g[g["round"].isin([4, 5, 12, 13])].groupby("설정", sort=False).pct.mean().round(1)
    s["학습_백분위"] = s.설정.map(lr)
    s["검증_백분위"] = s.설정.map(vr)
    s["하락장_백분위"] = s.설정.map(dn)
    return s


def run(stage, cfgs, show_valid=True):
    t0 = time.time()
    with Pool(max(1, min(7, (os.cpu_count() or 2) - 1))) as p:
        res = p.map(_task, cfgs, chunksize=1)
    g = pd.concat(res, ignore_index=True)
    g.to_csv(HERE / f"2_대회_{stage}_대회별.csv", index=False, encoding="utf-8-sig")
    s = summary(g)
    if not show_valid:                       # B 방식: 검증 대회는 보지 않음(파일에도 가림)
        s = s.drop(columns=["검증_백분위"])
    s.to_csv(HERE / f"2_대회_{stage}_요약.csv", index=False, encoding="utf-8-sig")
    print(s.to_string())
    print("초", round(time.time() - t0))
    return g, s


V1 = {}
STAGES = {
    "r0": [("v1", V1),
           ("v1+수주20", dict(sat={"bl": 0.2})),
           ("v1+오토20", dict(sat={"ae": 0.2})),
           ("v1+신고가눌림20", dict(sat={"nh": 0.2})),
           ("v1+수주10오토10", dict(sat={"bl": 0.1, "ae": 0.1}))],
}

if __name__ == "__main__":
    stage = sys.argv[1]
    cf = json.loads(sys.argv[2]) if len(sys.argv) > 2 else None
    cfgs = STAGES[stage] if cf is None else [tuple(x) for x in cf]
    run(stage, cfgs, show_valid=("--hide" not in sys.argv))
