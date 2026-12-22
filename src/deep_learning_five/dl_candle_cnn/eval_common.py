# -*- coding: utf-8 -*-
"""회차 공통 평가: 전략 표·확률 10분위·연도별·포트폴리오 데이터 검사·단순 특징과의 상관
python 에서 run(tag_prefix, preds={'이름': (시장, pred DataFrame, 옵션 dict)}) 로 부른다.
"""
import numpy as np
import pandas as pd

import cc_lib as C

CB, E = C.CB, C.E
_MK, _EW, _META = {}, {}, {}


def mk_of(name):
    if name not in _MK:
        _MK[name] = C.market(name)
        _META[name] = C.samples(_MK[name])[0]
    return _MK[name]


def ew_of(name, start):
    key = (name, start)
    if key not in _EW:
        _EW[key] = CB.ew_ret(mk_of(name), pd.Timestamp(start))
    return _EW[key]


def with_simple(name, pr):
    """예측에 단순 특징(r5, r20, vol20, cl20, cl1, vsurge) 붙이기"""
    m = _META[name][["d", "code", "r5", "r20", "vol20", "cl20", "cl1", "vsurge"]]
    return pr.merge(m, on=["d", "code"], how="left")


def port_check(mk, res, tag):
    r = res["ret"]
    r = r[r.index >= r.index[r.ne(0).argmax()]]
    b = mk["bench"].reindex(r.index).fillna(0)
    rows = [{"설정": tag, "항목": "포트 일간 상위 5일", "값": ", ".join(f"{d.date()} {v:+.1%}" for d, v in r.nlargest(5).items())},
            {"설정": tag, "항목": "포트 일간 하위 5일", "값": ", ".join(f"{d.date()} {v:+.1%}" for d, v in r.nsmallest(5).items())},
            {"설정": tag, "항목": f"변동성 / {mk['bench_name']} 변동성", "값": round(float(r.std() / b.std()), 2)}]
    return rows


def deciles(pr, score="p", target="ret"):
    x = pr[pr[score].notna() & pr[target].notna()].copy()
    x["q"] = x.groupby("d")[score].transform(lambda s: np.minimum((s.rank(pct=True) * 10).astype(int), 9) if len(s) > 20 else np.nan)
    ex = x[target] - x.groupby("d")[target].transform("mean")
    x["ex"] = ex
    g = x.groupby(["d", "q"])["ex"].mean().unstack()
    return g.mean() * 52, g.mean() / g.std() * np.sqrt(len(g))


def yearly(r):
    return (1 + r).groupby(r.index.year).prod() - 1


def run(prefix, items, cost_mults=(1.0,), log=print):
    """items: list of (태그, 시장, pred, kwargs(score,q,buffer,freq,target))"""
    rows, chk, ys, dec = [], [], {}, []
    for tag, name, pr, kw in items:
        mk = mk_of(name)
        start = pr["d"].min()
        ew = ew_of(name, start)
        for cm in cost_mults:
            met, res, W, WS = C.evaluate(mk, pr, ew, tag, cost_mult=cm, **kw)
            met["시장"] = name
            rows.append(met)
            if cm == 1.0:
                chk += port_check(mk, res, f"{name} {tag}")
                ys[f"{name} {tag}"] = yearly(res["ret"][res["ret"].index >= start])
        score = kw.get("score", "p")
        m, t = deciles(pr, score, kw.get("target", "ret"))
        dec.append(pd.DataFrame({"시장": name, "설정": tag, "분위(0=낮은 점수)": m.index, "연 초과(주간×52)": m.values, "t": t.values}))
        r = rows[-len(cost_mults)]
        log(f"  {name} {tag}: CAGR {r['연수익(CAGR)']:.1%} 샤프 {r['샤프']:.2f} MDD {r['최대낙폭']:.1%} | 동일가중 대비 {r['동일가중 대비 알파']:+.1%} "
            f"(t {r['동일가중 대비 t']:.2f}) | 롱숏 월 {r['롱숏 월(비용 전)']:+.2%} (t {r['롱숏 t']:.2f}) 연 비용 뒤 {r['롱숏 연 비용 뒤']:+.1%} "
            f"| 주 IC {r['주 IC']:.3f} (t {r['주 IC t']:.1f}) | 연 회전율 {r['연 회전율(편도)']:.1f}")
    df = pd.DataFrame(rows)
    df.to_csv(C.OUT / f"{prefix}_전략.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(chk).to_csv(C.OUT / f"{prefix}_데이터검사_포트.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(ys).to_csv(C.OUT / f"{prefix}_연도별.csv", encoding="utf-8-sig")
    pd.concat(dec).to_csv(C.OUT / f"{prefix}_분위.csv", index=False, encoding="utf-8-sig")
    for c in chk:
        log(f"  [포트 검사] {c['설정']} {c['항목']}: {c['값']}")
    return df
