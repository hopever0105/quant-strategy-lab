# -*- coding: utf-8 -*-
"""추가 확인: 지정 규칙(상위 1/3+확률 비례)·기본·A 최종의 강건성, 시장 노출, 깎은 샤프 민감도(시도 55번 가정)."""
import json
import numpy as np, pandas as pd, statsmodels.api as sm
from lib import HERE, load_panel, run, metrics, split, deflated_sharpe
R = HERE / "results"; p = load_panel(); tr = pd.read_csv(R / "시도기록.csv")
lg = pd.read_csv(R / "회차표.csv")
fin = {m: json.loads(lg[lg.방식 == m].iloc[-1]["설정"]) for m in "AB"}
C = {"기본": {}, "지정 규칙": {"vol": "3rd", "size": True}, "A 최종": fin["A"], "B 최종": fin["B"]}
rows = []
def fmt(m): return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}
for nm, cfg in C.items():
    for lab, kw in [("0.10%", dict(cost=0.0010)), ("0.15%", dict(cost=0.0015)), ("0.20%", dict(cost=0.0020)), ("TIGER 0.10%", dict(cost=0.0010, code="091230")), ("TIGER 0.15%", dict(cost=0.0015, code="091230"))]:
        d, t = run(p, cfg, kw.get("code", "091160"), kw["cost"]); a, b, c = split(d, t)
        rows.append({"설정": nm, "조건": lab, "전체연수익": c["연수익"], "전체샤프": c["샤프"], "학습샤프": a["샤프"], "검증샤프": b["샤프"], "검증연수익": b["연수익"], "MDD": c["최대낙폭"], "매매수": c["매매수"], "검증매매수": b["매매수"], "전체t": c["t_비용후"], "검증t": b["t_비용후"]})
    d, t = run(p, cfg, "091160", 0.0010)
    for lab, per in [("앞 절반 2014-2019", (2014, 2019)), ("뒤 절반 2020-2026", (2020, 2026))]:
        keep = (d.index.year >= per[0]) & (d.index.year <= per[1]); tt = t[(t.date.dt.year >= per[0]) & (t.date.dt.year <= per[1])]
        m = metrics(d[keep], tt, lab); rows.append({"설정": nm, "조건": lab, "전체연수익": m["연수익"], "전체샤프": m["샤프"], "MDD": m["최대낙폭"], "매매수": m["매매수"], "전체t": m.get("t_비용후")})
    keep = ~d.index.year.isin([2020, 2026]); tt = t[~t.date.dt.year.isin([2020, 2026])]; m = metrics(d[keep], tt, "")
    rows.append({"설정": nm, "조건": "2020·2026 제외", "전체연수익": m["연수익"], "전체샤프": m["샤프"], "MDD": m["최대낙폭"], "매매수": m["매매수"], "전체t": m.get("t_비용후")})
    # 시장 노출: 신호일 KODEX 200 장중 평균 대비
    dd = p[p.code == "091160"].reset_index(drop=True)
    sd = d.values != 0; mk = dd["mkt_intra"].values
    rows.append({"설정": nm, "조건": "시장 분해(신호일 KODEX 200 장중 평균 vs 비용 전 1회 평균)", "전체연수익": np.nanmean(mk[sd]), "전체샤프": t.gross.mean(), "매매수": int(sd.sum()), "전체t": t.gross.mean() - np.nanmean(mk[sd])})
    ok = ~np.isnan(mk); res = sm.OLS(d.values[ok], sm.add_constant(mk[ok])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    rows.append({"설정": nm, "조건": "시장 회귀 일간(알파 연, 베타, 알파 t)", "전체연수익": res.params[0] * 252, "전체샤프": res.params[1], "전체t": res.tvalues[0]})
    # 깎은 샤프 민감도
    srs = tr[tr.방식 == "B"]["전체_일간샤프"].values
    for N in (10, 55):
        dsr, sr0, hair = deflated_sharpe(d, srs, N)
        rows.append({"설정": nm, "조건": f"깎은 샤프 시도 {N}번 가정", "전체샤프": hair, "전체t": dsr, "전체연수익": sr0})
pd.DataFrame(rows).to_csv(R / "추가확인.csv", index=False, encoding="utf-8-sig")
print(pd.DataFrame(rows).round(4).to_string())
