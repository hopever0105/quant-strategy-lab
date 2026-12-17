# -*- coding: utf-8 -*-
"""회차별 표(기본·보완 1~3, A/B)와 연도별 표를 마크다운으로 results/표_*.md 에 저장."""
import json
import numpy as np, pandas as pd, statsmodels.api as sm
from lib import HERE, load_panel, run, metrics, split
R = HERE / "results"; p = load_panel(); lg = pd.read_csv(R / "회차표.csv")
dd = p[p.code == "091160"].reset_index(drop=True); mk = dd["mkt_intra"].values
rows = []
for _, r in lg.iterrows():
    cfg = json.loads(r["설정"]); d, t = run(p, cfg, "091160", 0.0010); a, b, c = split(d, t)
    ok = ~np.isnan(mk); res = sm.OLS(d.values[ok], sm.add_constant(mk[ok])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    rows.append({"방식": r["방식"], "회차": r["회차"], "설정": json.dumps(cfg, ensure_ascii=False), "연수익": f"{c['연수익']:.1%}", "변동성": f"{c['변동성']:.1%}", "샤프": f"{c['샤프']:.2f}", "최대낙폭": f"{c['최대낙폭']:.1%}",
                 "매매수": c["매매수"], "회전율(연, 자본 배)": f"{c['회전율_연']:.0f}", "1회 비용 후": f"{c['1회평균_비용후']:.2%}", "t": f"{c['t_비용후']:.2f}", "시장 대비 알파 t": f"{res.tvalues[0]:.2f}", "학습 샤프": f"{a['샤프']:.2f}"})
df = pd.DataFrame(rows)
def md(df):
    h = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return h + "\n".join("| " + " | ".join(str(x) for x in row) + " |" for row in df.values)
(R / "표_회차별.md").write_text(md(df), encoding="utf-8")
yr = pd.read_csv(R / "연도별.csv", index_col=0).mul(100).round(1).astype(str) + "%"
(R / "표_연도별.md").write_text(md(yr.reset_index().rename(columns={"index": "연도", "date": "연도"})), encoding="utf-8")
print(md(df)); print(); print(md(yr.reset_index()))
cs = pd.read_csv(R / "최종_구간별.csv"); cs = cs[cs["비용"].isin(["0.10%", "0.15%"])][["비용", "설정", "구간", "연수익", "변동성", "샤프", "최대낙폭", "매매수", "1회평균_비용후", "t_비용후"]]
for c in ["연수익", "변동성", "최대낙폭", "1회평균_비용후"]: cs[c] = cs[c].map(lambda x: f"{x:.2%}")
for c in ["샤프", "t_비용후"]: cs[c] = cs[c].map(lambda x: f"{x:.2f}")
(R / "표_구간별.md").write_text(md(cs), encoding="utf-8"); print(); print(md(cs))
