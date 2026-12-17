# -*- coding: utf-8 -*-
"""기본 실행의 공매도 쌍만 고친 수익식으로 다시 계산(0_trades_*_C1_short.pkl 재사용, 결과 0_short_fix.txt)"""
import sys
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cr_lib as M
K = M.K
out = []
for name, cost in (("KR", 0.0025), ("US", 0.0010)):
    tr = pd.read_pickle(M.RES / f"0_trades_{name}_C1_short.pkl")
    tr = M.short_returns(tr, cost)
    tr.to_pickle(M.RES / f"0_trades_{name}_C1_short.pkl")
    a, b = K.mean_t(tr.ret)
    dm = tr.groupby("t").ret.mean()
    c, d = K.mean_t(dm)
    yr = tr.groupby(tr.date.dt.year).ret.mean()
    s = (f"[{name} | C1 공매도 RSI 50 이탈(수익식 고침)] 거래 {len(tr):,}건, 보유 {tr.hold.mean():.1f}일, 승률 {(tr.ret > 0).mean():.0%}, "
         f"비용 뒤 거래당 {a:+.2%}(t {b:.2f}), 진입일 단위 {c:+.2%}(t {d:.2f}), 연도별 평균 플러스 해 {int((yr > 0).sum())}/{len(yr)}, "
         f"상위 5개 해 " + ", ".join(f"{i} {v:+.1%}" for i, v in yr.sort_values(ascending=False).head(5).items()))
    print(s); out.append(s)
(M.RES / "0_short_fix.txt").write_text("\n".join(out), encoding="utf-8")
