"""한국 6개 평균 판을 살아남은 종목만으로 다시(생존편향 어림). enhanced_index_check 는 읽기만"""
import sys, pandas as pd, numpy as np
sys.path.insert(0, r"../enhanced_index_check"); import base as K
A6 = list(K.PT); last = K.LASTD; alive = {c for c, i in K.pos.items() if last[i] >= len(K.days) - 20}; out = []; top0 = dict(K.top); OUT = {}
for nm in ("전 종목", "살아남은 종목만(200 안에서 뺌)"):
    if nm != "전 종목":
        for d in K.me: s = top0[d]; K.top[d] = s[s.index.isin(alive)]
    K.BW.update({d: K.top[d] / K.top[d].sum() for d in K.me}); ix = K.mret(K.sim(K.BW)[0]); o, x = K.ev(K.weights(K.comp(A6)), nm, ix=ix); o["지수연수익"] = ((1 + ix).prod() ** (12 / len(ix)) - 1) * 100; OUT[nm] = (ix, x); out.append(o)
R = pd.DataFrame(out); print(R[["판", "지수연수익", "연수익", "전체", "전체t", "2015~", "2015~t", "TE"]].round(2).to_string(index=False)); R.to_csv("results/4_kr_survivor.csv", index=False, encoding="utf-8-sig"); a, b = OUT.values(); print("지수 부풀림", np.round(K.nw(b[0] - a[0]), 2), "2015~", np.round(K.nw((b[0] - a[0])["2015":]), 2), "초과 부풀림", np.round(K.nw(b[1] - a[1]), 2), "2015~", np.round(K.nw((b[1] - a[1])["2015":]), 2)); print("빠진 종목 비율 %", {str(d.date()): round((1 - top0[d].index.isin(alive).mean()) * 100, 1) for d in list(K.me)[::36]})
