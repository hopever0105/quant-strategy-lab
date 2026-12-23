import re; s = open("kr.py", encoding="utf-8").read(); s = s[:s.index("# 거래소 등락률로")].replace("print(", "(lambda *a, **k: None)("); exec(s)
i1, i2 = run(B, px, live, .0025, rf)[0], run(B, px, live, .005, rf)[0]
for n, w in WT.items(): r, t = run(w, px, live, .0025, rf); v, _ = run(w, px, live, .005, rf); print(n, {k: (round(x, 3) if not isinstance(x, str) else x) for k, x in summ(r["2013-06":], i1["2013-06":], v["2013-06":], i2["2013-06":], t["2013-06":]).items()})
