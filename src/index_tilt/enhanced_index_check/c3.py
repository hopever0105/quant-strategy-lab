from base import *; w = pd.read_pickle(W / "c1.pkl")["w"]; R = []; X = {}
for l in (1, 2, 3): o, x = ev(w, "그대로" if l == 1 else f"{l - 1}거래일 늦게", lag=l); R.append(o); X[o["판"]] = x
for c in (1.5, 2., 3.): o, x = ev(w, f"비용 {c}배", cost=c); R.append(o)
for c in (2.,): o, x = ev(w, "2거래일 늦게 + 비용 2배", lag=3, cost=c); R.append(o)
I = index()
for p in (.05, .01):
    for a in (100, 1000, 5000):
        n0, _ = sim(BW, aum=a * 1e8, part=p); o, x = ev(w, f"{a:,}억·거래대금 {p:.0%}", aum=a * 1e8, part=p, ix=I); o["같은 제한 지수 대비"], _t = nw((x + I - mret(n0)).dropna()); o["같은제한 2015~"] = nw((x + I - mret(n0))["2015":])[0]; R.append(o); X[o["판"]] = x
o, x = ev(w, "제한 없는 셈(매우 작은 규모)", aum=1e4, part=.05, ix=I); R.append(o)
T_ = show(R, "3_trade.csv"); print(T_[["판", "같은 제한 지수 대비", "같은제한 2015~"]].dropna().round(2).to_string(index=False)); pd.to_pickle(X, W / "c3.pkl")
