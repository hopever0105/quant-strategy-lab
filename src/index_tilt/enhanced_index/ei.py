from lib import *; R, Y = [], {}
print("지수 연", round(((1 + IX[1.]).prod() ** (252 / len(IX[1.])) - 1) * 100, 2), "회전율", round(IXt.sum() / (len(IXt) / 252), 2), "두 종목 평균 비중", (B[i0:, BIG].mean(0) * 100).round(1), "마지막", (B[-2, BIG] * 100).round(1), "비중 0.5%p 아래 종목 수", int((B[i0:][u[i0:]] < .005).sum() / (T - i0)))
for nm, Z in (("모형 평균", Zm), ("S-040", Ze)):
    for l in (.0025, .005, .01): o, D = ev(tilt(Z, l), f"{nm} ±{l * 100:.2f}%p"); R.append(o); Y[o["판"]] = D
    for t, k in (("업종 중립", dict(sector=True)), ("두 종목 고정", dict(fix=True))): o, D = ev(tilt(Z, .005, **k), f"{nm} ±0.50%p {t}"); R.append(o); Y[o["판"]] = D
for k in ("37", "51", "57"): o, D = ev(tilt(z_(S[k]), .005), f"{k}번만 ±0.50%p"); R.append(o); Y[o["판"]] = D
show(R, C1).to_csv; pd.DataFrame(R).to_csv(HERE / "results/1_versions.csv", index=False, encoding="utf-8-sig"); pd.to_pickle(Y, W / "Y.pkl"); y = pd.DataFrame(Y); y = y.groupby(y.index.year).sum() * 100; y.to_csv(HERE / "results/2_years.csv", encoding="utf-8-sig"); print(y.iloc[:, [1, 3, 4, 6]].round(1).to_string())
