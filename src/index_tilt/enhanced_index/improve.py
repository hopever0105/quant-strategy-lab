from lib import *; R = []
vg = np.where(u, np.ceil(np.nan_to_num(rk(S["_vol"]), nan=.5) * 5), 0).astype(int)
def smooth(Z, k):
    o = np.zeros_like(Z)
    for i in range(i0, T): a = Z[max(i0, i - k + 1):i + 1]; m = u[max(i0, i - k + 1):i + 1]; o[i] = np.where(u[i], (a * m).sum(0) / np.maximum(m.sum(0), 1), 0)
    return z_(np.where(u, o, np.nan))
cur = dict(Z=Zm, kw={}); best, _ = ev(tilt(Zm), "기본판"); best["차수"] = 0; best["채택"] = "출발"; R.append(best)
def rnd(n, cs):
    global cur, best; O = []
    for name, Z, kw in cs: o, _ = ev(tilt(Z, **kw), name); o["차수"] = n; o["채택"] = ""; O.append((o, dict(Z=Z, kw=kw))); R.append(o)
    b = max(O, key=lambda q: q[0]["학습2배IR"]); g = b[0]["학습2배IR"] - best["학습2배IR"]; print(n, "차 최고", b[0]["판"], "학습 2배비용 정보비율", round(b[0]["학습2배IR"], 3), "직전보다", round(g, 3), "채택" if g >= .1 else "그대로")
    if g >= .1: best, cur = b; best["채택"] = "채택"
rnd(1, [("점수 3달 평균", smooth(Zm, 3), {}), ("점수 6달 평균", smooth(Zm, 6), {}), ("매달 절반만 옮기기", Zm, dict(half=True))])
k = cur["kw"]; rnd(2, [("+ 상·하위 20%만", cur["Z"], dict(k, shape="꼬리")), ("+ 한도를 지수 비중 이하로", cur["Z"], dict(k, shape="비중비례"))])
k = cur["kw"]; rnd(3, [("+ 업종 중립", cur["Z"], dict(k, sector=True)), ("+ 업종 중립·두 종목 고정", cur["Z"], dict(k, sector=True, fix=True)), ("+ 변동성 5묶음 안에서", cur["Z"], dict(k, group=vg))])
show(R, ["차수", "채택"] + C1); pd.DataFrame(R).to_csv(HERE / "results/3_improve.csv", index=False, encoding="utf-8-sig"); pd.to_pickle(cur, W / "final.pkl"); print("최종", best["판"], cur["kw"])
F = []
for l in (.0025, .005, .01): F.append(ev(tilt(cur["Z"], **dict(cur["kw"], lim=l)), f"최종 ±{l * 100:.2f}%p")[0])
F.append(ev(tilt(cur["Z"], **dict(cur["kw"], fix=True)), "최종 두 종목 고정")[0]); show(F, C1); pd.DataFrame(F).to_csv(HERE / "results/4_final.csv", index=False, encoding="utf-8-sig")
