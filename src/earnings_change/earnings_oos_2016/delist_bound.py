# 사후: 자료가 없는 '나중에 상장폐지된 종목'이 상위 20%에 같은 비율로 들어갔다면 초과가 얼마나 주나(어림)
from run import *
tl = c.apply(lambda s: s.last_valid_index())
for nm, f in (("앞 기간", H / "work/M.pkl"), ("원래 기간", ST / "winner_traits/work/monthly_v2.pkl")):
    M = pd.read_pickle(f); ms = sorted(M); o1 = []
    for t, t1 in zip(ms[:-1], ms[1:]):
        a, b = days.get_loc(t) + 1, days.get_loc(t1) + 1; U = M[t].index; R = c.iloc[a:b + 1][U].ffill().iloc[-1] / c.iloc[a][U] - 1; dead = tl[U] < days[-1] - pd.Timedelta(days=60)
        o1.append((dead.mean(), R[dead].mean(), R[~dead].mean(), M[t][FEAT][dead].isna().mean()))
    x = pd.DataFrame(o1, columns=["비율", "상폐", "생존", "못구함"]).iloc[2:]; w, d = x["비율"].mean(), (x["상폐"] - x["생존"]).mean()
    b = port(M); s = (b["전략"] - b["신호있는것"]).mean(); print(nm, "상폐 비율 %.3f 못구함 %.2f 월수익 상폐 %.2f%% 생존 %.2f%% | 상위에 같은 비율로 섞이면 초과 변화 %.2f%%p" % (w, x["못구함"].mean(), x["상폐"].mean() * 100, x["생존"].mean() * 100, w * d * 100), "초과(전체 대비) %.2f → %.2f" % ((b["전략"] - b["전체"]).mean() * 100, (b["전략"] - b["전체"]).mean() * 100 + w * d * 100))
