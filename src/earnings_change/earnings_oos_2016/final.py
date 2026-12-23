from run import *
from scipy.stats import norm
L = []
def P(*a): s = " ".join(map(str, a)); print(s, flush=True); L.append(s)
Q = quarters(); K = pd.read_pickle(H / "work/chk.pkl"); PV = pd.read_pickle(H / "work/P.pkl")
# --- 자료 점검
Q0 = pd.read_pickle(ST / "winner_traits/work/quarters.pkl"); z = Q.merge(Q0[["code", "qi", "op", "rev", "filed"]], on=["code", "qi"], suffixes=("", "_o"))
P("[분기 표] 원래 표와 겹치는 줄", len(z), "이익 다른 줄", int(((z.op - z.op_o).abs() > 1).sum()), "접수일 다른 줄", int((z.filed != z.filed_o).sum()))
P("[분기 표] 전년 비교 가능한 회사 수\n", Q[Q.filed.notna() & Q.op_py.notna() & (Q.rev_py > 0)].groupby(["y", "q"]).size().unstack().to_string())
D = Q[["code", "y", "q", "op", "rev"]].melt(["code", "y", "q"], var_name="항목", value_name="db"); k = K.assign(q=K["보고서"].map({"11013": 1})).merge(D, left_on=["종목코드", "사업연도", "q", "항목"], right_on=["code", "y", "q", "항목"])
k = k[k["당기금액"].notna() & k.db.notna()]; e = (k["당기금액"] / k.db - 1).abs()
for it in ("op", "rev"): m = k["항목"] == it; P(f"[전년 값 점검] {it}: 2017년 1분기 보고서에 적힌 전년 값 vs 2016년 보고서 값 {m.sum()}개, 같음(0.1% 안) {(e[m] < .001).mean():.1%}, 5% 넘게 다름 {(e[m] > .05).mean():.1%}")
dl = {1: (5, 31), 2: (8, 31), 3: (11, 30), 4: (4, 30)}   # 법정 기한 + 여유 약 2주(결산월 12월 기준)
x = Q[(Q.y >= 2016) & (Q.y <= 2018) & Q.filed.notna()]; lim = pd.to_datetime([f"{y + (q == 4)}-{dl[q][0]}-{dl[q][1]}" for y, q in zip(x.y, x.q)]); P("[정정] 접수일이 법정 기한+약 2주보다 늦은 보고서 비율:", x.assign(late=x.filed.values > lim).groupby("y").late.mean().round(3).to_dict())
M = build("2016-05-01", "2019-05-31", Q); pd.to_pickle(M, H / "work/M.pkl"); O = pd.read_pickle(ST / "winner_traits/work/monthly_v2.pkl")
tl = c.apply(lambda s: s.last_valid_index()); rows = []
for t, d in M.items():
    dead = tl.reindex(d.index) < days[-1] - pd.Timedelta(days=60); n = d[FEAT].isna(); s = d[FEAT].dropna(); top = s[s.rank(pct=True) > .8].index
    rows.append(dict(t=t, 대상=len(d), 못구함=n.mean(), 뒤에상폐=dead.mean(), 상폐중못구함=n[dead].mean(), 상장중못구함=n[~dead].mean(), 샘=d["샘"].reindex(s.index).mean(), 샘_상위=d["샘"].reindex(top).mean()))
G = pd.DataFrame(rows).set_index("t"); G.to_csv(RES / "1_자료.csv", encoding="utf-8-sig"); P("[대상·못 구한 비율]\n", G.groupby(G.index.year).mean().round(3).to_string()); P("전체 평균", G.mean().round(3).to_dict())
# --- 성과
OUT = []; ser = {}
def add(nm, per, r, base="전체"):
    e = r["전략"] - r[base]; m, t = nw(e); g = lambda s: (1 + s).prod() ** (12 / len(s)) - 1
    OUT.append(dict(기간=per, 시험=nm, 달=len(r), 월초과=m * 100, t=t, 연수익=g(r["전략"]) * 100, 비교연수익=g(r[base]) * 100, 이긴달=(e > 0).mean() * 100, 상위하위=nw(r.q5q1)[0] * 100, t_상하=nw(r.q5q1)[1], 종목수=r["종목수"].mean())); ser[(per, nm)] = r
for per, X in (("앞 기간", M), ("원래 기간", O)):
    b = port(X); add("주 판정(편도 0.25%)", per, b); add("비용 0", per, port(X, cost=0)); add("비용 2배", per, port(X, cost=.005)); add("시총 상위 200 안에서만", per, port(X, big=200)); add("시총 상위 500 안에서만", per, port(X, big=500)); add("달마다 급등 상위 1% 뺌", per, port(X, trim=True)); add("신호 있는 종목끼리만 비교", per, b, "신호있는것")
    if per == "앞 기간":
        add("전년 값이 뒤에 정정된 종목 뺌", per, port(X, noleak=True))
        add("2016-08~2017-12", per, b[b.index < "2018-01-20"]); add("2018-01~2019-05", per, b[b.index >= "2018-01-20"])
T = pd.DataFrame(OUT); T.to_csv(RES / "2_성과.csv", index=False, encoding="utf-8-sig"); P(T.round(2).to_string())
b, b0 = ser[("앞 기간", "주 판정(편도 0.25%)")], ser[("원래 기간", "주 판정(편도 0.25%)")]; b.to_csv(RES / "3_월수익.csv", encoding="utf-8-sig"); P("첫·끝 달", b.index[0].date(), b.index[-1].date(), "평균 회전", round(b["회전"].mean(), 3))
P("연도별(달력, 수익월 기준)\n", b.assign(초과=b["전략"] - b["전체"]).groupby(b.index.year)[["전략", "전체", "초과"]].agg(lambda s: (1 + s).prod() - 1).mul(100).round(2).to_string())
P("5분위 월평균 % 앞", b[[f"Q{k}" for k in range(1, 6)]].mean().mul(100).round(2).tolist(), "원래", b0[[f"Q{k}" for k in range(1, 6)]].mean().mul(100).round(2).tolist(), "자료 없는 종목 앞", round(b["자료없음"].mean() * 100, 2), "원래", round(b0["자료없음"].mean() * 100, 2), "대상 전체", round(b["전체"].mean() * 100, 2))
for nm, r in (("앞", b), ("원래", b0)):
    a = pd.DatetimeIndex(r["신호월"]).month.isin([3, 5, 8, 11]); P(nm, "공시 직후 달 상위−하위", nw(r.q5q1[a]), "나머지", nw(r.q5q1[~a]))
e, e0 = b["전략"] - b["전체"], b0["전략"] - b0["전체"]; m, t = nw(e); se = m / t; m0, t0 = nw(e0); se0 = m0 / t0
P("앞 기간 월 초과 95% 구간 %", round((m - 1.96 * se) * 100, 2), round((m + 1.96 * se) * 100, 2), "표준오차", round(se * 100, 3), "원래와의 차이", round((m - m0) * 100, 2), "t", round((m - m0) / np.hypot(se, se0), 2))
s34 = se0 * np.sqrt(len(b0) / len(b))
for w, q in (("계산 전 기준(원래 흩어짐)", s34), ("실제 흩어짐", se)): P(w, "통과 확률: 원래 크기", round(1 - norm.cdf(1.645 - m0 / q), 2), "절반", round(1 - norm.cdf(1.645 - m0 / 2 / q), 2), "80%로 잡으려면 월", round((1.645 + .8416) * q * 100, 2))
al = pd.concat([e, e0]); P("두 기간 합쳐", len(al), nw(al)); rng = np.random.default_rng(1); v = e.values; idx = [np.concatenate([np.arange(i, i + 3) % len(v) for i in rng.integers(0, len(v), 12)])[:len(v)] for _ in range(10000)]; P("3개월 블록 다시뽑기 0 이하 비율", np.mean([v[i].mean() <= 0 for i in idx]))
P("데이터 검사 상위 5달", e.nlargest(5).mul(100).round(2).to_dict(), "하위", e.nsmallest(5).mul(100).round(2).to_dict())
open(RES / "console.txt", "w", encoding="utf-8").write("\n".join(L))
