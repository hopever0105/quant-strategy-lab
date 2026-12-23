from run import *
O = pd.read_pickle(ST / "winner_traits/work/monthly_v2.pkl"); ref = pd.read_csv(ST / "winner_traits/results_v2/3_최종_월수익.csv", index_col=0, parse_dates=True)
b = port(O); x = b["전략"].reindex(ref.index) - ref.iloc[:, 0]; y = b["전체"].reindex(ref.index) - ref["대상 전체 동일가중"]
print("원래 저장값과 최대 차이", x.abs().max(), y.abs().max(), len(b), len(ref)); print("초과", nw(b["전략"] - b["전체"])); pd.to_pickle(b, H / "work/orig_base.pkl")
# 새 월별 자료 만드는 함수가 원래 특징값을 재현하는지(원래 분기 표로 두 달만)
Q0 = pd.read_pickle(ST / "winner_traits/work/quarters.pkl"); M = build("2019-05-01", "2019-08-31", Q0)
for t in M: a, z = M[t][FEAT], O[t][FEAT]; print(t.date(), len(a), len(z), a.notna().sum(), z.notna().sum(), float((a - z).abs().max()))
sd = (b["전략"] - b["전체"]).std(); print("월 초과 표준편차", sd, "NW 표준오차", nw(b["전략"] - b["전체"])[0] / nw(b["전략"] - b["전체"])[1])
