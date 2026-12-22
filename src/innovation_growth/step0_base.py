# -*- coding: utf-8 -*-
"""2-19 캐시 우드 0~1단계: 기준값 점검(규칙 9) + 기본 실행. 실제 매매 없음. KRX 요청 없음.
미국 기본: S&P500 그 시점 구성 중 혁신 업종 + 매출 성장 백분위 ≥ 70 + R&D/매출 백분위 ≥ 70, 분기 동일가중(다음 거래일 종가 진입, 편도 0.10%).
한국 기본: 시총 상위 500 중 매출 성장 백분위 ≥ 80, 성장률 높은 순 20종목, 1·4·7·10월(재무는 다음 해 4월 1일부터, 편도 0.25%).
"""
import numpy as np
import pandas as pd

import cw_lib as W
A = W.A

out = W.Out()
W.touch_queue("0단계 기준값 점검")
ff = A.ff6()

# ---------------- 점검: SPY 매수 후 보유
spy = A.adj("SPY")
t0 = pd.Timestamp("2011-12-30")
bk = {t0: (t0, {"SPY": pd.Series(1.0, index=["SPY"])}, None)}
r, _ = A.follow(bk, "SPY", cost=0.0)
s = spy[spy.index >= t0]
n = len(r)
direct = (s.iloc[-1] / s.iloc[0]) ** (252 / n) - 1
eng = (1 + r).prod() ** (252 / n) - 1
out(f"[점검] SPY 매수 후 보유 {s.index[0].date()}~{s.index[-1].date()} CAGR 직접 {direct:.4%} / 엔진 {eng:.4%}")
r2, rec2 = A.follow(bk, "SPY", cost=A.COST)
out(f"[점검] 비용 1,000만 원 × {A.COST:.2%} = {1e7 * A.COST:,.0f}원 / 엔진 첫날 차감 {(r.iloc[0] - r2.iloc[0]) * 1e7:,.0f}원")

# ---------------- 미국 기본
S = W.us_panel()
out(f"[미국 패널] S&P500 그 시점 구성 {S['t0'].min().date()}~{S['t0'].max().date()} 분기 {S['t0'].nunique()}개, 종목 {S['yf'].nunique()}, "
    f"R&D/매출 있는 비율 평균 {S.groupby('t0')['rnd_sales'].apply(lambda x: x.notna().mean()).mean():.1%}, 혁신 업종 평균 {S.groupby('t0')['innov'].sum().mean():.0f}종목")
books = W.us_books(S)
cnt = pd.Series({k: len(v[1]["캐시우드"]) for k, v in books.items()})
out(f"  기본 분기별 종목 수 평균 {cnt.mean():.1f}, 최소 {cnt.min()}, 최대 {cnt.max()}")
r, rec = A.follow(books, "캐시우드")
r = r[r.index > pd.Timestamp("2011-10-01")]
rf = A.rf_daily(r.index)
B = W.bench_us(r.index)
pd.DataFrame({"port": r, **{k: v for k, v in B.items()}}).to_csv(W.RES / "0_us_daily.csv", encoding="utf-8-sig")
out(f"  SPY 대체 비중 평균 {rec['spy_sub'].mean():.2%}, 최대 {rec['spy_sub'].max():.1%} (시세 없는 종목) | 분기 회전율 평균 {rec['turnover'].mean():.2f} → 연 {rec['turnover'].mean() * 4:.1f}배(편도 합)")
rows = {}
for nm, x, b in [("캐시우드 기본", r, B["SPY"]), ("SPY", B["SPY"], B["SPY"]), ("RSP(동일가중)", B["RSP"], B["SPY"]), ("QQQ", B["QQQ"], B["SPY"])]:
    m = A.metrics(x, rf, b)
    m.update(A.ff_alpha(x, ff))
    rows[nm] = m
    out(f"  {nm}: CAGR {m['CAGR']:+.1%} | SPY 대비 {m.get('초과CAGR', 0):+.1%} | MDD {m['MDD']:+.1%} | 샤프 {m['샤프']:.2f} | 변동성 {m['변동성']:.1%} | "
        f"이긴 해 {m.get('이긴 해')} | CAPM 알파 {m['CAPM알파']:+.1%}(t {m['CAPMt']:+.2f}) | 6요인 알파 {m['FF6알파']:+.1%}(t {m['FF6t']:+.2f})")
m = rows["캐시우드 기본"]
out("  6요인 노출: " + ", ".join(f"{c} {m['β' + c]:+.2f}(t {m['t' + c]:+.1f})" for c in ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]))
pd.DataFrame(rows).T.to_csv(W.RES / "0_us_metrics.csv", encoding="utf-8-sig")
# 데이터 검사
p = r.sort_values()
out("[데이터 검사 미국] 하위 5일:", ", ".join(f"{d.date()} {v:+.2%}" for d, v in p.head(5).items()))
out("  상위 5일:", ", ".join(f"{d.date()} {v:+.2%}" for d, v in p.tail(5)[::-1].items()))
out(f"  변동성 / SPY = {r.std() / B['SPY'].std():.2f}배")
# 금리 국면
reg, lvl, ch = W.rate_regime_us(r.index)
ex = r - B["SPY"]
for nm, mm in [("10년 금리 1년 상승기", reg == 1), ("하락기", reg == 0)]:
    x = ex[mm]
    out(f"[금리 국면] {nm}: 날 {mm.mean():.0%}, SPY 대비 연 {x.mean() * 252:+.1%}(t {x.mean() / x.std() * np.sqrt(len(x)):+.2f}), 바스켓 연 {r[mm].mean() * 252:+.1%}")
Y = A.yearly({"캐시우드": r, "SPY": B["SPY"], "RSP": B["RSP"], "QQQ": B["QQQ"]})
Y["10년금리 연말"] = lvl.groupby(lvl.index.year).last()
out(Y.to_string(float_format=lambda v: f"{v:+.1%}" if abs(v) < 5 else f"{v:.2f}"))
Y.to_csv(W.RES / "0_us_yearly.csv", encoding="utf-8-sig")
picks = pd.concat([v[2].assign(t0=k) for k, v in books.items() if v[2] is not None])
picks.to_csv(W.RES / "0_us_picks.csv", encoding="utf-8-sig")
out("  가장 자주 뽑힌 10종목:", ", ".join(f"{k}({v})" for k, v in picks.index.value_counts().head(10).items()))
W.log("1단계 기본 미국 끝")
W.touch_queue("1단계 미국 끝, 한국 중")

# ---------------- 한국 기본
L, c = W.kr_ctx()
fin = W.kr_growth(A.kr_fin())
out(f"[한국] 시총 상위 500 엔진(cs_lib, ohlc_panel.load, 상장폐지 포함). 수정주가 단절 보정 건수: {len(c['breaks']) if 'breaks' in c else '엔진 내부(이전 기록 4,088)'}")
Wt, recs = W.kr_weights(c, fin)
out(f"  기본 종목 수 평균 {recs['n'].mean():.1f}, 재무 있는 종목 평균 {recs['n_fin'].mean():.0f}")
bt, mk = L.run(c, Wt, name="한국 고성장 20")
rebal = list(Wt.keys())
bte, me = L.run(c, L.ew_universe(c, rebal), name="시총500 동일가중")
out("  한국 고성장 20: " + L.fmt(mk))
out("  시총500 동일가중: " + L.fmt(me))
kb = c["bench"].reindex(bt["ret"].index).fillna(0)
mko = A.metrics(kb, c["rf_d"], kb)
out(f"  코스피: CAGR {mko['CAGR']:+.1%} | MDD {mko['MDD']:+.1%} | 샤프 {mko['샤프']:.2f}")
ew_k = bte["ret"]
yy = pd.concat([((1 + ew_k).groupby(ew_k.index.year).prod() - 1).rename("동일가중"), ((1 + kb).groupby(kb.index.year).prod() - 1).rename("코스피")], axis=1)
out(f"[점검] 시총500 동일가중 vs 코스피 연수익 상관 {yy.corr().iloc[0, 1]:.3f}, 평균 차이 {(yy.iloc[:, 0] - yy.iloc[:, 1]).mean():+.1%}p (이전 기록 2001~ 기준 0.852·−4.9%p, 여기는 2015-04~)")
p = bt["ret"].sort_values()
out("[데이터 검사 한국] 하위 5일:", ", ".join(f"{d.date()} {v:+.2%}" for d, v in p.head(5).items()))
out("  상위 5일:", ", ".join(f"{d.date()} {v:+.2%}" for d, v in p.tail(5)[::-1].items()))
out(f"  변동성 / 코스피 = {bt['ret'].std() / kb.std():.2f}배")
held = sorted(set().union(*[set(w.index) for w in Wt.values()]))
rr = c["r"][held].loc[bt["ret"].index[0]:]
lim = np.where(rr.index < pd.Timestamp("2015-06-15"), 0.15, 0.30)[:, None]
out(f"  보유 후보 {len(held)}종목 가격제한폭 초과 일간수익 {int((rr.abs().values > lim + 0.005).sum())}건")
YK = A.yearly({"한국 고성장20": bt["ret"], "시총500EW": ew_k, "코스피": kb})
out(YK.to_string(float_format=lambda v: f"{v:+.1%}"))
YK.to_csv(W.RES / "0_kr_yearly.csv", encoding="utf-8-sig")
pd.DataFrame({"port": bt["ret"], "ew": ew_k, "kospi": kb}).to_csv(W.RES / "0_kr_daily.csv", encoding="utf-8-sig")
pd.DataFrame({"한국 고성장 20": mk, "시총500 동일가중": me}).T.to_csv(W.RES / "0_kr_metrics.csv", encoding="utf-8-sig")
out.save("0_base_console.txt")
W.log("0~1단계 기준값 점검·기본 실행 끝 (results/0_base_console.txt)")
W.touch_queue("1단계 기본 끝")
