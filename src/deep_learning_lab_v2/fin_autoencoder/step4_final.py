# -*- coding: utf-8 -*-
"""1-18 4단계(보완 3 = 최종): 보완 2 를 보고 떠오른 보완점 전부
 ① 최종 후보를 미리 고정: (가) AE(수익률) 업종+공적분 (수익률 기반 최고) (나) AE(수익률+가치) 업종 (재무 오토인코더 최선)
    (다) 재무만(가치질 8개) 기본 (보완 2 에서 새로 나옴) (라) 재무만(가치 4개) 기본
 ② 오토인코더 새 시드 5개(3~7) — 보완 1·2 에 안 쓴 시드로 표본 밖 확인
 ③ 재무만의 원천 분해: 규모만(시총) / 가치만(이익·자본·매출/시총) / 질만(ROE·영업이익률·부채비율·현금흐름/자산)
 ④ 무작위 짝 100번(기본·업종·업종+공적분) — 후보 샤프의 무작위 분포 안 위치(백분위)
 ⑤ 비용 0.20·0.40%, 진입 2·손절 4 / 손절 없음
 ⑥ 앞/뒤 절반·200일선 위/아래, 가장 좋은 기간 2개(상위 약 5~10%) 빼고 남는 성과
출력: results/4_최종_*.csv, charts/*.png
"""
import sys
import time

import numpy as np
import pandas as pd

import fa_lib as A
from step1_base import diff_test
from step3_round2 import split_tab

sys.stdout.reconfigure(encoding="utf-8")
SETS = {"가치": A.FIN_VAL, "가치질": A.FIN_VAL + A.FIN_QUAL, "규모": ["logmcap"], "가치만": ["ep", "bp", "sp"], "질": A.FIN_QUAL}

if __name__ == "__main__":
    t0 = time.time()
    D = A.load()
    st = [s.date() for s in A.starts(D)]
    # AE 쪽 (새 시드 5개)
    cfg_ae = dict(seeds=[3, 4, 5, 6, 7], fin_sets={"가치": A.FIN_VAL}, fin_w=[0.5], methods=["AE(수익률)", "AE(수익률+재무)"],
                  rules=["업종", "업종+공적분"], stops=[4.0, None], costs=[0.002, 0.004])
    # 재무만·무작위 (오토인코더 없음)
    cfg_f = dict(seeds=[0], fin_sets={k: v for k, v in SETS.items()}, fin_w=[0.5], methods=["재무만"],
                 rules=["기본", "업종", "업종+공적분"], stops=[4.0, None], costs=[0.002, 0.004], random_n=100)
    res, per, trs = {}, {}, {}
    for nm, cfg in [("AE", cfg_ae), ("재무만", cfg_f)]:
        A.p(f"=== {nm}")
        r, pr, t, plog, cov = A.run_grid(D, cfg, verbose=False)
        res.update(r); per.update(pr); trs.update(t)
        plog.to_csv(A.OUT / f"4_최종_{nm}_짝.csv", index=False, encoding="utf-8-sig")
        A.touch_queue(f"4단계: 보완3 {nm} 끝")
    keys = [k for k in res if not k[0].startswith("무작위")]
    tab = A.table(D, res, per, trs, keys)
    # 무작위 분포 백분위
    rnd_rows, pctl = [], {}
    for k0 in sorted({k[1:] for k in res if k[0].startswith("무작위")}, key=str):
        ks = [k for k in res if k[0].startswith("무작위") and k[1:] == k0]
        shs = np.array([A.stats(A.cat(res[k]))["샤프"] for k in ks])
        rnd_rows.append({"규칙·진입·손절·비용": " · ".join(map(str, k0)), "무작위 샤프 평균": shs.mean(),
                         "상위5%": np.quantile(shs, 0.95), "상위1%": np.quantile(shs, 0.99)})
        per[("무작위평균",) + k0] = list(np.mean([per[k] for k in ks], axis=0))
        for k in keys:
            if k[1:] == k0:
                pctl[" · ".join(map(str, k))] = float((shs < tab.loc[" · ".join(map(str, k)), "샤프"]).mean())
    for k in [k for k in per if k[0].startswith("무작위#")]:
        del per[k]
    tab["무작위 대비 백분위"] = pd.Series(pctl)
    rnd = pd.DataFrame(rnd_rows)
    # 차이 검정
    pairs_cmp = []
    for stp in [4.0, None]:
        for cost in [0.002, 0.004]:
            pairs_cmp += [(("AE(수익률+가치·w0.5)", "업종", 2.0, stp, cost), ("AE(수익률)", "업종", 2.0, stp, cost)),
                          (("재무만(가치질)", "기본", 2.0, stp, cost), ("무작위평균", "기본", 2.0, stp, cost)),
                          (("재무만(가치질)", "기본", 2.0, stp, cost), ("재무만(규모)", "기본", 2.0, stp, cost)),
                          (("재무만(가치)", "기본", 2.0, stp, cost), ("무작위평균", "기본", 2.0, stp, cost)),
                          (("재무만(가치질)", "업종", 2.0, stp, cost), ("무작위평균", "업종", 2.0, stp, cost))]
    dt = diff_test(per, [a for a, _ in pairs_cmp], [b for _, b in pairs_cmp], st)
    dt.index = [f"{a[0]}·{a[1]} − {b[0]}·{b[1]} · 손절{a[3]} · 비용{a[4]}" for a, b in pairs_cmp]
    sp, up = split_tab(per, st, D)
    # 좋은 기간 2개 빼기
    drop = {}
    for k in keys:
        v = np.array(per[k])
        drop[" · ".join(map(str, k))] = np.sort(v)[:-2].mean()
    tab["좋은 기간 2개 뺀 기간 평균"] = pd.Series(drop)
    pertab = pd.DataFrame({" · ".join(map(str, k)): v for k, v in per.items()}, index=st)
    tab.to_csv(A.OUT / "4_최종_표.csv", encoding="utf-8-sig")
    rnd.to_csv(A.OUT / "4_최종_무작위.csv", index=False, encoding="utf-8-sig")
    dt.to_csv(A.OUT / "4_최종_차이검정.csv", encoding="utf-8-sig")
    sp.to_csv(A.OUT / "4_최종_나눠보기.csv", encoding="utf-8-sig")
    pertab.to_csv(A.OUT / "4_최종_기간별.csv", encoding="utf-8-sig")
    # 연도별·일별 (대표 4개, 손절 4, 비용 0.20%)
    rep = {"AE(수익률)·업종+공적분": ("AE(수익률)", "업종+공적분", 2.0, 4.0, 0.002),
           "AE(수익률+가치)·업종": ("AE(수익률+가치·w0.5)", "업종", 2.0, 4.0, 0.002),
           "재무만(가치질)·기본": ("재무만(가치질)", "기본", 2.0, 4.0, 0.002),
           "재무만(규모)·기본": ("재무만(규모)", "기본", 2.0, 4.0, 0.002)}
    daily = pd.DataFrame({nm: A.cat(res[k]) for nm, k in rep.items()})
    daily.to_csv(A.OUT / "4_최종_대표_일별.csv", encoding="utf-8-sig")
    yr = (1 + daily.fillna(0)).groupby(daily.index.year).prod() - 1
    yr.to_csv(A.OUT / "4_최종_연도별.csv", encoding="utf-8-sig")
    plt = A.setup_plot()
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for nm in daily:
        ax.plot((1 + daily[nm].fillna(0)).cumprod(), label=nm, lw=1.3)
    ax.axhline(1, color="gray", lw=0.6)
    ax.set_title("짝 고르는 방법별 누적수익 (비용 0.20% 차감, 2015-01~2026-10)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(A.CHART / "fig1_누적수익.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 4))
    d1 = np.array(per[rep["AE(수익률+가치)·업종"]]) - np.array(per[("AE(수익률)", "업종", 2.0, 4.0, 0.002)])
    d2 = np.array(per[rep["재무만(가치질)·기본"]]) - np.array(per[("무작위평균", "기본", 2.0, 4.0, 0.002)])
    xx = np.arange(len(st))
    ax.bar(xx - 0.2, d1 * 100, 0.4, label="재무 오토인코더 − 수익률 오토인코더 (업종)")
    ax.bar(xx + 0.2, d2 * 100, 0.4, label="재무만 − 무작위 평균 (기본)")
    ax.set_xticks(xx); ax.set_xticklabels([str(s)[:7] for s in st], rotation=70, fontsize=7)
    ax.set_ylabel("기간 수익 차이(%p)"); ax.axhline(0, color="k", lw=0.6)
    ax.set_title("기간별(6개월) 수익 차이"); ax.legend(fontsize=8); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(A.CHART / "fig2_기간별차이.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    ks = [k for k in res if k[0].startswith("무작위") and k[1:] == ("기본", 2.0, 4.0, 0.002)]
    shs = [A.stats(A.cat(res[k]))["샤프"] for k in ks]
    ax.hist(shs, bins=25, color="#9db4c0")
    for nm in ["재무만(가치질)", "재무만(가치)", "재무만(규모)"]:
        v = tab.loc[f"{nm} · 기본 · 2.0 · 4.0 · 0.002", "샤프"]
        ax.axvline(v, lw=1.5, label=f"{nm} {v:.2f}")
    ax.set_title("무작위 짝 100번 샤프 분포와 재무로 고른 짝 (기본 규칙)"); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(A.CHART / "fig3_무작위분포.png", dpi=150); plt.close(fig)
    show = tab[[c for c in ["CAGR", "샤프", "MDD", "기간 t", "플러스 기간", "매매 수", "손절 비율", "알파 t", "시장 베타", "무작위 대비 백분위", "좋은 기간 2개 뺀 기간 평균"]]]
    A.p(A.md(show, pct=A.PCT + ("좋은 기간 2개 뺀 기간 평균",)))
    A.p(A.md(rnd.set_index("규칙·진입·손절·비용"), digits=3))
    A.p(A.md(dt, pct=("기간 평균 차",)))
    A.p(A.md(sp.loc[[i for i in sp.index if "0.002" in i and "None" not in i]], pct=tuple(c for c in sp.columns if "평균" in c)))
    A.p(A.md(yr, pct=tuple(yr.columns)))
    A.p(f"끝 {time.time() - t0:.0f}초")
