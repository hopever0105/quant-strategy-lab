# -*- coding: utf-8 -*-
from pathlib import Path
import pandas as pd
R = Path(__file__).resolve().parent / "results"
P = pd.read_pickle(R / "panel.pkl")
W = P[P["시장상위"] | P["섹터상위"]].sort_values(["연도", "시장", "점수순위"])
note = pd.DataFrame({"내용": [
    "상위 종목 = 그해 1년 PSR·소르티노·칼마5·정보비율 순위 평균 (사후). 시장별 상위20, 섹터별 상위3. 2002~2025.",
    "특징 = 전년 말(연초 매수 시점)에 알 수 있던 값. 재무는 그때 공시돼 있던 전전년도 연간(2015~2025만).",
    "백분위 50 = 보통, 배율 = 그 특징 5분위에서 상위 종목이 나올 확률 ÷ 평균 확률(1.0 = 효과 없음).",
    "'사후_' 항목은 그해 실적(연초엔 몰랐던 값) → 급등이 실적과 함께였는지 확인용.",
    "대상: 전년 말 20일 평균 거래대금 3억 원 이상 보통주, 그해 상장폐지 종목 포함.",
]})
with pd.ExcelWriter(R / "상위종목_공통점.xlsx") as w:
    note.to_excel(w, sheet_name="설명", index=False)
    pd.read_csv(R / "traits_summary.csv").round(3).to_excel(w, sheet_name="공통점_요약", index=False)
    pd.read_csv(R / "combo_lift.csv").round(3).to_excel(w, sheet_name="겹치기", index=False)
    pd.read_csv(R / "traits_by_sector.csv").round(3).to_excel(w, sheet_name="섹터별_공통점", index=False)
    pd.read_csv(R / "sector_share.csv").round(3).to_excel(w, sheet_name="섹터_쏠림", index=False)
    W.round(4).to_excel(w, sheet_name="상위종목_원자료", index=False)
print(len(W))
