# 바이앤홀드 공통점 → WorldQuant BRAIN 수식 (미국, USA 지역)

한국 연구에서 나온 "오래 들고 있기 좋은 종목" 특징을 BRAIN 수식으로 옮겼다.
로컬 미국 데이터(us_price)는 상장폐지 종목이 빠져 있어서(생존편향), 판정은 상장폐지가 포함된 BRAIN 시뮬레이션에서 한다.

## 권장 설정 (시작값)
- Region USA / Universe TOP3000 (거래 적은 종목 효과를 보려면 TOP1000보다 넓게) / Delay 1
- Neutralization: Subindustry (업종 효과 제거) → 안 되면 Industry
- Decay: 장기 보유 신호라 회전율을 줄이려고 10~20부터
- Truncation 0.08

## 수식

| # | 이름 | 수식 | 한국 근거 | 로컬 미국 결과(생존편향 주의) |
|---|---|---|---|---|
| 1 | 낮은 회전율 | `rank(-ts_mean(volume, 20) / sharesout)` | 좋은 종목 공통점 상위(회전율 낮을수록), 신호 장부 #1과 같은 방향 | 반대: 회전율 높은 쪽이 36개월 연 +6.8%p (t −4.2) |
| 2 | 거래 적은 종목(비유동성) | `rank(-ts_mean(volume * close, 60) / cap)` 또는 `rank(-adv20)` 를 시총 중립으로 | 3년 규칙 초과수익의 대부분이 거래대금 하위에서 나옴 | 시험 안 함 (BRAIN에서 확인) |
| 3 | 저변동 | `rank(-ts_std_dev(returns, 60))` | 좋은 종목 공통점, 80% 손실 종목의 반대 | 순위 상관(IC) 36개월 0.13 (t 5.3), 상위−하위 수익 차이는 0 근처 |
| 4 | 과거 3년 낙폭 작음 | `rank(ts_min(close / ts_max(close, 756) - 1, 756))` | 80% 손실 종목의 가장 강한 특징(t 29.5)의 반대 | IC 36개월 0.10 (t 4.1), 수익 차이 0 근처 |
| 5 | 결합(회전율 없이) | `rank(rank(-ts_std_dev(returns, 60)) + rank(ts_min(close / ts_max(close, 756) - 1, 756)))` | 3 + 4 | IC 36개월 0.14 (t 5.6) |
| 6 | 결합(셋 다) | `rank(rank(-ts_mean(volume, 20) / sharesout) + rank(-ts_std_dev(returns, 60)) + rank(ts_min(close / ts_max(close, 756) - 1, 756)))` | 1 + 3 + 4 | 회전율 때문에 상위−하위 음수 |
| 7 | 과거 3년 성과 반전 | `rank(-ts_sum(returns, 756))` | 좋은 종목은 과거 3년 젠센알파·최고배수가 오히려 낮았음 | 시험 안 함 |

## 해석 메모
- 로컬 미국에서 IC(순위 상관)는 양수인데 상위−하위 수익 차이가 0 근처인 것은 **고변동 종목 몇 개의 큰 수익이 평균을 끌어올렸을 가능성**이 크다(순위로는 저변동이 낫지만 평균으로는 비김. 확인은 안 함). BRAIN은 순위 기반이라 IC 쪽이 더 가까울 수 있다.
- 회전율이 미국에서 반대로 나온 것은 생존편향 방향과 같다(거래 많고 망한 종목이 빠져 있음). BRAIN에서 반드시 다시 본다.
- BRAIN 제출 기준(Sharpe·Fitness·Turnover)은 06_퀀트공부/WorldQuant_BRAIN/ 사용설명서를 따른다.
