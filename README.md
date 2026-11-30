<div align="center">

# ⚙️ quant-strategy-lab

**규칙 기반 매매·가치투자 전략을 코드로 구현하고 검증하는 저장소**

![Scanner](https://img.shields.io/badge/Scanner-완료-2da44e)
![Python](https://img.shields.io/badge/Python-3-3776ab)
![MySQL](https://img.shields.io/badge/MySQL-stock__db-4479a1)

</div>

---

## 🗂️ 저장소 구성

전략 하나는 `src/` 아래 폴더 하나로 추가합니다.

| 폴더 | 내용 | 상태 |
|---|---|---|
| [📈 src/heikin_ashi](src/heikin_ashi) | 하이킨아시 신호 스캐너 + 보유종목 점검 | ✅ 스캐너 · 🔨 백테스트 진행 중 |
| [💎 src/value_screen](src/value_screen) | 한국 주식 그레이엄·버핏식 가치 스크리닝과 백테스트 | ✅ 코드 작성 |
| [📉 src/macd_rsi_swing](src/macd_rsi_swing) | MACD 골든크로스·RSI 다이버전스 스윙 전략 백테스트 (한국 1999~2026, 상장폐지 포함) | ✅ 백테스트·보고서 — 비용 후 우위 없음 |
| [🧮 src/els_stepdown](src/els_stepdown) | KOSPI200·S&P500 2자산 스텝다운 ELS 몬테카를로 평가 (콴토, 해석해 검증, 민감도, 과거 경로 비교) | ✅ 평가·보고서 — 공정 쿠폰 연 8.07%(기본) |
| [🔁 src/cb_lsmc](src/cb_lsmc) | 전환사채 LSMC 평가 (미국형 전환권·조기상환청구권·리픽싱, 해석해·이항트리 검증, TF 신용위험) | ✅ 평가·보고서 — CB 가치 134.13(액면 100) |
| [🐢 src/turtle_ml_allocation](src/turtle_ml_allocation) | 25개 ETF 다자산 터틀 추세추종 + 머신러닝 메타 라벨링 (1998~2007 학습, 2008~2026 표본 밖, 가짜 학습 대조) | ✅ 백테스트·보고서 — 하락장 방어, ML은 개선 없음 |
| [🏗️ src/order_backlog](src/order_backlog) | 수주잔고 전략: 수주잔고가 매출보다 빨리 쌓이는 종목 매수 (한국 수주 업종 2016~, 미국 S&P500 2019~, DART·SEC 원문) | ✅ 백테스트·보고서 — 한국 연 33.7%(코스피 대비 알파 t 2.96), 미국은 SPY 수준 |
| [🏷️ src/midcap_value](src/midcap_value) | 래리 윌리엄스 추천 중형 가치주 ETF(VOE·Fidelity) vs SPY·QQQ, 6팩터 특성 추출, 한국판 중형 가치 지수(코스피, 상장폐지 포함) | ✅ 검증·보고서 — 미국·한국 모두 시장에 열위, 금리 상승 뒤 가치주 우위(2001~, t 2.7)는 보조 신호 |
| [🎯 src/druckenmiller_13f](src/druckenmiller_13f) | 드러켄밀러 13F(2011~2026, 62건) 매수 종목 특징·실력 검증 → 따라 사기·규칙·조합·ML 표본 밖 검증 → 수주잔고 신호 발굴 | ✅ 분석·보고서 — 실력은 확신 매수에만, 규칙화는 실패, 수주잔고만 생존(미국 IC t 4.05·한국 t 2.77) |
| [📏 src/larry_williams](src/larry_williams) | 래리 윌리엄스 매매 원칙 11가지(COT·채권·유가·패닉 매수·월말월초·선거·단기 시스템·우량주 필터) 검증 + 국내 전 종목 지표 검증(2000~2025, 상장폐지 포함) | ✅ 검증·보고서 — 수익을 더하는 원칙 없음, COT는 낙폭 −55%→−22%, 회전율·변동성·200일선은 전체 시장에서 유의(t −4.9·−4.0·+6.0) |
| [🚀 src/kullamaggie_breakout](src/kullamaggie_breakout) | 쿨라마기 EMA 돌파 모멘텀 매매 (국내 2000~2026, 상장폐지 포함, 무작위 대조·회전율 줄이기 128개 탐색) | ✅ 검증·보고서 — 비용 전 +0.07R(t 4.6), 비용 후 0, 최종 탈락 |
| [⏱️ src/hourly_youtube](src/hourly_youtube) | 유튜브 매매법 3종(로스·OBV켈트너·하이킨아시) 60분봉 재검증 (2023-12~2026-10) | ✅ 검증·보고서 — 일봉·시봉 모두 무작위 진입 못 이김 |
| [🌱 src/peter_lynch](src/peter_lynch) | 피터 린치 성장주 기준 A·B 검증 (국내, 상장폐지 포함) | ✅ 검증·보고서 — 기준 B 연 8.57% vs 6.10%, 알파 t 0.98 |
| [🧠 src/deep_learning_lab](src/deep_learning_lab) | 딥러닝 4종(MLP 자산배분·CNN 시장 타이밍·LSTM 한미 시차·오토인코더 페어)을 같은 입력의 단순 모델과 비교 검증 (워크포워드, 비용 차감, 학습 안 쓴 상품·고정 모델 재확인) | ✅ 검증·보고서 — 미국 밤사이 정보 → 반도체 ETF 장중 매수(로지스틱 상위 20%) 1회 +0.27% t 4.12, 샤프 0.94(보유 0.56), 나머지 3종은 단순 모델 못 넘음 |
| [☁️ src/ichimoku_lab](src/ichimoku_lab) | 일목균형표 전략 27종(구름·기준선·후행스팬·삼역호전·거래량·거시 필터) 지수 11개 주봉 검증 + 지수 돌려 담기·머신러닝·국내 전 종목(2000~2026, 상장폐지 포함) | ✅ 검증·보고서 — 지수 타이밍은 40주선 이상 정보 없음, 종목 '구름 상단 > 40주선' 제외 필터만 생존(연 +3.0%, t 4.7) |
| [🛑 src/leverage_brake](src/leverage_brake) | 나스닥100 1·2·3배 10년 적립 323구간 + 브레이크 21종·3단 감속, S&P500 1950~1999 표본 밖, 지수 11개 원화 | ✅ 검증·보고서 — 250일선이 3배 원금 미달 32.5%→4.6%(표본 밖 36.9%→6.9%), 나스닥100·220~260일 한정, 3단 감속 개선 없음 |
| [🏆 src/buyhold_winners](src/buyhold_winners) | 바이앤홀드 상위 종목 공통점: 성과지표 26개(절대·상대) × 보유 1·3·5·10년, 산 시점 특징 58개, 워크포워드·블록 교차검증, 비유동성·비용 검사 (국내 2000~2026, 상장폐지 포함) | ✅ 검증·보고서 — 1년 고르기 연 21.4%(코스피 10.1%, 알파 t 2.90), 3년은 비유동성 효과, 5·10년은 피하기만 생존 |
| [🔀 src/dual_momentum](src/dual_momentum) | 듀얼 모멘텀(12-1 상대 + 종목·시장 절대 모멘텀) 한국 시총 상위 500·미국 거래대금 상위 1,000 검증, 보완 3회(10분위·점수 5개 앞뒤 절반·무작위 200회) (2000~2026) | ✅ 검증·보고서 — 원래 듀얼은 효과 없음, 고변동 20% 제외 + 12-1(S4) 한국 연 8.0%·미국 11.4%, 개선 대부분은 저변동 몫, 2013년 이후 유의하지 않음 |
| [😱 src/fear_greed_bottom](src/fear_greed_bottom) | 공포탐욕지수 10 첫 도달 매수 검증 + 경기·신용 위험 신호 4개로 현금 비중 정하는 규칙 (미국 S&P500·나스닥100, 2007~2026) | ✅ 검증·보고서 — 공포 10 첫 도달은 바닥 신호 아님(6개월 추가 하락 중간값 −10.9%), 신호 3개 이상이면 현금: S&P500 최대 낙폭 −56.8%→−31.9%, 나스닥100 샤프 0.65→0.76, 위험 관리 보조로만 |
| [🔇 src/denoise_lab](src/denoise_lab) | 칼만 필터·웨이블릿·5일 이동중앙값으로 정제한 가격으로 마법공식·듀얼 모멘텀·볼린저 되돌림 재검증 + '실제가 − 정제가' 되돌림 신호 (한국 상장폐지 포함·미국, 2000~2026) | ✅ 검증·보고서 — 효과 없음: 듀얼·마법공식 차이 t 1 이하, 볼린저는 오히려 약해짐(한국 t 4.58→2.86), 잡음 되돌림은 단기 반전과 같음(통제 후 t −3.85), 양쪽 웨이블릿은 미래정보 함정 |
| [📐 src/earnings_accel](src/earnings_accel) | 이익 가속도(최근 4분기 영업이익 증가 폭의 변화)로 경기순환주 고르기, 한국 시총 상위 300(상장폐지 포함)·미국 S&P500, 공시 시점 반영 | ✅ 검증·보고서 — 효과 없음: 가속 상위 1/3 한국 연 2.5%(알파 t 0.29)·미국 14.2%(t 0.33), 상위−하위 t 0.10·0.96 |
| [📡 src/kospi_lead](src/kospi_lead) | 수출-코스피 시차, 국내·해외 거시 선행 후보 28개 앞뒤 절반 검증, 수출 예측(능형회귀) → 코스피 비중 2단계 (1981~2026) | ✅ 검증·보고서 — 코스피가 수출보다 5개월 먼저(상관 0.76), 선행 지표 통과 0개, 2단계 뒤 절반 연 10.9%·샤프 0.60(보유 0.44)·최대 낙폭 −19.7% |
| [🧪 src/ml_cv_label](src/ml_cv_label) | 머신러닝 주가 예측의 검증 방법(섞은 K-fold·겹침 제거 K-fold·전진 검증)과 레이블(고정 기간·트리플 배리어) 비교, LightGBM 월 리밸런싱 상위 10% (한국 상장폐지 포함·미국, 2000~2026) | ✅ 검증·보고서 — 검증 도구 완성(예측력 0 자료에서 섞은 K-fold AUC 0.59 vs 시간 순서 0.51). 미국 효과 없음(저변동 10% 규칙과 차이 t −0.07), 한국 보조(연 11.7%, 동일가중 대비 t 3.32, 요인 알파 t 1.80) |
| [📒 검증된_신호_장부.md](검증된_신호_장부.md) | 모든 프로젝트에서 검증 통과·보조·효과 없음으로 판정된 신호를 한곳에 모은 장부 | 🔄 프로젝트마다 갱신 |
| [🗄️ data_pipeline](data_pipeline) | 국내·미국 시장 데이터 수집 코드 (MySQL 저장) | ✅ 수집 코드 완료 |
| [📄 data](data) | 스캐너 입력 파일 설명 (실제 데이터는 미포함) | - |

---

## ▶️ 실행 방법

**하이킨아시 스캐너**

```bash
pip install -r requirements.txt
python src/heikin_ashi/heikin_scanner.py
```

입력 파일은 직접 준비해야 합니다. → [data/README.md](data/README.md)

**그레이엄·버핏 백테스트** (Spyder, conda 환경 `ta_env`, `#%%` 셀 단위)

1. `data_pipeline/kr_collect_core.py`: 종목·가격·재무 수집 (MySQL `stock_db`)
2. `data_pipeline/kr_dart_long.py`: OpenDART 장기 재무와 가격 보강 (하루 호출 한도에서 멈추면 다시 실행)
3. `data_pipeline/kr_delisted.py`: 상장폐지 종목
4. `src/value_screen/graham_screen_backtest.py`
5. `src/value_screen/buffett_screen_backtest.py`

**환경변수** (코드에 직접 쓰지 않습니다): `DB_PW`, `DART_KEY`, `KRX_ID`, `KRX_PW`
윈도우: `setx DB_PW "비밀번호"` 실행 후 Spyder를 다시 켭니다.

**DB 테이블**: `kor_ticker`, `kor_price`, `kor_fs`, `kor_sector`, `crawl_log`, `dart_corp`, `dart_fs`, `kor_delisted`, `kor_price_delisted`

---

## 🔒 보안·데이터 원칙

비밀번호, 계좌번호, API 키, 실제 보유종목 파일, 결과 엑셀은 저장소에 올리지 않습니다 (`.gitignore`).

## 🔗 관련 저장소

- 지수 개발·ETF 기획·ETF 중복 분석: [etf-solution-lab](https://github.com/hopever0105/etf-solution-lab)
- 책 실습 코드 정리: study-notes (비공개)