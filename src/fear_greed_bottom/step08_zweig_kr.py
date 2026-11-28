# -*- coding: utf-8 -*-
"""8단계: 츠바이크 브레스 쓰러스트 (국내 전체 종목, 상장폐지 포함)

- 상승·하락 종목 수: quant/ohlc_panel.py load() 수정주가 패널(유가증권·코스닥, 상장폐지 포함) → data.kr_breadth()
- 규칙은 7단계와 같음(10일 이동평균 0.40 미만 → 10거래일 안 0.615 초과)
- 신호 후 코스피 1·3·6·12개월 수익을 아무 날 매수와 비교
- 국내 시장 폭 패널은 2026-10-22까지(그 뒤 19거래일은 패널 미갱신) → 신호는 그때까지만
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data  # noqa: E402
from step07_zweig_us import run  # noqa: E402


def main():
    kr = data.load()["kr"]
    b = kr.dropna(subset=["b_n"])
    print(f"국내 시장 폭 마지막 날 {b.index[-1].date()}")
    run(b["b_adv"], b["b_dec"], {"코스피": kr["kospi"]}, "08", "국내 츠바이크 브레스 쓰러스트(상장폐지 포함)")


if __name__ == "__main__":
    main()
