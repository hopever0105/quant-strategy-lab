# 폴더를 옮긴 뒤 기존 라이브러리의 QUANT 경로가 어긋나 있어, 맞는 경로와 DB 설정을 먼저 읽는다(기존 파일은 고치지 않음)
import sys
from pathlib import Path
from dotenv import load_dotenv
HERE = Path(__file__).resolve().parent; STRAT = HERE.parent; QUANT = STRAT.parents[1] / "quant"
load_dotenv(QUANT / ".env")
for p in (STRAT / "ae_pairs", STRAT / "dual_momentum", QUANT):
    sys.path.insert(0, str(p))
