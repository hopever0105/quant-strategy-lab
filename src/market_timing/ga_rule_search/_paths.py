# -*- coding: utf-8 -*-
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
QUANT = HERE.parents[2] / "quant"
sys.path.insert(0, str(QUANT))
sys.path.insert(0, str(HERE.parent / "dual_momentum"))
RES, CH, WORK = HERE / "results", HERE / "charts", HERE / "work"
