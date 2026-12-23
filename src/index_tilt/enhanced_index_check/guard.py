"""기존 폴더에 쓰지 않고, 인터넷도 쓰지 않게 막는다(이 PC 의 DB 만 허용)."""
import sys, socket, builtins, os
from pathlib import Path
sys.dont_write_bytecode = True; HERE = Path(__file__).resolve().parent; ST = HERE.parent; W = HERE / "work"
_c = socket.socket.connect
def _conn(s, a):
    if isinstance(a, tuple) and a[0] not in ("127.0.0.1", "localhost", "::1"): raise OSError("인터넷 요청 막음: %s" % (a[0],))
    return _c(s, a)
socket.socket.connect = _conn
import pandas as pd, numpy as np, warnings; warnings.filterwarnings("ignore")
def mine(p): 
    try: return HERE in Path(p).resolve().parents
    except TypeError: return True
for cl in (pd.DataFrame, pd.Series):
    for f in ("to_csv", "to_pickle"):
        o = getattr(cl, f)
        def g(self, p=None, *a, _o=o, **k): return _o(self, p, *a, **k) if p is None or mine(p) else None
        setattr(cl, f, g)
_tp = pd.to_pickle; pd.to_pickle = lambda x, p, *a, **k: _tp(x, p, *a, **k) if mine(p) else None
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.figure as mf
_s = mf.Figure.savefig; mf.Figure.savefig = lambda self, p, *a, **k: _s(self, p, *a, **k) if mine(p) else None
_op = builtins.open
def _open(f, mode="r", *a, **k):
    if any(c in mode for c in "wax+") and isinstance(f, (str, Path)) and ST in Path(f).resolve().parents and not mine(f): return _op(os.devnull, mode, *a, **k)
    return _op(f, mode, *a, **k)
builtins.open = _open
def add(path, *a): sys.path.insert(0, str(ST / path)); os.chdir(ST / path)
def mon(r): r = r.dropna(); return (1 + r).groupby(r.index.to_period("M")).prod() - 1
