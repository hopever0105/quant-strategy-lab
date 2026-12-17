import sys
from pathlib import Path
import numpy as np, pandas as pd
V = Path(__file__).resolve().parents[1] / "vol_regime_rule"
def ref_signal():
    sys.path.insert(0, str(V))
    import importlib.util
    spec = importlib.util.spec_from_file_location("volreg_lib", V / "lib.py"); lib = importlib.util.module_from_spec(spec); spec.loader.exec_module(lib)
    p = lib.load_panel(); out = []
    for code in ["091160", "091230"]:
        d = p[p.code == code].reset_index(drop=True)
        sig, w = lib.signal(d, {"vol": "3rd", "size": True})
        net = np.where(sig, d["intra"] * w - 0.001 * w, 0.0)
        out.append(pd.DataFrame({"date": d["date"], "code": code, "pct_ref": d["pct"], "signal_ref": sig.values, "weight_ref": np.where(sig, w, 0.0), "net_ref": net}))
    return pd.concat(out)
