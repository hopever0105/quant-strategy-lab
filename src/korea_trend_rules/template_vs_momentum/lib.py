# -*- coding: utf-8 -*-
import sys, json
from pathlib import Path
STRAT=Path(__file__).resolve().parent.parent; sys.path.insert(0,str(STRAT/"kr_mid_band")); sys.path.insert(1,str(STRAT/"kr_earn_filter"))
from mb_lib import *   # noqa
import importlib.util as _iu
_s=_iu.spec_from_file_location("kef",STRAT/"kr_earn_filter/lib.py"); _m=_iu.module_from_spec(_s); _s.loader.exec_module(_m); portw=_m.portw
HERE=Path(__file__).resolve().parent; RES,CH,W=HERE/"results",HERE/"charts",HERE/"work"
SEG={"학습":("2001-01-01",SPLIT[0]),"검증":(SPLIT[1],"2026-12-31"),"전체":("2001-01-01","2026-12-31")}
COND=["종가>150일선","종가>200일선","150>200일선","200일선 상승","50>150일선","저점의 1.3배 이상","고점의 75% 이상"]
def log(s):
    print(s,flush=True)
    with open(HERE/"진행기록.md","a",encoding="utf-8") as f: f.write(f"- {time.strftime('%Y-%m-%d %H:%M')} {s}\n")
def load(nm):
    """mk, ME(월말 위치), X: 월×종목 행렬(순위는 그날 유니버스 안 백분위)"""
    mk=market(nm); C=mk["C"].ffill(); idx,cols=C.index,C.columns; ME=[int(idx.get_loc(d)) for d in month_ends(idx,"2000-12-01")]; fn=W/f"X_{nm}.pkl"
    if fn.exists(): return mk,ME,pd.read_pickle(fn)
    rk=mk["RK"] if nm=="KR" else mk["RA"]; u=rk<=(500 if nm=="KR" else 1000); pr=lambda x:x.where(u).rank(axis=1,pct=True).values[ME].astype("float32")
    H,L=mk["H"].ffill(),mk["L"].ffill(); a,b,c=(C.rolling(n,min_periods=n).mean() for n in(50,150,200)); hi,lo=H.rolling(252,min_periods=200).max(),L.rolling(252,min_periods=200).min()
    cd=[C>b,C>c,b>c,c>c.shift(22),a>b,C>=1.3*lo,C>=.75*hi]; r=C.pct_change(fill_method=None); Cv=C.values; f=np.full((len(ME),len(cols)),np.nan); ok=mk["C"].notna().values
    for i,s in enumerate(ME):
        e=ME[i+1]+1 if i+1<len(ME) else len(idx)-1
        if s+1<e: f[i]=np.where(ok[s+1],Cv[e]/Cv[s+1]-1,np.nan)
    d=dict(U=u.values[ME]&ok[ME],cond=np.stack([x.values[ME] for x in cd]),mom=pr(C.shift(21)/C.shift(252)-1),hi=pr(C/C.rolling(252,min_periods=200).max()),vol=pr(r.rolling(60,min_periods=40).std()),rev=pr(C/C.shift(21)-1),size=pr(-rk),
           iv=(1/r.rolling(60,min_periods=40).std().clip(lower=.005)).fillna(0).values[ME],smooth=pr((r>0).where(mk["C"].notna()).rolling(252,min_periods=200).mean()),fwd=f)
    d["T"]=d["cond"].all(0)&d["U"]; pd.to_pickle(d,fn); return mk,ME,d
