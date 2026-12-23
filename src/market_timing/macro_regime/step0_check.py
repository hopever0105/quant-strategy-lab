# -*- coding: utf-8 -*-
"""공용 코드 기준값 점검: 국내 패널 보정 건수, 가격제한폭 초과, 상·하위 5일."""
import sys, pandas as pd, numpy as np
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"quant"))
import ohlc_panel
o=ohlc_panel.load(); c=o["c"].astype("float64"); c=c.where(c>0).ffill(); r=c.pct_change(fill_method=None)
print("패널",c.shape,c.index[0].date(),c.index[-1].date(),"보정",len(o["breaks"]))
lim=o["lim"]; print("가격제한폭 자료",type(lim)); 
L=pd.Series(np.where(c.index<pd.Timestamp("2015-06-15"),.15,.30),index=c.index); print("제한폭 초과(+0.5%p)",int((r.abs().gt(L+.005,axis=0)).sum().sum()))
ew=r.mean(axis=1).loc["2001":]; print("동일가중 상위5",ew.nlargest(5).round(4).to_dict()); print("하위5",ew.nsmallest(5).round(4).to_dict()); print("동일가중 연수익",round((1+ew).prod()**(252/len(ew))-1,4))
