# -*- coding: utf-8 -*-
from mr_lib import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"Malgun Gothic","axes.unicode_minus":False,"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
T=pd.read_csv(RES/"4_regime_table.csv"); C={"가치롱숏":"#2a78d6","모멘텀롱숏":"#eb6834"}
def bars(ax,mk,src,order,ti):
    g=T[(T.시장==mk)&(T.분류==src)]
    for j,f in enumerate(C):
        x=g[g.팩터==f].set_index("국면").reindex(order); b=ax.bar(np.arange(len(order))+(j-.5)*.36,x.연평균*100,.34,color=C[f],label=f.replace("롱숏"," 상위-하위")); ax.bar_label(b,[f"{v*100:.1f}\n(t {t:.1f})" for v,t in zip(x.연평균,x.t)],fontsize=7.5,padding=2)
    n=g[g.팩터=="시장초과"].set_index("국면").달.reindex(order); ax.set_xticks(range(len(order)),[f"{o}\n{int(k)}개월" for o,k in zip(order,n)]); ax.axhline(0,color="#888",lw=.8); ax.set_title(ti,fontsize=10); ax.margins(y=.22)
O4=["회복","확장","둔화","수축"]
for mk,nm in(("US","미국 2001~2026"),("KR","한국 2006~2026")):
    f,a=plt.subplots(1,2,figsize=(11,4.4),sharey=True); bars(a[0],mk,"CLI 실시간 발표판",O4,f"{nm}: 그때 발표된 CLI"); bars(a[1],mk,"CLI 최신 개정판(지연 없음, 매매 불가)",O4,f"{nm}: 나중에 고쳐진 CLI(매매 불가)"); a[0].set_ylabel("다음 달 수익 연평균 %"); a[0].legend(frameon=False,fontsize=8); f.tight_layout(); f.savefig(CH/f"regime_factor_{mk}.png",dpi=160); plt.close(f)
for mk in("US","KR"):
    S=pd.read_pickle(W/f"final_{mk}.pkl"); f,a=plt.subplots(figsize=(10,4.6))
    for n,c in(("최종","#2a78d6"),("반반+같은 변동성 맞춤","#eb6834"),("반반 고정","#888888"),("기본 CLI 4국면","#1baf7a")): q=(1+S[n].net).cumprod(); a.plot(q.index.to_timestamp("M"),q,label=n,color=c,lw=1.8)
    a.axvline(pd.Period(SPLIT[mk][2],"M").to_timestamp(),color="#555",ls="--",lw=1); a.text(pd.Period(SPLIT[mk][2],"M").to_timestamp(),a.get_ylim()[1],"  검증 시작",va="top",fontsize=9); a.set_yscale("log"); from matplotlib.ticker import FuncFormatter as FF; a.yaxis.set_major_formatter(FF(lambda v,_:f"{v:g}")); a.yaxis.set_minor_formatter(FF(lambda v,_:f"{v:.1f}")); a.set_ylabel("1에서 시작한 자산(로그)"); a.legend(frameon=False); a.set_title("미국 가치·모멘텀 롱숏" if mk=="US" else "한국 가치·모멘텀 롱온리"); f.tight_layout(); f.savefig(CH/f"equity_{mk}.png",dpi=160); plt.close(f)
f,a=plt.subplots(1,2,figsize=(10,3.8))
for x,mk,n in zip(a,("US","KR"),("미국","한국")): z=pd.read_pickle(W/f"fake_{mk}.pkl")*100; x.hist(z,15,color="#b9c4d0"); S=pd.read_pickle(W/f"final_{mk}.pkl"); v=(S["최종"].net-S["반반+같은 변동성 맞춤"].net).mean()*1200; x.axvline(v,color="#2a78d6",lw=2,label=f"실제 레짐 {v:.1f}%p"); x.set_title(f"{n}: 시간축을 돌린 가짜 레짐 60개"); x.set_xlabel("반반(같은 변동성 맞춤) 대비 연 초과 %p"); x.legend(frameon=False)
f.tight_layout(); f.savefig(CH/"fake_regime.png",dpi=160); plt.close(f)
L=pd.read_pickle(W/"cli_latest.pkl").USA; X=vint("US"); fr=pd.Series({e:X[e].dropna().iloc[-1] for e in X.columns}); fr.index=[X[e].dropna().index[-1] for e in X.columns]
f,a=plt.subplots(figsize=(10,4)); a.plot(L.loc["2001":].index.to_timestamp(),L.loc["2001":],color="#2a78d6",label="2026-12 개정판"); fr=fr[~fr.index.duplicated()]; a.plot(fr.index.to_timestamp(),fr,color="#eb6834",lw=1.3,label="처음 발표된 값"); a.axhline(100,color="#888",lw=.8); a.legend(frameon=False); a.set_title("미국 경기선행지수(CLI): 처음 발표된 값과 고쳐진 값"); f.tight_layout(); f.savefig(CH/"cli_first_vs_revised.png",dpi=160); plt.close(f)
print("차트",[p.name for p in CH.glob('*.png')])
