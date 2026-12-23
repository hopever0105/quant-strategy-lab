from mb_lib import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"]="Malgun Gothic"; plt.rcParams["axes.unicode_minus"]=False
OR=["추세 템플릿","52주 신고가","RSI 50 회복","MACD 48-104-36","20/60일선 교차","55일 신고가","MACD 12-26-9","볼린저 안쪽 띠 위"]
E4=pd.read_csv(RES/"4_event_old_def.csv").set_index("규칙"); E=pd.read_csv(RES/"1_event_KR.csv")
def bars(ax,s,t): 
    y=np.arange(len(OR))
    for i,(l,c,v) in enumerate(s): ax.barh(y+(i-.5)*.36,v.reindex(OR)*100,.34,color=c,label=l)
    ax.set_yticks(y,OR); ax.invert_yaxis(); ax.axvline(0,color="#555",lw=.8); ax.set_title(t,fontsize=11,loc="left"); ax.set_xlabel("신호 종목 빼기 비교 종목 (%p, 진입일 평균)"); ax.grid(axis="x",alpha=.25); [ax.spines[k].set_visible(False) for k in("top","right")]
fg,ax=plt.subplots(1,2,figsize=(12,5),sharey=True); A=E4[E4["구간"]=="1~200"]; B=E4[E4["구간"]=="201~500"]
bars(ax[0],[("거래대금 1~200위","#9aa5b1",A["전체_날짜평균"]),("거래대금 201~500위","#2a6fbb",B["전체_날짜평균"])],"이전 방식: 상위 500 전체와 비교"); bars(ax[1],[("거래대금 1~200위","#9aa5b1",A["구간_날짜평균"]),("거래대금 201~500위","#2a6fbb",B["구간_날짜평균"])],"고친 방식: 같은 순위 구간끼리 비교"); ax[0].legend(frameon=False,loc="lower right"); fg.tight_layout(); fg.savefig(CH/"old_vs_band.png",dpi=150)
g=["1~100","101~200","201~300","301~400","401~500","501~750","751~1000"]; X=E[(E["순위기준"]=="시총")&E["구간"].isin(g)].pivot(index="규칙",columns="구간",values="구간_날짜t").loc[OR,g]; V=E[(E["순위기준"]=="시총")&E["구간"].isin(g)].pivot(index="규칙",columns="구간",values="구간_날짜평균").loc[OR,g]
fg,ax=plt.subplots(figsize=(10,5)); im=ax.imshow(X,cmap="RdBu",vmin=-5,vmax=5,aspect="auto"); ax.set_xticks(range(7),g); ax.set_yticks(range(8),OR); [ax.text(j,i,f"{V.iloc[i,j]*100:+.1f}%\nt {X.iloc[i,j]:.1f}",ha="center",va="center",fontsize=8,color="white" if abs(X.iloc[i,j])>3.4 else "#222") for i in range(8) for j in range(7)]; ax.set_xlabel("월말 시가총액 순위"); ax.set_title("같은 구간 평균 종목 대비 차이(색 = t)",loc="left",fontsize=11); fg.colorbar(im); fg.tight_layout(); fg.savefig(CH/"cap_band_heat.png",dpi=150)
P=pd.read_pickle(W/"final.pkl"); mk=market("KR"); fg,ax=plt.subplots(figsize=(10,5)); 
for l,r,c in(("최종(신고가형 규칙 + 거름망)",P["fin"]["r"],"#2a6fbb"),("거름망만(추세 규칙 뺌)",P["ctl"]["r"],"#e08a1e"),("201~500위 전 종목",P["ew"]["r"],"#9aa5b1"),("코스피",mk["bench"].reindex(P["ew"]["r"].index),"#444")): ax.plot((1+r).cumprod(),label=l,color=c,lw=1.6)
ax.set_yscale("log"); ax.axvline(pd.Timestamp(SPLIT[1]),color="#888",ls="--",lw=1); ax.text(pd.Timestamp(SPLIT[1]),ax.get_ylim()[1]*.75," 검증 시작",fontsize=9); ax.legend(frameon=False); ax.grid(alpha=.25); ax.set_title("1원의 변화(로그 눈금, 비용 뒤)",loc="left",fontsize=11); fg.tight_layout(); fg.savefig(CH/"equity.png",dpi=150)
R=pd.read_csv(RES/"3_random.csv"); fg,ax=plt.subplots(figsize=(8,4)); ax.hist(R["전체"],15,color="#9aa5b1"); ax.axvline(.719,color="#2a6fbb",lw=2); ax.text(.71,ax.get_ylim()[1]*.9,"실제 0.72",ha="right",color="#2a6fbb"); ax.set_xlabel("전체 구간 샤프"); ax.set_title("같은 거름망 안에서 같은 수를 무작위로 뽑은 60번",loc="left",fontsize=11); fg.tight_layout(); fg.savefig(CH/"random60.png",dpi=150)
