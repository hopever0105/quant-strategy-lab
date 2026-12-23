"""보고서 1~7번에 넣을 그림·모음 표. 저장된 결과만 읽어 그린다(새 시험 없음). python figs.py [번호...]"""
import sys; from pathlib import Path; import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent; S=H.parent; N,O,G,A,R="#0b3c6f","#d08a2e","#3f9c8f","#9aa3ad","#c0504d"
plt.rcParams.update({"font.family":"Malgun Gothic","axes.unicode_minus":False,"font.size":11,"axes.spines.top":False,"axes.spines.right":False,"legend.frameon":False})
f=lambda x,n=1,u="":(f"{0:.{n}f}" if round(x,n)==0 else f"{x:+.{n}f}")+u; ts=lambda s:s.index.to_timestamp() if isinstance(s.index,pd.PeriodIndex) else s.index
def save(fg,n,name,note):
    for x in fg.findobj(matplotlib.text.Text): x.set_text(x.get_text().replace("−","-"))   # 이 글꼴에는 긴 빼기 기호가 없음
    note=note.replace("−","-")
    d=H/str(n); d.mkdir(exist_ok=True); fg.tight_layout(rect=(0,.045,1,1)); fg.text(.012,.012,note,fontsize=8.5,color="#555"); fg.savefig(d/f"{name}.png",dpi=150); plt.close(fg); print(n,name)
def tab(n,name,df): d=H/str(n); d.mkdir(exist_ok=True); df.to_csv(d/f"{name}.csv",index=False,encoding="utf-8-sig"); print(n,name,"\n"+df.to_string(index=False))
def r1():
    k=pd.read_pickle(S/"enhanced_index_check/work/c2.pkl"); fg,ax=plt.subplots(figsize=(10,5))
    for key,c,l in (("② 6개 전부 평균",N,"고르지 않은 여섯 모형 평균(주 결과)"),("기본판 37·51·57",O,"전체 기간을 보고 고른 셋"),("③ 2014년까지로 고른 37·40·57",G,"2014년까지 성과로 고른 셋"),("적기 저장 파일 96개 평균",A,"저장된 예측 96개 평균")): s=k[key]*100; ax.plot(ts(s),s.cumsum(),color=c,lw=2.4 if c==N else 1.7,label=f"{l}: 연 {f(s.mean()*12)}%p"); print("  ",l,s.mean()*12)
    ax.axvline(pd.Timestamp("2015-01-01"),color="#666",lw=.9,ls="--"); ax.axhline(0,color="#444",lw=.8); ax.text(pd.Timestamp("2015-03-01"),1,"2015년",fontsize=9,color="#666"); ax.set_ylabel("지수보다 더 번 폭의 누적(%p)"); ax.set_title("모형을 어떻게 골라도 우리 지수보다는 앞섰다",loc="left"); ax.legend(loc="upper left"); save(fg,1,"01_고르는방법별_누적초과","2005-02~2026-08, 매달 교체, 편도 0.25% 비용 뒤. 비교 대상은 우리가 만든 시가총액 상위 200 지수(코스피200이 아님).")
    e=pd.read_csv(S/"enhanced_index_recheck/results/4_실제구성_비교.csv"); e=e[e["ETF"].astype(str).str.zfill(6)=="069500"]; fg,ax=plt.subplots(1,2,figsize=(10,4.4),sharey=True)
    for x,n in zip(ax,("삼성전자","하이닉스")):
        i=np.arange(len(e))
        for j,(p,c,l) in enumerate((("우리",A,"우리 지수"),("실제",N,"실제 코스피200 구성"))): b=x.bar(i+(j-.5)*.38,e[f"{p}_{n}"],.36,color=c,label=l); len(e)<9 and x.bar_label(b,fmt="%.1f",fontsize=8)
        x.set_xticks(i,e["달"].str[2:].str.replace("-",".")); x.set_title(n.replace("하이닉스","SK하이닉스"),loc="left")
    ax[0].set_ylabel("지수 안 비중(%)"); ax[0].set_ylim(0,ax[0].get_ylim()[1]*1.18); ax[0].legend(loc="upper left",fontsize=9,ncol=2); save(fg,1,"02_두종목_비중","실제 구성은 코스피200을 따르는 ETF의 월말 구성 내역. 우리 지수는 유동주식을 반영하지 않은 시가총액 가중."); print(e.to_string())
    a=k["② 6개 전부 평균"]; b=pd.read_csv(S/"enhanced_index_recheck/results/6_실제구성_월초과.csv",index_col=0).iloc[:,0]; b.index=pd.PeriodIndex(b.index,freq="M"); j=a.index.intersection(b.index); fg,ax=plt.subplots(figsize=(10,4.8))
    for s,c,l in ((a[j],A,"우리가 만든 지수에 기울이기"),(b[j],N,"실제 코스피200 구성에 기울이기")): ax.plot(ts(s),s.cumsum()*100,color=c,lw=2.2,label=f"{l}: 연 {f(s.mean()*1200)}%p"); print("  ",l,s.mean()*1200,s["2015":].mean()*1200,j[0],j[-1])
    ax.axhline(0,color="#444",lw=.8); ax.set_ylabel("바탕 지수보다 더 번 폭의 누적(%p)"); ax.set_title("바탕을 실제 코스피200 구성으로 바꾸면 초과가 줄어든다",loc="left"); ax.legend(loc="upper left"); save(fg,1,"03_바탕지수별_누적초과",f"{j[0]}~{j[-1]}, 여섯 모형 평균, 종목마다 ±0.5%p, 편도 0.25% 비용 뒤. 초과는 각자 자기 바탕 지수와 비교.")
def r2():
    sys.path.insert(0,str(S/"report_gaps")); src=(S/"report_gaps/groups.py").read_text(encoding="utf-8"); g={}; exec(src[:src.index("assert sum(map(len")].replace("from guard import *; import re","import re").replace("MY=HERE; ","").replace("ST/","S/").replace("ST.","S."),{"S":S,"Path":Path},g); GR=g["G"]; assert sum(map(len,GR.values()))==96
    nm={"S-020":"삼중 지수평균 변화율","S-032":"수직·수평 필터","S-040":"효율비","S-045":"스윙 지수","S-046":"매집·분산","S-094":"일목 순위","S-091":"모멘텀 ÷ 변동 폭"}; D={}
    for m in ("KR","US"): t=pd.read_csv(S/f"ind_recheck2/results/3_판_C_{m}.csv"); D[m]=pd.DataFrame({k:t[t["구간"]==k].set_index("ID")["신호뺀대조대비"]*100 for k in ("학습","검증")}|{"t":t[t["구간"]=="전체"].set_index("ID")["신호뺀대조t"]})
    fg,ax=plt.subplots(1,2,figsize=(11,5.4),sharey=True)
    for x,m,cut,tt in zip(ax,("KR","US"),(4.41,4.29),("한국","미국")):
        d=D[m]; s=d["t"]>cut; x.axhline(0,c="#888",lw=.8); x.axvline(0,c="#888",lw=.8); x.scatter(d["학습"],d["검증"],s=20,c=A,label=f"안 남은 지표 {(~s).sum()}개"); 
        if s.any(): x.scatter(d[s]["학습"],d[s]["검증"],s=42,c=R,label=f"일부 남은 지표 {s.sum()}개")
        for j,(i,r) in enumerate(d[s].sort_values("검증").iterrows()): x.annotate(nm[i],(r["학습"],r["검증"]),xytext=(-60,-1.0+j*1.25),textcoords=("offset points","data"),fontsize=8.5,ha="right",va="center",arrowprops=dict(arrowstyle="-",color="#bbb",lw=.7)) if False else None
        if s.any():
            q=d.loc[["S-020","S-094","S-045","S-032","S-091","S-046","S-040"]]; assert set(q.index)==set(d[s].index); y=[-5.6,-3.4,-1.2,1.0,3.2,5.4,7.5]
            for (i,r),yy in zip(q.iterrows(),y): x.annotate(nm[i],(r["학습"],r["검증"]),xytext=(16.5,yy),fontsize=9,va="center",arrowprops=dict(arrowstyle="-",color="#c9a0a0",lw=.7,relpos=(0,.5)))
            x.set_xlim(right=25)
        x.set(xlabel="앞 기간(2001~2014) 더 번 폭, 연 %p"); x.set_title(tt,loc="left"); x.set_ylim(-13,9.5); x.legend(loc="lower left",fontsize=9,frameon=True,facecolor="w",edgecolor="w",framealpha=1)
    ax[0].set_ylabel("뒤 기간(2015~2026) 더 번 폭, 연 %p"); save(fg,2,"01_앞기간_뒤기간","지표 96개의 최종 규칙. 같은 거름망에서 신호만 뺀 규칙보다 더 번 폭(비용 뒤: 한국 편도 0.25%, 미국 0.10%). '일부 남음'은 여러 번 시험한 효과를 바로잡은 합격선(한국 t 4.41, 미국 4.29)을 넘은 것.")
    fg,ax=plt.subplots(1,2,figsize=(11,5),sharey=True); L=list(GR); rng=np.random.default_rng(0)
    for x,m,c,tt in zip(ax,("KR","US"),(N,O),("한국","미국")):
        for i,k in enumerate(L): v=D[m].loc[GR[k],"검증"]; x.scatter(v,i+rng.uniform(-.17,.17,len(v)),s=20,color=c,alpha=.55); x.plot([v.mean()]*2,[i-.32,i+.32],color=R,lw=2.4,label="묶음 평균" if i==0 else None); print("  ",m,k,round(v.mean(),2),(v>0).sum())
        x.axvline(0,color="#444",lw=.8); x.set_title(tt,loc="left"); x.set_xlabel("2015년 이후 더 번 폭, 연 %p")
    ax[0].set_yticks(range(len(L)),[f"{k} ({len(GR[k])}개)" for k in L]); ax[0].invert_yaxis(); ax[1].legend(loc="lower right",fontsize=9); save(fg,2,"02_묶음별_분포","점 하나가 지표 하나(모두 96개). 2015-01~2026, 같은 거름망에서 신호만 뺀 규칙과 비교, 비용 뒤(한국 편도 0.25%, 미국 0.10%).")
def r3():
    fg,ax=plt.subplots(figsize=(8.4,4.6)); v=[2.04,.50,1.09,.29]; t=[4.98,1.96,3.89,1.23]; b=ax.bar(["가장 좋은 쪽 - 가장 나쁜 쪽\n실적 발표 직후 달","가장 좋은 쪽 - 가장 나쁜 쪽\n나머지 달","가장 좋은 쪽 - 전체 평균\n실적 발표 직후 달","가장 좋은 쪽 - 전체 평균\n나머지 달"],v,color=[N,"#a9bdd2",O,"#ecd3b0"],width=.62); ax.bar_label(b,[f"{f(q,2)}%p\n(t {z:.1f})" for q,z in zip(v,t)],fontsize=9.5,padding=2); ax.set_ylim(0,2.6); ax.set_ylabel("한 달 평균 차이(%p)"); ax.tick_params(axis="x",labelsize=9); ax.set_title("효과는 실적이 나온 직후 한 달에 몰린다",loc="left"); save(fg,3,"01_실적발표직후_효과","2019-05~2026-09 신호. 발표 직후 달(3·5·8·11월 말 신호) 30달, 나머지 59달. 이익 변화로 다섯 묶음, 같은 비중, 비용 전.")
    r=pd.read_csv(S/"winner_traits/results_v2/3_무작위_섞기.csv")["mu"]*100; fg,ax=plt.subplots(figsize=(8.4,4.4)); ax.hist(r,30,color=A); ax.axvline(1.01,color=R,lw=2.4); ax.text(.99,ax.get_ylim()[1]*.9,"실제 +1.01%p",color=R,ha="right"); ax.text(r.max()+.02,2,f"섞은 것 중 최대 {f(r.max(),2)}%p",fontsize=9,color="#555"); ax.set(xlabel="가장 좋은 쪽 − 가장 나쁜 쪽, 한 달 평균(%p)",ylabel="횟수(모두 300번)"); ax.set_title("이익 변화를 종목끼리 섞으면 이만한 차이가 나오지 않는다",loc="left"); save(fg,3,"02_무작위로_섞기","2019~2026년. 달마다 이익 변화 값을 종목끼리 무작위로 바꿔 300번 다시 계산. 비용 전."); print("  섞기 최대",r.max())
    a=pd.read_csv(S/"earnings_oos_2016/results/3_월수익.csv",parse_dates=["월"]).set_index("월"); b=pd.read_csv(S/"winner_traits/results_v2/3_최종_월수익.csv",parse_dates=["월"]).set_index("월"); p=(a["전략"]-a["전체"])*100; q=((b.iloc[:,0]-b["대상 전체 동일가중"]).dropna())*100; assert p.index[-1]<q.index[0]; s=pd.concat([p,q]).cumsum(); fg,ax=plt.subplots(figsize=(10,4.7)); ax.plot(s[:p.index[-1]],color=O,lw=2.4,label=f"나중에 대 본 앞 기간 {len(p)}달: 한 달 {f(p.mean(),2)}%p (t 1.0)"); ax.plot(s[p.index[-1]:],color=N,lw=2.4,label=f"원래 시험한 기간 {len(q)}달: 한 달 {f(q.mean(),2)}%p (t 3.3)"); ax.axvline(p.index[-1],color="#666",ls="--",lw=.9); ax.axhline(0,color="#444",lw=.8); ax.set_ylabel("대상 전체보다 더 번 폭의 누적(%p)"); ax.set_title("앞 기간에서는 방향만 같고 약했다",loc="left"); ax.legend(loc="lower right",bbox_to_anchor=(1,.06)); save(fg,3,"03_두기간_누적초과",f"{p.index[0]:%Y-%m}~{q.index[-1]:%Y-%m}, 이익이 가장 늘어난 5분의 1을 3개월 보유, 편도 0.25% 비용 뒤. 두 시험 사이의 두 달(2019-06·07)과 앞 기간에 상장폐지된 회사의 실적은 빠져 있다."); print("  ",p.mean(),q.mean(),pd.concat([p,q]).mean())
def r4():
    X=S/"exec_rl_twap/results"; s=pd.read_csv(X/"검증_평균일정.csv",index_col=0)*100; fg,ax=plt.subplots(figsize=(10,4.8)); i=np.arange(7)
    for j,(v,c,l) in enumerate(((np.array([100/6]*6+[0]),A,"균등하게 나누기"),(s["VWAP40"],N,"과거 평균 거래량대로"),(s["QL_최종"],O,"강화학습"),(s["실제비율"],G,"실제 거래량 비율"))): ax.bar(i+(j-1.5)*.2,v,.19,color=c,label=l)
    ax.set_xticks(i,["9시","10시","11시","12시","13시","14시","마감\n동시호가"]); ax.set_ylabel("하루 주문 가운데 비중(%)"); ax.legend(); ax.set_title("강화학습은 10시에 몰아 팔아 거래량 모양에서 벗어났다",loc="left"); save(fg,4,"01_평균_매도일정","학습에 쓰지 않은 2025-07-01~2026-10-22, 246일 평균. 거래대금 상위 200종목, 주문은 하루 평균 거래량의 5%.")
    d=pd.read_csv(X/"검증_날짜별.csv",index_col=0,parse_dates=True); g=lambda n:pd.read_csv(S/f"report_gaps/results/1_날짜별_{n}_균등.csv",index_col=0,parse_dates=True)["bp"]; fg,ax=plt.subplots(figsize=(10,4.8))
    for v,c,l in ((g("예측"),G,"예측한 거래량대로"),(d["VWAP40"],N,"과거 평균 거래량대로"),(d["QL_최종"],O,"강화학습")): ax.plot(v.cumsum(),color=c,lw=2,label=f"{l}: 하루 평균 {f(v.mean())}bp"); print("  ",l,v.mean())
    ax.set_ylabel("균등하게 나눌 때보다\n비싸게 판 폭의 누적(bp)"); ax.legend(loc="upper left"); ax.set_title("단순한 거래량 비례 일정이 강화학습보다 나았다",loc="left"); save(fg,4,"02_누적_개선","학습에 쓰지 않은 2025-07-01~2026-10-22, 246일. 주문이 가격을 미는 크기는 가정한 값. 1bp = 0.01%.")
    x=pd.read_csv(X/"검증_추가.csv",index_col=0)["값"]; k=pd.read_csv(S/"report_gaps/results/1_일정비교.csv").set_index(["시험","비교"])["bp"]; T=k["기본","예측 − 균등"]; I=k["충격만","예측 − 균등"]; fg,ax=plt.subplots(figsize=(8.4,4.8)); a_=[float(x["분해_충격bp"]),float(x["VWAP40분해_충격bp"])]; b_=[float(x["분해_가격시점bp"]),float(x["VWAP40분해_가격시점bp"])]; p=ax.bar(["강화학습","과거 평균 거래량대로"],a_,color=N,width=.5,label="주문이 가격을 미는 비용을 줄인 몫"); q=ax.bar(["강화학습","과거 평균 거래량대로"],b_,bottom=a_,color=O,width=.5,label="비싼 시간에 더 판 몫"); ax.bar_label(p,fmt="%.1f",label_type="center",color="w"); ax.bar_label(q,fmt="%.1f",label_type="center",color="w"); ax.set_ylim(0,29); ax.set_ylabel("균등하게 나눌 때보다 비싸게 판 폭(bp)"); ax.legend(loc="upper left"); ax.set_title("비용을 줄인 몫은 단순한 일정이 더 컸다",loc="left"); save(fg,4,"03_개선의_원천","학습에 쓰지 않은 2025-07-01~2026-10-22, 종목·날짜 43,787건 평균(날짜 평균과 0.2bp쯤 다름). 충격 크기는 가정한 값.")
def r5():
    e=pd.read_csv(S/"disclosure_sentiment/results/1b_이벤트.csv"); e=e[e["묶음"].str.startswith("종류:")].copy(); e["n"]=e["묶음"].str.replace("종류: ","").str.replace("ㆍ","·"); e=e.sort_values("car21"); e=pd.concat([e.head(8),e.tail(8)]); m={"투자판단관련주요경영사항":"투자판단 관련 주요 경영사항","단일판매·공급계약체결":"판매·공급 계약 체결","전환사채권발행결정":"전환사채 발행 결정","주주명부폐쇄기간또는기준일설정":"주주명부 폐쇄·기준일 설정","기업지배구조보고서공시":"기업지배구조 보고서","현금·현물배당결정":"현금·현물 배당 결정","타인에대한채무보증결정":"다른 회사 채무 보증 결정","주주총회집중일개최사유신고":"주주총회 집중일 개최 신고","정기주주총회결과":"정기 주주총회 결과","대표이사변경":"대표이사 변경","대표이사":"대표이사 관련 공시","조회공시요구":"조회 공시 요구","전환청구권행사":"전환 청구권 행사","증권발행결과":"증권 발행 결과","기타시장안내":"기타 시장 안내"}; e["n"]=e["n"].map(lambda z:m.get(z,z)); y=np.arange(16)+np.r_[np.zeros(8),np.ones(8)*.8]; fg,ax=plt.subplots(figsize=(10,6.6)); v=e["car21"]*100; ax.barh(y,v,.68,color=np.where(v>0,N,R)); 
    for yy,q,t in zip(y,v,e["car21 t"]): ax.text(q+(.05 if q>0 else -.05),yy,f"{f(q)}% (t {f(t)})",va="center",ha="left" if q>0 else "right",fontsize=9)
    ax.set_yticks(y,[f"{a} ({b:,}건)" for a,b in zip(e["n"],e["건수"])],fontsize=9.5); ax.set_xlim(-4.2,2.4); ax.axvline(0,color="#444",lw=.8); ax.axhline(7.9,color="#bbb",ls=":"); ax.set_xlabel("공시 뒤 21거래일 동안 전체 종목 평균보다 더 오른 폭(%)"); ax.set_title("공시 종류별 반응: 가장 나쁜 8가지와 가장 좋은 8가지",loc="left"); save(fg,5,"01_공시종류별_반응","2015~2026, 건수가 많은 30종 가운데 위아래 8종씩. 접수 다음 날의 바로 다음 거래일부터 잼. 비용 전.")
def r6():
    fg,ax=plt.subplots(1,2,figsize=(11,3.9),sharey=True); ref=VAL
    for x,(z,t) in zip(ax,(("T","추세 조건 묶음"),("R","기계학습 순위"))):
        for i,(n,c,l) in enumerate((("orig",A,"거름망 없음"),("A",N,"이익 증가 거름망"))): b=x.bar(np.arange(2)+(i-.5)*.36,ref[z,n],.34,color=c,label=l); x.bar_label(b,fmt="%.2f",fontsize=9.5)
        x.set_xticks(range(2),["새로 본 기간\n(~2017-04)","전에 시험한 기간\n(2017-05~)"]); x.set_title(t,loc="left")
    ax[0].set_ylabel("위험 대비 성과(샤프)"); ax[0].set_ylim(0,max(map(max,ref.values()))*1.25); ax[1].legend(loc="upper right"); save(fg,6,"01_이익거름망_두기간","한국 시가총액 상위 500, 월말 교체, 편도 0.25% 비용 뒤. 추세 조건 묶음은 2003-05부터, 기계학습 순위는 2005-02부터.")
    W=[]
    for d in ("steady_rise","quiet_two_weeks"):
        for m in ("KR","US"): x=pd.read_csv(S/f"{d}/results/1_tests_{m}.csv"); W.append(x[x["시험"]=="통제 뒤 계수"].assign(d=d,m=m))
    W=pd.concat(W)
    for no,d,t in (("02","steady_rise","고른 상승"),("03","quiet_two_weeks","조용한 종목")):
        q=W[W["d"]==d]; L=list(q["신호"].unique()); fg,ax=plt.subplots(1,2,figsize=(11,1.9+.55*len(L)),sharey=True)
        for x,m,tt in zip(ax,("KR","US"),("한국","미국")):
            for j,(z,c,l) in enumerate((("M",N,"한 달 보유"),("W",O,"한 주 보유"))): g=q[(q["m"]==m)&(q["주기"]==z)].set_index("신호").reindex(L)["전체t"]; b=x.barh(np.arange(len(L))+(j-.5)*.36,g,.34,color=c,label=l); x.bar_label(b,[f(v) for v in g],fontsize=8.5,padding=3)
            x.axvline(0,color="#444",lw=.8); [x.axvline(v,color="#bbb",ls=":") for v in (-2,2)]; x.set_title(f"{t} · {tt}",loc="left"); x.set_xlabel("남는 힘(t, 점선은 ±2)"); a0,a1=x.get_xlim(); x.set_xlim(min(a0*1.25,-3),max(a1*1.25,3))
        ax[0].set_yticks(range(len(L)),[NAME[s] for s in L],fontsize=9.5); ax[0].invert_yaxis(); h,l=ax[0].get_legend_handles_labels(); ax[1].legend(h,l,fontsize=9,loc="best"); save(fg,6,f"{no}_{t.replace(' ','')}_통제뒤","2001~2026. 이미 아는 신호들의 영향을 같이 넣은 뒤 이 신호에 남는 힘. 비용 전.")
    E=pd.read_csv(S/"kr_earn_filter/results/3_A.csv"); M=pd.read_csv(S/"kr_mid_band/results/3_A.csv"); T=pd.read_csv(S/"template_vs_momentum/results/3_A_KR.csv"); Q=[]
    def add(n,df,s,vs,a,b):
        z=df[(df["설정"]==s)].set_index("구간"); Q.append({"규칙":n,"연수익 %(전체)":round(z.loc["전체","연수익"]*100,1),"샤프 전체":round(z.loc["전체","샤프"],2),"샤프 2015~":round(z.loc["검증","샤프"],2),"최대 낙폭 %":round(z.loc["전체","낙폭"]*100,1),"평균 종목 수":round(z.loc["전체","종목수"]),"무엇과 비교했나":vs,"더 번 폭 %p(전체)":round(z.loc["전체",a]*100,1),"t 전체":round(z.loc["전체",b],1),"더 번 폭 %p(2015~)":round(z.loc["검증",a]*100,1),"t 2015~":round(z.loc["검증",b],1)})
    add("중형주 신고가 + 거름망",M,"최종","같은 규칙에서 신고가 조건만 뺌","대조초과","대조초과t"); add("추세 조건 묶음 + 이익 조건",E[E["묶음"].str.startswith("추세")],"최종","같은 규칙에서 이익 조건만 뺌","대조초과","대조초과t"); add("추세 조건 묶음 + 저변동 + 100일선",T,"최종(템플릿+저변동+100일선)","같은 수를 12-1 모멘텀·52주 고점 순위 합으로","대조초과","대조초과t")
    for n,d in (("고른 상승","steady_rise"),("조용한 종목","quiet_two_weeks")): add(n,pd.read_csv(S/f"{d}/results/3_final_KR.csv"),"최종","같은 수를 이미 아는 순위로","기존순위대비","기존순위t")
    tab(6,"04_다섯규칙_모음표",pd.DataFrame(Q))
def r7():
    Q=[]; 
    def row(m,n,y): y=y.loc[2016:2025].dropna(); assert len(y)==10; Q.append({"시장":m,"방법":n,"연수익 %":round(((1+y).prod()**.1-1)*100,1),"가장 나쁜 해 %":round(y.min()*100,1),"가장 나쁜 해":int(y.idxmin()),"플러스인 해":f"{int((y>0).sum())}/10"})
    for m,z in (("코스피","kospi"),("미국 SPY","spy")):
        y=pd.read_csv(S/f"ga_rule_search/results/yearly_{z}.csv",index_col=0)
        for c,n in (("GA","유전 알고리즘이 찾은 가격 규칙"),("기준","50일선·200일선 규칙"),("보유","그냥 보유")): row(m,n,y[c])
    for m,z in (("한국 요인","KR"),("미국 요인","US")):
        y=pd.read_csv(S/f"macro_regime/results/3_yearly_{z}.csv",index_col=0)
        for c,n in (("최종","경기 국면으로 바꿔 타기"),("반반+같은 변동성 맞춤","가치·모멘텀 반반(같은 변동성 조절)"),("반반 고정","가치·모멘텀 반반"),("지수","지수 그냥 보유")): row(m,n,y[c])
    tab(7,"01_같은기간_비교표",pd.DataFrame(Q))
NAME={"고른 상승 식(상승일 비율 − 한 달 수익)":"오른 날 비율 - 한 달 수익","상승일 비율만":"오른 날 비율만","고른 상승(가장 큰 하루 상승률이 작음)":"하루에 크게 뛴 적이 적음","12-1 상위 30% 안에서 고르게 오른 정도":"많이 오른 종목 안에서\n고르게 오른 정도","2주 내내 조용함 + 범위 위쪽":"2주 내내 조용함\n+ 값이 범위 위쪽","2주 내내 조용함만":"2주 내내 조용함만","마지막 날 20일 변동성만":"최근 20일 변동성만","조용함의 지속(15일 중 변동성 하위 30%였던 날)":"조용했던 날의 수","조용해진 정도(2주 평균 − 60일 변동성)":"전보다 조용해진 정도"}
VAL={("T","orig"):[.56,.54],("T","A"):[.57,.91],("R","orig"):[1.07,.52],("R","A"):[.52,.09]}   # kr_earn_filter/결과기록.md 의 두 구간 표
if __name__=="__main__":
    for n in sys.argv[1:] or "1234567": globals()["r"+n]()
