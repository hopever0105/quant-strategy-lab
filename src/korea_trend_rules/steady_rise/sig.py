"""S-012 고른 상승: 한 달 수익은 낮은데 날마다 고르게 플러스"""
from lab import *
FREQ="M"; PRIMARY="고른 상승 식(상승일 비율 − 한 달 수익)"
def scores(m,n=15,k=20):
    C,R=m["C"],m["R"]; sg=np.sign(R); up_=sg.rolling(n,min_periods=n).mean(); r=C/C.shift(k)-1; a=xr(m,up_); p=C.shift(21)/C.shift(252)-1
    disc=np.sign(p)*((R<0).rolling(231,min_periods=150).mean()-(R>0).rolling(231,min_periods=150).mean()).shift(21)   # 정보 불연속성: 음수일수록 고르게 오름(2014 'frog in the pan')
    big=R.rolling(k,min_periods=k).max()
    return {PRIMARY:a-xr(m,r),"상승일 비율만":up_,"고른 상승(가장 큰 하루 상승률이 작음)":(r-big).where(r>0),"12-1 상위 30% 안에서 고르게 오른 정도":(-disc).where(xr(m,p)>=.7)}
def events(m,n=15,k=20):
    C,R=m["C"],m["R"]; u=(R>0).rolling(n,min_periods=n).mean(); r=C/C.shift(k)-1; ma=sma(C,20); e=(u>=.6)&(r<.05)&(r>0)&(C>sma(C,200))
    return {"200일선 위 + 상승일 60% 이상 + 한 달 0~5%":(e&~e.shift(1,fill_value=False),C<ma,60)}
PARAMS={"10일·20일":dict(n=10,k=20),"20일·20일":dict(n=20,k=20),"40일·40일":dict(n=40,k=40),"60일·60일":dict(n=60,k=60)}
