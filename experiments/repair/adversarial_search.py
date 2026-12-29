"""Adversarial search for violations of Theorems 1 and 2: bursty reads and rejections, hill climbing on the slack."""
import sys,time,numpy as np
sys.path.insert(0,__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','..'))
from anytimestream.analysis import startup,max_flash_time,rate
from anytimestream.repair import Timing,TraceOracle,simulate,playback
from multiprocessing import Pool
class O(TraceOracle):
    def __init__(s,bad,S): super().__init__(bad); s.S=S; s.sl=1e9
    def target(s,toks,v,e):
        t=sys._getframe(1).f_locals['t']; s.sl=min(s.sl,s.S+v-t)   # oldest token = tightest
        return super().target(toks,v,e)
class Flash:
    def __init__(s,rng,F,J,L,N):
        n=(3*N+10)*L; b=np.zeros(n); k=rng.integers(4)
        if J>0:
            if k==0:b[0]=J
            elif k==1:b[int(rng.integers(0,min(n,20*L)))]=J
            elif k==2:np.add.at(b,rng.integers(0,min(n,30*L),6),J*rng.dirichlet(np.ones(6)))
            else:b[:L]+=J/L
        s.a=(np.tile(rng.dirichlet(np.ones(L)*rng.choice([.1,1,100]))*F,n//L)+b).tolist();s.i=0
    def __call__(s,_):
        s.i+=1;return s.a[s.i-1]
def run(p,bad,fs):
    m,v0,v1,F,L,K,W,J=p;N=len(bad)
    S=startup(np.cumsum(bad[1:]),W,F,J,1.,m,v0,v1);o=O(bad,S)
    r=simulate(o,N,1.,S,Timing(m,v0,v1,L,K),Flash(np.random.default_rng(fs),F,J,L,N),W=W,F0=F)
    return o.sl,sum(x!='cert' for x in r.status),playback(r.ready,1.,S)['late'],S
def one(a):
    seed,big,climb=a;rng=np.random.default_rng(seed);u=lambda lo,hi:float(np.exp(rng.uniform(np.log(lo),np.log(hi))))
    N=int(rng.integers(4,120 if not climb else 50))
    m=[u(.005,.5),rng.uniform(.5,1),1.][rng.choice(3,p=[.6,.35,.05])];v0=rng.choice([0,u(.01,6)]);v1=rng.choice([0,u(.001,.4)])
    F=u(.01,30);L=int(rng.choice([1,2,3,7,14]));K=int(rng.choice([1,2,2,3]));W=int(rng.choice([1,2,3,4,6,10,20]));J=float(rng.choice([0,u(.1,30)]))
    q=(v0+v1*(W+1))/L
    if (q+m>W)!=big:return None
    p=(m,v0,v1,F,L,K,W,J);bad=np.zeros(N,bool);k=rng.integers(5)
    if k==0:bad=rng.random(N)<u(.01,.7)
    elif k==1:
        for s in rng.integers(1,N,2):bad[s:s+int(rng.integers(1,12))]=True
    elif k==2:bad[::int(rng.integers(1,W+4))]=True
    elif k==3:bad[-int(rng.integers(1,N)):]=True
    else:bad[W+1::W+1]=True
    bad[0]=False;best=run(p,bad,seed)
    for _ in range(climb):
        b=bad.copy();i=rng.integers(1,N,int(rng.integers(1,3)));b[i]^=True
        c=run(p,b,seed)
        if (-c[1],c[0])<=(-best[1],best[0]):best,bad=c,b
    return seed,best,p,q,N,np.flatnonzero(bad).tolist()
def gate(seed):
    rng=np.random.default_rng(seed);L=int(rng.choice([1,2,7]));N=60;m=float(rng.choice([1.,1-1e-6,.999,.97,.6]));S=float(rng.choice([0,rng.uniform(0,6)]))
    fl=lambda s:float(rng.choice([1e-3,.05,.5,5,500],p=[.4,.3,.2,.09,.01]))
    r=simulate(TraceOracle(rng.random(N)<rng.choice([.05,.5,1])),N,1.,S,Timing(m,rng.uniform(0,3),rng.uniform(0,.3),L,int(rng.integers(1,4))),fl,W="auto" if rng.random()<.3 else int(rng.integers(1,20)),skip_ahead=bool(rng.integers(2)))
    return playback(r.ready,1.,S)['late']>0
if __name__=='__main__':
    with Pool(2) as P:
        for big,climb,T in ((False,0,110),(False,30,130),(True,0,60)):
            t=time.time();rs=[]
            for r in P.imap_unordered(one,((s,big,climb) for s in range(10**6*(1+climb),10**6*(1+climb)+(40000 if not climb else 2500))),20):
                if r:rs.append(r)
            f=[r for r in rs if r[1][1]]
            print('q+m>WP',big,'climb',climb,'configs',len(rs),'sims',len(rs)*(climb+1),'fail',len(f),'stall',sum(r[1][2]>0 for r in rs),'min slack',min(r[1][0] for r in rs),'K1',sum(r[2][5]==1 for r in rs),round(time.time()-t),flush=True)
            for r in sorted(f,key=lambda r:(r[4],len(r[5])))[:3]:print(r,flush=True)
        g=P.map(gate,range(20000),100);print('gate',len(g),'late',sum(g),flush=True)
    rng=np.random.default_rng(0);c=0;ex=[]
    for _ in range(4000):
        rho,m,v0,v1=rng.uniform(.02,.4),rng.uniform(.02,1),rng.uniform(0,.3),rng.uniform(0,.05)
        F=max_flash_time(1.,rho,m,v0,v1)
        if F>0:
            g,W=min((rate(W,F,rho,m,v0,v1),W) for W in range(1,300))
            if g>1.02:ex.append((round(g,3),W,round(F,3),round(rho,3),round(m,3),round(v0,3),round(v1,3)))
    print('closed form over-optimistic',len(ex),max(ex) if ex else None,min(ex,key=lambda e:e[4]) if ex else None)
    print('m=.4,rho=.1',max_flash_time(1.,.1,.4,.1,.01),min((rate(W,max_flash_time(1.,.1,.4,.1,.01),.1,.4,.1,.01),W) for W in range(1,300)))
