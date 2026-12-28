"""Build calibrated test set. Conditions match CAM3: A=01:56 profile (~50 px face), B=01:50 close-up (~95 px face)."""
import sys;sys.path.insert(0,'/home/user/CCTV/05_RESTART_2026-12-28/scripts')
import json,cv2,numpy as np,subprocess,os
from common import *
KEEP=[1,2,4,6,7,10,14,18,22,25,32,34,35,39,40,41,43,44,47,51,52,54,55,57,59,60,62,64,66,67,69,70,73,77,78]
P=json.load(open('prof.json'));SUB=[P[i] for i in KEEP]
# n=LR crop, L=LR face height, S=GT scale, c=LR codec canvas
COND={'A':dict(L=50,S=4,n=88,c=128,qp=30,ref=[('c55_f%05d'%f,np.s_[122:162,145:170]) for f in(2347,2350,2352)]),
      'B':dict(L=95,S=3,n=160,c=208,qp=32,ref=[('c50_f%05d'%f,np.s_[230:295,270:328]) for f in(541,542,543)])}
def gt(r,c):
    im=cv2.imread(f"img/{r['id']}.jpg");x,y,w,h=r['box'];k=c['L']*c['S']/h;N=c['c']*c['S'];cx,cy=x+w/2,y+h*.47
    if k<1: im=cv2.GaussianBlur(im,(0,0),max(.01,.45*(1/k-1)+.01))
    s=-1 if r['dir']<0 else 1
    M=np.float32([[s*k,0,N/2-s*k*cx],[0,k,N/2-k*cy]])
    g=cv2.warpAffine(im,M,(N,N),flags=cv2.INTER_LINEAR if k<1 else cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)[...,::-1].astype(np.float32)/255
    lm=np.array(r['lm'])@np.diag([s*k,k])+M[:,2];return g,lm
hf=lambda y:y-G(y,1.)
def stat(y,sl):return y[sl].mean(),y[sl].std(),hf(y)[sl].std()/y[sl].std()
def facebox(c):
    L,m=c['L'],c['c']//2;return np.s_[int(m-.35*L):int(m+.45*L),int(m-.25*L):int(m+.3*L)]
def cam(c):return np.median([stat(Y(cv2.imread(f'../raw/{f}.png')[...,::-1].astype(np.float32)/255),s) for f,s in c['ref']],0)
def degrade(g,c,sig,seed,T=9):
    """contrast-match -> shift -> blur -> area down -> noise -> x265 CQP -> decode -> undo contrast. returns T LR crops"""
    rng=np.random.default_rng(seed);S,n,N=c['S'],c['n'],c['c'];mu,sd,_=cam(c)
    y=Y(cv2.resize(g,(N,N),interpolation=cv2.INTER_AREA))[facebox(c)];a=sd/y.std();b=mu-a*y.mean();fr=[]
    for i in range(T):
        d=(0,0) if i==T//2 else rng.uniform(-S,S,2)
        W=cv2.warpAffine(g,np.float32([[1,0,d[0]],[0,1,d[1]]]),(N*S,N*S),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
        W=cv2.resize(G(W,sig*S) if sig>0 else W,(N,N),interpolation=cv2.INTER_AREA);fr.append(np.clip(W*a+b+rng.normal(0,1.5/255,W.shape),0,1))
    raw=(np.array(fr)*255).round().astype(np.uint8).tobytes()
    p=subprocess.run(['ffmpeg','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{N}x{N}','-r','25','-i','-','-c:v','libx265','-threads','1','-pix_fmt','yuv420p','-x265-params',f"qp={c['qp']}:ipratio=1:bframes=0:keyint=50:ref=1:pools=1:frame-threads=1:log-level=none",'-f','matroska','-'],input=raw,capture_output=True,check=True).stdout
    q=subprocess.run(['ffmpeg','-v','error','-threads','1','-i','-','-f','rawvideo','-pix_fmt','rgb24','-'],input=p,capture_output=True).stdout
    F=np.frombuffer(q,np.uint8).reshape(T,N,N,3).astype(np.float32)/255;raw4=F[T//2]
    o=(N-n)//2;return [np.clip((f-b)/a,0,1)[o:o+n,o:o+n].astype(np.float32) for f in F],raw4
if __name__=='__main__':
    from multiprocessing.pool import ThreadPool
    cal={}
    for k,c in COND.items():
        t=cam(c);print(k,'CAM3 mean %.1f std %.1f hf %.3f'%(t[0]*255,t[1]*255,t[2]));GT=[gt(r,c)[0] for r in SUB[::2]];best=None
        for sig in (.3,.5,.7,.9,1.2,1.5,1.9,2.4):
            with ThreadPool(4) as tp:h=tp.map(lambda ig:stat(Y(degrade(ig[1],c,sig,ig[0],5)[1]),facebox(c))[2],list(enumerate(GT)))
            m=float(np.median(h));print('  sigma',sig,'hf %.3f'%m)
            if best is None or abs(m-t[2])<best[0]:best=(abs(m-t[2]),sig)
        cal[k]=best[1]
    json.dump(cal,open('cal.json','w'));print(cal)
