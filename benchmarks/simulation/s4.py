import numpy as np,cv2
from scipy.optimize import least_squares
src=open('s3.py').read().split("lin=lambda")[0];exec(src)
lamp=ray(np.array([[1835.,1005.]]),f,a)[0]@R
def topix(p):return pix(np.atleast_2d(p)@R.T+T,f,a)
def onwall(L,p):d=p-L;return p+d*(-p[...,2:]/d[...,2:])
obs={966:((1049,761),(1008,745)),976:((1067,767),(1022,756)),982:((1078,773),(1034,762)),990:((1083,793),(1043,775)),1031:((1020,747),(985,744))}
H=np.array([o[0] for o in obs.values()],float);Sh=np.array([o[1] for o in obs.values()],float);dh=ray(H,f,a)@R
def res(q,H=dh,S=Sh):
    L=C+lamp*q[0];p=C+H*q[1:,None];return (topix(onwall(L,p))-S).ravel()
def go(H_,S_):
    d=ray(H_,f,a)@R;b=None
    for t in(1.2,2.2,3.2):
        r=least_squares(lambda q:np.r_[res(q,d,S_),(np.diff(q[1:])*0)],[t]+[4.6]*len(H_),bounds=([.4]+[2.5]*len(H_),[6]+[5.3]*len(H_)),loss='soft_l1',f_scale=3)
        if b is None or r.cost<b.cost:b=r
    return b
b=go(H,Sh);g=np.random.default_rng(1);bs=np.array([go(H+g.normal(0,3,H.shape),Sh+g.normal(0,3,Sh.shape)).x for _ in range(60)])
L=C+lamp*b.x[0];P=C+dh*b.x[1:,None]
print('lamp from shadow geometry: %.2f m from lens (5-95%%: %.2f..%.2f), residual %.1f px rms'%(b.x[0],*np.percentile(bs[:,0],[5,95]),np.sqrt((res(b.x)**2).mean())))
print('lamp to wall %.2f, right of lens %.2f, below lens %.2f m'%(abs(L[2]),L[0]-C[0],L[1]-C[1]))
for k,p in zip(obs,P):print(k,'hat top %.2f m from wall'%abs(p[2]))
np.savez('light.npz',L=L,P=P,t=b.x[0],bs=bs)
# joint estimate: wall falloff said 1.64-2.45
for t in(1.7,2.2,2.6):
    r=least_squares(lambda q:res(np.r_[t,q]),[4.6]*5,bounds=(2.5,5.3));print('lamp fixed at',t,'shadow residual %.1f px'%np.sqrt((r.fun**2).mean()),'hat-wall',np.abs((C+dh*r.x[:,None])[:,2]).round(2))
