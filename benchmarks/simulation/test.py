from simcam import *
from concurrent.futures import ProcessPoolExecutor
NR,NO=8.5,8.5
def reg(F):
    T=len(F);r=T//2;fb=np.zeros((N,N),np.uint8);fb[prep.facebox(CA)]=255;fb=cv2.dilate(fb,np.ones((9,9)));t=cv2.GaussianBlur(F[r],(0,0),.8);A={r:F[r]}
    for st in(1,-1):
        m=np.eye(2,3,dtype='f');k=r+st
        while 0<=k<T:
            try:c,m=cv2.findTransformECC(t,cv2.GaussianBlur(F[k],(0,0),.8),m.copy(),cv2.MOTION_AFFINE,(3,60,1e-5),fb,3)
            except cv2.error:break
            if c>.95:A[k]=cv2.warpAffine(F[k],m,(N,N),flags=cv2.INTER_LANCZOS4|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REFLECT)
            k+=st
    return np.mean(list(A.values()),0),len(A)
def one(i):
    os.chdir('/home/user/work/prof');y,lm=truth(SUB[i]);F,a,b=shoot(y,100+i,13,NR,NO)
    fy,fx=np.meshgrid(np.fft.fftfreq(N*S)*2*np.pi*S,np.fft.fftfreq(N*S)*2*np.pi*S,indexing='ij')
    Tn=cv2.resize(ff(y*a+b,np.exp(-(fx**2+fy**2)*.45**2/2)),(N,N),interpolation=cv2.INTER_AREA)
    fu,n=reg(F);return Tn,F[6],fu,n
def inv(a,keep,eps=.05):
    h,w=otf(N);t=np.exp(-w*.6**2/2)*(1+2*keep*(1-np.exp(-w*1.6**2/2)));return ff(a,t*h/(h*h+eps))
if __name__=='__main__':
    with ProcessPoolExecutor(4) as ex:R=list(ex.map(one,range(35)))
    Tn,si,fu=[np.array([r[j] for r in R],'f') for j in range(3)];np.savez('twin.npz',Tn=Tn,si=si,fu=fu)
    print('frames registered (median)',np.median([r[3] for r in R]))
    m=np.zeros((N,N),'f');m[prep.facebox(CA)]=1;m=cv2.GaussianBlur(m,(0,0),2);_,w=otf(N);w=np.sqrt(w);ed=2*np.pi/np.array([24,16,11,8,6,4.5,3.5,2.7])
    def bc(x):
        o=[]
        for lo,hi in zip(ed[:-1],ed[1:]):
            H=((w>=lo)&(w<hi)).astype('f');p=[(ff(q,H)[m>.5],ff(t,H)[m>.5]) for q,t in zip(x,Tn)];o.append([np.corrcoef(*z)[0,1] for z in p])
        return np.array(o)
    print('detail period px  ',['%.0f-%.1f'%(2*np.pi/hi,2*np.pi/lo) for lo,hi in zip(ed[:-1],ed[1:])])
    for n,x in(('single',si),('fused',fu)):print('%-8s correlation'%n,np.median(bc(x),1).round(2))
    # optimal radial (Wiener) filter learned on other subjects
    bins=np.linspace(0,np.pi,24);ix=np.clip(np.digitize(w,bins)-1,0,22);wn=m
    FT=lambda q:np.fft.fft2((q-(q*m).sum()/m.sum())*wn)
    X=np.array([FT(q) for q in fu]);Z=np.array([FT(q) for q in Tn]);c=np.array([[np.real(np.conj(x)*z)[ix==k].sum() for k in range(23)] for x,z in zip(X,Z)]);p=np.array([[(np.abs(x)**2)[ix==k].sum() for k in range(23)] for x in X])
    cen=(bins[1:]+bins[:-1])/2;fil=lambda idx:np.interp(w,cen,c[idx].sum(0)/p[idx].sum(0))
    al=np.arange(35);wi=np.array([ff(fu[i],fil(al[al%5!=i%5])) for i in al])
    rm=lambda x:np.array([np.sqrt((((q-t)-((q-t)*m).sum()/m.sum())**2)[m>.5].mean()) for q,t in zip(x,Tn)])
    base=rm(si)
    for n,x in(('single raw',si),('fused',fu),('old inverse keep .6',np.array([inv(q,.6) for q in fu])),('old inverse keep 0',np.array([inv(q,0) for q in fu])),('WIENER from twin (cross-validated)',wi)):
        e=rm(x);print('%-36s error %.2f gray, better than raw in %d/35'%(n,np.median(e),(e<base).sum()))
    np.savez('wiener.npz',cen=cen,H=c.sum(0)/p.sum(0));print('filter gain by period',dict(zip((2*np.pi/cen[1:]).round(1),(c.sum(0)/p.sum(0))[1:].round(2))))
