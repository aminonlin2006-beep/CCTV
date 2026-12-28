"""Shadow test: a shadow keeps the background texture (frame = k*plate per channel); a solid body replaces it."""
import sys;sys.path.insert(0,'../nat')
from yuv import *
z=np.load('bg.npz');F=z['F'];w,h=400,340
def pl(f):f=f.astype(np.float32);return f[:h],f[h:h+h//4].reshape(h//2,w//2),f[h+h//4:].reshape(h//2,w//2)
lin=lambda f:np.clip(rgb(*pl(f),0,0,w,h,1,interp=cv2.INTER_LINEAR),1/255,1)**2.2
P=lin(z['med']);S=[]
for n in(2342,2345,2347):
    f=lin(F[n-2326]);r=np.clip(f/P,0,2)
    R=r[165:235,95:135].reshape(-1,3);k=np.median(R,0);d=np.linalg.norm(np.log(r+.02)-np.log(k+.02),axis=2)
    # texture kept? local correlation of log luma, frame vs plate
    a=np.log(f.mean(2));b=np.log(P.mean(2));g=lambda x:cv2.GaussianBlur(x,(0,0),4);c=(g(a*b)-g(a)*g(b))/np.sqrt((g(a*a)-g(a)**2)*(g(b*b)-g(b)**2)+1e-6)
    print(n,'transmission RGB in brown region',k.round(3),'spread',np.percentile(R,[25,75],axis=0).round(3).tolist(),'texture corr brown %.2f jacket %.2f wall %.2f'%(np.median(c[165:235,95:135]),np.median(c[200:240,165:215]),np.median(c[100:180,20:60])))
    v=lambda x:cv2.resize(np.clip(x,0,1).astype(np.float32),None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
    S.append(np.hstack([v(f**.4),v((r/1.2)**.5),cv2.cvtColor(v(c),cv2.COLOR_GRAY2BGR),cv2.cvtColor(v(np.exp(-d)),cv2.COLOR_GRAY2BGR)]))
cv2.imwrite('shadow.png',(np.clip(np.vstack(S[::2]),0,1)[...,::-1]*255).astype(np.uint8))
