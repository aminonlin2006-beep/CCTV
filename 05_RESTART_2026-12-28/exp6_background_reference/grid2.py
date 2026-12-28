"""Wall grid with free per-course horizontal offset (stagger is not exactly half a block) and free course heights."""
import re,cv2,numpy as np
from scipy.optimize import least_squares
exec(open('grid.py').read().split('A=np.float64')[0])
rows=np.array([j[1] for j in J]);base=np.array([np.floor(j[0]) for j in J]);B=np.float64([[a,b] for _,_,a,b,*_ in J]+[[c,d] for *_,c,d in J])
def un(p):
    H=np.append(p[:8],1).reshape(3,3);off=np.append(0,p[8:12]);ln=np.r_[0,1,p[12:15],p[15]]
    return H,off,ln
def pred(p,r,b):
    H,off,ln=un(p);u=b+off[r];q=np.r_[np.c_[u,ln[r],np.ones(len(u))],np.c_[u,ln[r+1],np.ones(len(u))]]@H.T;return q[:,:2]/q[:,2:]
A=np.float64([[u,v] for u,v,*_ in J]+[[u,v+1] for u,v,*_ in J]);H0,_=cv2.findHomography(A,B);p0=np.r_[H0.ravel()[:8],.5,0,.5,0,2,3,4,5]
f=lambda p,k:(pred(p,rows[k],base[k])-B[np.r_[np.where(k)[0],np.where(k)[0]+len(J)]]).ravel()
al=np.ones(len(J),bool);s=least_squares(f,p0,args=(al,),x_scale=np.abs(p0)+1e-3,loss='soft_l1',max_nfev=4000);e=np.hypot(*(pred(s.x,rows,base)-B).T)
print('residual px rms %.2f median %.2f max %.2f; params 16, data %d'%(np.sqrt((e**2).mean()),np.median(e),e.max(),B.size));print('course offsets',s.x[8:12].round(3),'course lines',np.r_[0,1,s.x[12:]].round(3));print('per joint',e.round(1))
