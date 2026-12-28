"""Wide (context) view. Wall in the clean plate = grey reference -> per-pixel illuminant map. Y detail untouched except smooth gain+tone curve."""
import sys;sys.path.insert(0,'../nat')
from yuv import *
z=np.load('bg.npz');med=z['med'];F=z['F'];w,h=400,340
def pl(f):f=f.astype(np.float32);return f[:h],f[h:h+h//4].reshape(h//2,w//2),f[h+h//4:].reshape(h//2,w//2)
my,mu,mv=pl(med);pr=rgb(my,mu,mv,0,0,w,h,1,interp=cv2.INTER_LINEAR)
# concrete wall region; robust colour of illuminant from wall pixels, smooth brightness gradient fitted on wall
W=np.zeros((h,w),bool);W[95:300,5:120]=1;W[60:150,190:340]=1;L=pr.mean(2);W&=(L>np.percentile(L[W],30))
ill=np.array([np.median(pr[...,c][W]) for c in range(3)]);print('illuminant RGB',ill)
yy,xx=np.mgrid[0:h,0:w]/300.;A=np.stack([np.ones_like(xx),xx,yy],-1);co=np.linalg.lstsq(A[W],np.log(L[W]),rcond=None)[0];grad=np.exp(A@co)
def corr(rgbimg,s,st=.85):
    g=cv2.resize((grad/grad[W].mean()).astype(np.float32),(w*s,h*s));x=rgbimg*((ill.mean()/ill)**st)/g[...,None]**.6
    x=np.clip(x/.62,0,None);x=np.where(x<.8,x,.8+.2*(1-np.exp(-(x-.8)/.2)));return np.clip(x,0,1)**.72
if __name__=='__main__':
    R=[]
    for n in(2339,2342,2345,2347):
        f=corr(np.clip(rgb(*pl(F[n-2326]),0,0,w,h,4),0,1),4);cv2.imwrite(f'wide_{n}.png',(f[...,::-1]*255).astype(np.uint8));R.append(f[60*4:240*4,120*4:300*4])
    cv2.imwrite('wide4.png',(np.vstack([np.hstack(R[:2]),np.hstack(R[2:])])[...,::-1]*255).astype(np.uint8))
