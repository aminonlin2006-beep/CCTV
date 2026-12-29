# do face models add TRUE detail on simulated CAM3 profiles? then same recipe on the film
import sys;MN=sys.argv[1]
from simcam import *
import torch;torch.set_num_threads(2)
from cctv_pipeline.models import Restorer,face_input
r=Restorer(MN,dict(threads=2,device='cpu',half=False,batch=1,tile=256),codeformer_w=.8)
W=np.load('wiener.npz');t=np.load('twin.npz');_,w=otf(N);w=np.sqrt(w);H=np.minimum(np.interp(w,W['cen'],W['H'])/W['H'][:2].max(),1)
g=lambda a,s:cv2.GaussianBlur(np.asarray(a,'f'),(0,0),s);U=lambda a:cv2.resize(a,(N*S,N*S),interpolation=cv2.INTER_CUBIC)
def run(x,pts):   # x: NxNx3 0..1 -> model and film-constrained model, high resolution
    img,_,_=face_input(x,pts);p=(np.float32(pts)+.5)*S-.5;M,_=cv2.estimateAffinePartial2D(p,np.float32([[192.98,239.95],[318.90,240.19],[256.63,314.02],[201.26,371.41],[313.09,371.15]]),method=cv2.LMEDS)
    o=cv2.warpAffine(np.asarray(r([img])[0],'f'),M,(N*S,N*S),flags=cv2.INTER_AREA|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_CONSTANT,borderValue=(-1,)*3)
    b=U(x);o=np.where(o<0,b,o);return b,o,np.clip(o+g(b,1.0*S)-g(o,1.0*S),0,1)
res=[]
for i in range(0,35,3):
    os.chdir('/home/user/work/prof');y,lm=truth(SUB[i]);os.chdir(cwd);k=np.polyfit(cv2.resize(y,(N,N),interpolation=cv2.INTER_AREA).ravel(),t['Tn'][i].ravel(),1);T=np.polyval(k,y)
    x=ff(t['fu'][i],H);lo,hi=np.percentile(x,[1,99.5]);n=lambda a:(a-lo)/(hi-lo)*.8+.1
    L=lm/S-.0;b,o,c=run(np.repeat(np.clip(n(x),0,1)[...,None],3,2).astype('f'),L);z=n(T)
    e,nn=(L[:2].mean(0)*S).astype(int),(L[2]*S).astype(int);mm=(L[3:].mean(0)*S).astype(int)
    R=dict(eye=np.s_[e[1]-24:e[1]+24,e[0]-32:e[0]+28],nose=np.s_[nn[1]-28:nn[1]+24,nn[0]-36:nn[0]+12],mouth=np.s_[mm[1]-24:mm[1]+24,mm[0]-24:mm[0]+32])
    d=lambda a:g(a,.6*S)-g(a,2.5*S) # features of about 2-8 film pixels
    res.append([[np.corrcoef(d(q)[s].ravel(),d(z)[s].ravel())[0,1] for s in R.values()]+[np.sqrt(np.mean([((g(q,2)[s]-g(z,2)[s])**2).mean() for s in R.values()]))*255] for q in(b.mean(-1).astype('f'),o.mean(-1).astype('f'),c.mean(-1).astype('f'))])
q=np.array(res);print(MN,'n',len(q))
for j,nm in enumerate(('no model','model free','model + film constraint')):print('  %-24s detail corr eye %.2f nose %.2f mouth %.2f | error %.1f'%(nm,*np.median(q[:,j],0)),'| better than no model %d/%d'%((q[:,j,3]<q[:,0,3]).sum(),len(q)))
# film, frame window 01:56:37
sys.argv=['x'];import io,contextlib
ns={}
with contextlib.redirect_stdout(io.StringIO()):exec(open('final.py').read().split('# display')[0],ns)
F=ns['B0']['B'][1];hat=np.median(F[95:108,115:135].reshape(-1,3),0);gn=(hat/hat.mean())**-.8
x=ns['lin'](F*gn)*1.9;x=np.clip(x/(1+x*.45),0,1)**(1/2.2)
x0,y0=967,742;x=x[y0-680:y0-680+N,x0-900:x0-900+N].astype('f')
P=np.float32([[1040,803],[1044,804],[1048,813],[1040,823],[1041,824]])-[x0,y0]
b,o,c=run(x,P);np.savez(f'g_{MN}.npz',b=b,o=o,c=c)
