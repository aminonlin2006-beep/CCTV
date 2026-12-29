import cv2,numpy as np,sys,os
from scipy.optimize import least_squares
sys.path.insert(0,'../calibration_work');os.chdir('../calibration_work')
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from sc2 import ray,pix,SH
    exec(open('cal.py').read().split("def proj")[0])
os.chdir('.');f,a=SH
# phone joints: (index, x_top,y_top,x_bot,y_bot) in the pw.png crop
W={1:[(2,133,262,125,425),(3,474,316,467,412),(4,778,376,770,535),(5,1059,428,1055,570),(6,1322,515,1318,610)],
2:[(3.5,628,543,617,697),(4.5,922,585,916,722),(5.5,1195,620,1191,745)],
3:[(2,132,672,122,828),(3,473,712,466,872),(4,783,740,778,850)],
4:[(2.5,283,885,276,1046),(3.5,605,922,601,1078)],
5:[(2,65,1085,56,1240),(3,415,1097,407,1262),(4,731,1122,729,1275)],
6:[(2.5,240,1282,230,1440),(3.5,571,1292,565,1455)]}
gp,pp=[],[]
for c,L in W.items():
    for i,x0,y0,x1,y1 in L:
        gp+=[(i,c-1),(i,c)];pp+=[(x0/2.6+340,y0/2.6+730),(x1/2.6+340,y1/2.6+730)]
gp=np.float64(gp);pp=np.float64(pp)
n=ray(Q,f,a);n=n[:,:2]/n[:,2:]
Hp,_=cv2.findHomography(gp,pp,cv2.LMEDS);Hf,_=cv2.findHomography(P,n*1000,cv2.LMEDS)
e=lambda H,s,d:np.linalg.norm(cv2.perspectiveTransform(s[None],H)[0]-d,axis=1)
print('grid->phone median err %.1f px; grid->film %.1f px'%(np.median(e(Hp,gp,pp)),np.median(e(Hf,P,n*1000))*1.37))
im=cv2.imread('phone_wall.jpg').astype(np.float32);film=np.mean([cv2.imread('empty_scene.png').astype(np.float32)],axis=0)
x0,y0,x1,y1=480,590,1230,960
yy,xx=np.mgrid[y0:y1,x0:x1].astype(float);r=ray(np.c_[xx.ravel(),yy.ravel()],f,a);u=(r[:,:2]/r[:,2:]*1000)
G=np.linalg.inv(Hf)
def render(d,sc=1):
    H=Hp@(np.eye(3)+np.r_[d,0].reshape(3,3)*[[1,1,1],[1,1,1],[.01,.01,0]])@G
    q=cv2.perspectiveTransform(u[None],H)[0].reshape(*xx.shape,2).astype('f');return cv2.remap(im,q[...,0],q[...,1],cv2.INTER_CUBIC,borderValue=(0,0,0)),q
F=film[y0:y1,x0:x1]
def hp(z):
    g=np.log(z.mean(2)+8);g=g-cv2.GaussianBlur(g,(0,0),14);return cv2.GaussianBlur(g,(0,0),1.5)
fh=hp(F);R,q=render(np.zeros(8))
mask=np.zeros(xx.shape,np.uint8)
poly=np.array([[560,625],[760,640],[1000,700],[1190,745],[1150,805],[990,860],[960,900],[600,930],[540,900]])-[x0,y0];cv2.fillPoly(mask,[poly],1)
for c,rr in(((897,752),48),):cv2.circle(mask,(c[0]-x0,c[1]-y0),rr,0,-1)
cv2.line(mask,(930-x0,760-y0),(1130-x0,865-y0),0,26);ok=(mask>0)&(q[...,0]>380)&(q[...,0]<900)
print('NCC start %.3f'%np.corrcoef(fh[ok],hp(R)[ok])[0,1])
s=1.0
def res(d):return -np.corrcoef(fh[ok],hp(render(d)[0])[ok])[0,1]
from scipy.optimize import minimize
d=np.zeros(8);best=0
for st in(.03,.01):
    o=minimize(res,d,method='Powell',bounds=[(v-st,v+st) if i not in(2,5) else (v-st*12,v+st*12) for i,v in enumerate(d)],options=dict(maxiter=3,xtol=1e-3,ftol=1e-4));d=o.x;print('NCC %.3f'%-o.fun)
R,_=render(d);np.savez('reg.npz',R=R,F=F,ok=ok,d=d)
fx=np.clip(cv2.GaussianBlur(F,(0,0),.01)*1.7,0,255) if 0 else np.clip(F*1.5,0,255)
cv2.imwrite('reg.png',cv2.resize(np.vstack([fx,np.clip(R*1.2,0,255)]),None,fx=2,fy=2,interpolation=3))
