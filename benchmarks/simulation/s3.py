# two light sources from the shadow itself, then lamp position from wall falloff
import numpy as np,cv2,sys,os,io,contextlib
from scipy.optimize import least_squares
sys.path.insert(0,'/home/user/work/calib');cwd=os.getcwd();os.chdir('/home/user/work/calib')
with contextlib.redirect_stdout(io.StringIO()):from sc2 import ray,pix
os.chdir(cwd);G=np.load('geo.npz');R,T,C,f,a=[G[k] for k in('R','T','C','f','a')];f,a=float(f),float(a)
e=np.load('e1.npz');Y=e['Y'];up=lambda p:cv2.resize(p,(1920,1080),interpolation=1)-128
def rgb(Y,u,v):return np.stack([Y+1.402*v,Y-.344136*u-.714136*v,Y+1.772*u],-1)
W=rgb(Y,up(e['C'][0]),up(e['C'][1]))
z=np.load('/home/user/work/ref/plate.npz')
lin=lambda x,g=2.2:(np.clip(x,1,255)/255)**g
def shadow(k,poly):   # frame k, polygon (full-frame px) well inside the cast shadow on bare wall
    i=k-900;F=rgb(z['v'][i],*z['vc'][i]);B=W[680:980,900:1240];m=np.zeros(B.shape[:2],np.uint8);cv2.fillPoly(m,[np.int32(np.array(poly)-[900,680])],1);m=m>0
    return np.median(F[m],0),np.median(B[m],0)
S={982:[(1022,775),(1040,768),(1050,785),(1040,800),(1020,798)],976:[(1012,775),(1032,768),(1045,782),(1036,798),(1010,795)],970:[(1000,775),(1016,768),(1030,782),(1030,798),(1000,795)]}
for g in(1.8,2.2,2.4):
    r=[lin(s,g)/lin(b,g) for s,b in(shadow(k,p) for k,p in S.items())];r=np.array(r);print('gamma %.1f light left in the shadow (R,G,B):'%g,r.mean(0).round(3),'sd',r.std(0).round(3))
s,b=shadow(982,S[982]);print('982 shadow rgb',s.round(),'wall rgb',b.round())
# lamp position: image ray through bulb centre; wall light falloff
lamp=ray(np.array([[1835.,1005.]]),f,a)[0]@R   # direction in wall frame
if (lamp[2]*(-C[2]))<0:print('ray sign check',lamp)
ys,xs=np.mgrid[600:960:8,480:1240:8];p=np.c_[xs.ravel(),ys.ravel()].astype(float)
m=np.zeros((1080,1920),np.uint8);cv2.fillPoly(m,[np.array([[560,625],[1000,715],[1200,765],[1130,840],[985,850],[950,960],[560,940]])],1);cv2.circle(m,(900,752),50,0,-1);cv2.line(m,(930,760),(1140,865),0,30)
med=cv2.medianBlur(np.clip(W,0,255).astype('u1'),9);ok=m[ys.ravel(),xs.ravel()]>0;p=p[ok]
d=ray(p,f,a)@R;w=C+d*(-C[2]/d[:,2])[:,None]   # wall points, z=0
for g in(1.8,2.2,2.4):
  for c,nm in((2,'blue'),(1,'green')):
    v=lin(med[p[:,1].astype(int),p[:,0].astype(int),c].astype(float),g)
    def mod(q):
        L=C+lamp*q[1];r=L-w;n=np.linalg.norm(r,axis=1);E=q[0]*np.abs(r[:,2])/n**3
        rc=C-w;nc=np.linalg.norm(rc,axis=1);return E+q[2]*np.abs(rc[:,2])/nc**3*25
    best=None
    for t0 in(1.5,2.5,3.5,4.5):
        t=least_squares(lambda q:(mod(q)-v)/v.mean(),[v.mean()*9,t0,v.mean()*.1],loss='soft_l1',f_scale=.05,bounds=([0,.3,0],[99,8,1]))
        if best is None or t.cost<best.cost:best=t
    L=C+lamp*best.x[1];print('gamma %.1f %s: lamp %.2f m from lens; to wall %.2f m; camera-LED share %.2f; fit error %.1f%%'%(g,nm,best.x[1],abs(L[2]),(best.x[2]*25*np.abs(C[2])/np.linalg.norm(C-w.mean(0))**3)/v.mean(),100*np.median(np.abs(mod(best.x)-v))/v.mean()))
prof=[lin(med[p[:,1].astype(int),p[:,0].astype(int),2].astype(float))[(w[:,0]>x)&(w[:,0]<=x+.4)].mean().round(3) for x in np.arange(w[:,0].min(),w[:,0].max()-.3,.4)]
print('blue wall light along x (every 0.4 m):',prof,'lamp dir',lamp.round(2))
