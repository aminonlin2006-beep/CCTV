import numpy as np,cv2,pickle
from scipy.optimize import least_squares
I,PA=pickle.load(open('pa.pkl','rb'))  # made by match_poses.py
# wide lens: r = f*theta*(1+a*theta^2)
s=least_squares(lambda z:z[0]*1000*np.radians([23.15,43.45,51.8])*(1+z[1]*np.radians([23.15,43.45,51.8])**2)-[540,960,np.hypot(960,540)],[1.3,-.1]);SH=(s.x[0]*1000,s.x[1]);print('sheet 3.6: f=%.0f a=%.3f resid px'%SH,s.fun.round(1))
s=least_squares(lambda z:z[0]*1000*np.radians([28.25,53,63.1])*(1+z[1]*np.radians([28.25,53,63.1])**2)-[540,960,np.hypot(960,540)],[1.,-.1]);S28=(s.x[0]*1000,s.x[1]);print('sheet 2.8: f=%.0f a=%.3f resid px'%S28,s.fun.round(1))
def ray(p,f,a):
    d=(np.asarray(p,float)-[960,540]);r=np.linalg.norm(d,axis=1);t=r/f
    for _ in range(15):t=t-(f*t*(1+a*t*t)-r)/(f*(1+3*a*t*t))
    s=np.sin(t)/np.maximum(r,1e-9);return np.c_[d*s[:,None],np.cos(t)]
def pix(c,f,a):
    n=np.linalg.norm(c[:,:2],axis=1);t=np.arctan2(n,c[:,2]);return c[:,:2]*(f*t*(1+a*t*t)/np.maximum(n,1e-9))[:,None]+[960,540]
def wahba(a,b):
    U,_,V=np.linalg.svd(b.T@a);return U@np.diag([1,1,np.linalg.det(U@V)])@V
use=[('down','m36'),('down','m38'),('m36','m38'),('m36','u52'),('m36','u0'),('m36','up'),('m37','m38'),('m37','u52')]
def solve(D,fx=None):
    R0=[cv2.Rodrigues(wahba(ray(A,*SH),ray(B,*SH)))[0].ravel() for A,B in D]
    def e(z):
        f,a=fx or(z[0]*1000,z[1])
        return np.concatenate([((pix(ray(A,f,a)@cv2.Rodrigues(z[2+3*i:5+3*i])[0].T,f,a)-B)/np.sqrt(len(A)/40)).ravel() for i,(A,B) in enumerate(D)])
    return least_squares(e,np.r_[SH[0]/1000,SH[1],np.concatenate(R0)],loss='soft_l1',f_scale=2.,max_nfev=40)
if __name__=='__main__':
    g=np.random.default_rng(0);D=[]
    for p in use:
        A,B=PA[p];i=g.permutation(len(A))[:120];D.append((A[i],B[i]))
    for nm,fx in(('free',None),('sheet3.6',SH),('sheet2.8',S28)):
        t=solve(D,fx);z=t.x;f,a=fx or(z[0]*1000,z[1])
        print(nm,'f=%.0f a=%.3f cost %.0f'%(f,a,t.cost),[round(float(np.median(np.linalg.norm(pix(ray(A,f,a)@cv2.Rodrigues(z[2+3*i:5+3*i])[0].T,f,a)-B,axis=1))),1) for i,(A,B) in enumerate(D)])
        if fx is None:fr=(f,a,z)
    Z=np.array([solve([(A[j],B[j]) for A,B in D for j in[g.integers(0,len(A),len(A))]]).x[:2] for _ in range(12)]);print('bootstrap f',(Z[:,0]*1000).min().round(),(Z[:,0]*1000).max().round(),'a',Z[:,1].min().round(3),Z[:,1].max().round(3))
    f,a,z=fr;R1=cv2.Rodrigues(z[2:5])[0];R2=cv2.Rodrigues(z[17:20])[0]
    print('down->up angle',np.degrees(np.arccos((np.trace(R2@R1)-1)/2)).round(1))
    def warp(im,R):
        y,x=np.mgrid[0:1080,0:1920].astype(float);r=ray(np.c_[x.ravel(),y.ravel()],f,a)@R;q=pix(r,f,a);q[r[:,2]<.4]=-9
        return cv2.remap(im,q[:,0].reshape(1080,1920).astype('f'),q[:,1].reshape(1080,1920).astype('f'),cv2.INTER_LINEAR)
    cv2.imwrite('bridge.png',cv2.resize(np.vstack([np.hstack([I['up'],warp(I['m36'],R2)]),np.hstack([I['m36'],warp(I['down'],R1)])]),None,fx=.45,fy=.45,interpolation=3))
    np.savez('selfcal.npz',f=f,a=a,mid_to_up=R2,down_to_mid=R1)
    # wall distance with these lenses
    fs,as_=f,a
    exec(open('cal.py').read().split("def proj")[0])
    for nm,(f,a) in(('self',(fs,as_)),('sheet3.6',SH),('sheet2.8',S28)):
        n=ray(Q,f,a);n=n[:,:2]/n[:,2:]
        def e(q):
            X=np.c_[P[:,0]-2,(P[:,1]-3)*q[0],np.zeros(len(P))]@cv2.Rodrigues(q[1:4])[0].T+q[4:7];d=(X[:,:2]/X[:,2:]-n)*f;return np.r_[d[:,0],d[:,1]/2]
        t=least_squares(e,[.5,0,0,.2,-1,1,11.],loss='soft_l1');d=abs(cv2.Rodrigues(t.x[1:4])[0][:,2]@t.x[4:7]);print(nm,'aspect %.3f rms %.1f px, wall %.2f blocks = %.2f m if 40cm'%(t.x[0],np.sqrt((e(t.x)**2).mean()),d,.4*d))
