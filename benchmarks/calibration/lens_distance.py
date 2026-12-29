exec(open('cal.py').read().split("q0=np.array")[0])
from scipy.optimize import brentq,least_squares as ls
A={'3.6':(103.6,86.9,46.3),'2.8':(126.2,106,56.5)}
for n,a in A.items():
    t=np.tan(np.radians(np.array(a)/2));r=np.array([np.hypot(960,540),960,540])
    s=ls(lambda z:(z[0]*1000*t*(1+z[1]*t**2)-r)/r,[1.2,-.2]).x;f=s[0]*1000
    s2=ls(lambda z:(z[0]*1000*t[1:]*(1+z[1]*t[1:]**2)-r[1:])/r[1:],[1.2,-.2]).x
    for lab,ff,k in(('all3',f,s[1]),('HV',s2[0]*1000,s2[1])):
        for af in(None,.5):
            q=np.array([k,.5,0,0,.2,-1.,1.,11.]);z,e,_=fit(ff,P,Q,q,kf=k,af=af);z[0]=k
            if af:z[1]=af
            Rm=cv2.Rodrigues(z[2:5])[0];perp=abs(Rm[:,2]@z[5:8])
            print(n,lab,'f=%.0f k=%.2f'%(ff,k),'asp',round(z[1],3),'rms %.2f'%e,'perp %.2f blocks = %.2f m if 40 cm'%(perp,perp*.4))
