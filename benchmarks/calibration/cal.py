"""Focal length from the block wall. Joint end points read by eye on the empty scene, then the x position is refined to the dark joint."""
import cv2,numpy as np
from scipy.optimize import least_squares
im=cv2.imread('empty_scene.png');g=cv2.GaussianBlur(im,(0,0),1).astype(float).sum(2)
J={1:[(0,305,130,288,228),(1,495,178,478,272),(2,686,218,670,308),(3,877,250,861,338),(4,1055,288,1040,358),(5,1218,325,1210,385)],
2:[(-.5,190,233,175,320),(.5,380,278,368,362),(1.5,574,315,560,403),(3.5,948,385,938,455),(4.5,1122,412,1108,495),(5.5,1288,435,1272,512)],
3:[(0,272,365,258,457),(1,466,405,450,495),(2,655,447,641,527),(3,842,478,828,565),(4,1022,503,1008,572)],
4:[(-.5,153,450,143,538),(.5,340,497,329,580),(1.5,535,532,523,613),(2.5,722,565,709,650),(3.5,902,595,888,677)],
5:[(0,217,585,205,668),(1,408,618,397,704),(2,594,660,582,737),(3,778,680,766,767)],
6:[(-.5,112,663,103,750),(1.5,488,740,478,810),(2.5,670,767,662,843)]}
P=[];Q=[]
for c,L in J.items():
    for i,x0,y0,x1,y1 in L:
        a=np.array([x0,y0])/1.8+[450,540];b=np.array([x1,y1])/1.8+[450,540]
        pts=[]
        for t in np.linspace(.2,.8,9):
            p=a+t*(b-a);y=int(round(p[1]));xs=np.arange(int(p[0])-5,int(p[0])+7);v=g[y,xs];k=v.argmin();pts.append((xs[k],y))
        pts=np.array(pts,float);m=np.polyfit(pts[:,1],pts[:,0],1);r=pts[:,0]-np.polyval(m,pts[:,1]);ok=abs(r)<1.5
        if ok.sum()>=5:m=np.polyfit(pts[ok,1],pts[ok,0],1)
        for v,y in((c-1,a[1]),(c,b[1])):P.append((i,v));Q.append((np.polyval(m,y),y))
P=np.array(P,float);Q=np.array(Q);print(len(P),'nodes')
def proj(q,f,P):
    k,asp=q[0],q[1];X=np.c_[P[:,0]-2,(P[:,1]-3)*asp,np.zeros(len(P))]
    C=X@cv2.Rodrigues(q[2:5])[0].T+q[5:8];x=C[:,:2]/C[:,2:];r2=(x**2).sum(1,keepdims=True);return f*x*(1+k*r2)+[960,540]
def fit(f,P,Q,q0,kf=None,af=None):
    def e(q):
        q=q.copy()
        if kf is not None:q[0]=kf
        if af is not None:q[1]=af
        d=proj(q,f,P)-Q;return np.r_[d[:,0],d[:,1]/2]
    s=least_squares(e,q0,loss='soft_l1',f_scale=1.);return s.x,np.sqrt((e(s.x)**2).mean()),2*s.cost
q0=np.array([-.1,.5,0,0,.2,-1.,1.,8.])
print('free distortion, free block shape / distortion free, block 40x20 / FOV check')
for f in(650,777,850,935,1000,1085,1150,1213,1300,1500):
    a=fit(f,P,Q,q0);b=fit(f,P,Q,q0,af=.5);print(f,'free %.2f px k=%.2f asp=%.3f'%(a[1],a[0][0],a[0][1]),'| 0.5: %.2f px k=%.2f dist %.2f blocks'%(b[1],b[0][0],np.linalg.norm(b[0][5:8])))
def joint(P,Q,af):
    def e(z):
        q=z[:-1].copy()
        if af:q[1]=af
        d=proj(q,z[-1]*1000,P)-Q;return np.r_[d[:,0],d[:,1]/2]
    return least_squares(e,np.r_[q0,1.05],loss='soft_l1',x_scale=1.).x
rng=np.random.default_rng(0)
for af in(None,.5):
    B=[]
    for _ in range(60):
        i=rng.integers(0,len(P)//2,len(P)//2);i=np.r_[2*i,2*i+1];z=joint(P[i],Q[i],af);B.append((z[-1]*1000,z[0],z[1]))
    z=joint(P,Q,af);print(af,'f=%.0f k=%.2f asp=%.3f'%(z[-1]*1000,z[0],z[1]),'f 95%%: %s k %s'%(np.percentile([b[0] for b in B],[2.5,50,97.5]).round(),np.percentile([b[1] for b in B],[2.5,97.5]).round(2)))
