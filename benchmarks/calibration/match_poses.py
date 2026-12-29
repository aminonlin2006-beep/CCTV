import cv2,subprocess,numpy as np,itertools,pickle
from scipy.optimize import least_squares
def fr(f,t):
    b=subprocess.run(['ffmpeg','-v','error','-ss',str(t),'-i','../cut/'+f,'-map','0:v:0','-frames:v','1','-f','rawvideo','-pix_fmt','bgr24','-'],capture_output=True).stdout
    return np.frombuffer(b,np.uint8).reshape(1080,1920,3).copy()
N={'down':('cam3_0150_00.mkv',10),'down2':('cam3_0150_00.mkv',20),'m34':('cam3_0150_00.mkv',34),'m35':('cam3_0150_00.mkv',35),'m36':('cam3_0150_00.mkv',36),'m37':('cam3_0150_00.mkv',37),'m38':('cam3_0150_00.mkv',38),'u52':('cam3_0150_00.mkv',52),'u0':('cam3_0150_01.mkv',20),'up':('cam3_0155_01.mkv',2)}
I={k:fr(*v) for k,v in N.items()}
cv2.imwrite('mid.png',np.hstack([cv2.resize(I[k],(480,270)) for k in('m34','m35','m36','m37','m38')]))
C=cv2.createCLAHE(3,(12,8));S=cv2.SIFT_create(9000,contrastThreshold=.02)
m=np.full((1080,1920),255,np.uint8);m[:90,1500:]=0;m[980:,:420]=0
F={k:S.detectAndCompute(C.apply(cv2.cvtColor(v,6)),m) for k,v in I.items()}
F={k:(cv2.KeyPoint_convert(a),b/(np.linalg.norm(b,1,1,True)+1e-9)) for k,(a,b) in F.items()};F={k:(a,np.sqrt(b).astype('f')) for k,(a,b) in F.items()}
def und(p,f,k):
    d=(np.asarray(p,float)-[960,540])/f;u=d.copy()
    for _ in range(25):u=d/(1+k*(u**2).sum(1,keepdims=True))
    return u
ray=lambda p,f,k:(lambda h:h/np.linalg.norm(h,axis=1,keepdims=True))(np.c_[und(p,f,k),np.ones(len(p))])
def wahba(a,b):
    U,_,V=np.linalg.svd(b.T@a);return U@np.diag([1,1,np.linalg.det(U@V)])@V
def ransac(a,b,th):
    g=np.random.default_rng(0);best=None
    for _ in range(3000):
        i=g.choice(len(a),2,replace=False);R=wahba(a[i],b[i]);e=np.linalg.norm(a@R.T-b,axis=1);n=(e<th)
        if best is None or n.sum()>best.sum():best=n
    for _ in range(5):R=wahba(a[best],b[best]);best=np.linalg.norm(a@R.T-b,axis=1)<th
    return R,best
f,k=1290,-.21;PA={}
for x,y in itertools.combinations(N,2):
    if {x,y}<={'down','down2'}:continue
    M=[a for a,b in cv2.BFMatcher().knnMatch(F[x][1],F[y][1],k=2) if a.distance<.8*b.distance]
    if len(M)<8:continue
    A=F[x][0][[a.queryIdx for a in M]];B=F[y][0][[a.trainIdx for a in M]]
    R,i=ransac(ray(A,f,k),ray(B,f,k),20/f);ang=np.degrees(np.arccos(np.clip((np.trace(R)-1)/2,-1,1)))
    if i.sum()>=15:PA[x,y]=(A[i],B[i]);print(x,y,len(M),i.sum(),'angle %.1f'%ang)
pickle.dump((I,PA),open('pa.pkl','wb'))
