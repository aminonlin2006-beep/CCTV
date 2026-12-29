import cv2,subprocess,glob,numpy as np,os,sys
def fr(f,t):
    b=subprocess.run(['ffmpeg','-v','error','-ss',str(t),'-i',f,'-map','0:v:0','-frames:v','1','-f','rawvideo','-pix_fmt','gray','-'],capture_output=True).stdout
    return np.frombuffer(b,np.uint8).reshape(1080,1920) if len(b)==1920*1080 else None
m=np.full((1080,1920),255,np.uint8);m[:90,1500:]=0;m[980:,:420]=0
C=cv2.createCLAHE(3,(12,8));S=cv2.SIFT_create(5000)
fe=lambda g:S.detectAndCompute(C.apply(g),m)
rk,rd=fe(fr('../cut/cam3_0155_01.mkv',2))
f0=1290;K=np.array([[f0,0,960],[0,f0,540],[0,0,1.]])
for f in sorted(glob.glob('../cut/*.mkv')):
    for t in(1,18,36,52):
        g=fr(f,t)
        if g is None:continue
        k,d=fe(g)
        if d is None or len(k)<20:print(os.path.basename(f),t,'few features, mean',g.mean().round());continue
        mm=[a for a,b in cv2.BFMatcher().knnMatch(d,rd,k=2) if a.distance<.75*b.distance]
        A=np.float32([k[a.queryIdx].pt for a in mm]);B=np.float32([rk[a.trainIdx].pt for a in mm])
        if len(mm)<12:print(os.path.basename(f),t,'matches',len(mm),'mean',g.mean().round());continue
        H,i=cv2.findHomography(A,B,cv2.RANSAC,3);i=i.ravel()>0;dd=np.linalg.norm(A-B,axis=1)
        print(os.path.basename(f),t,'matches',len(mm),'inl',i.sum(),'median shift %.2f px, static(<1.5px) %.0f%%'%(np.median(dd[i]),100*(dd<1.5).mean()),'mean',g.mean().round())
