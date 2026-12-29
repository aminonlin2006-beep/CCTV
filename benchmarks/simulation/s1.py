# stage 1: align every empty frame, measure flicker, rebuild the empty scene
import cv2,numpy as np,subprocess,sys
s,sel,out=sys.argv[1:4];W,H=1920,1080;cv2.setNumThreads(1)
p=subprocess.Popen(['ffmpeg','-v','error','-threads','2','-i',f'/home/user/work/cut/{s}.mkv','-map','0:v:0','-vf',f"select='{sel}'",'-fps_mode','passthrough','-f','rawvideo','-pix_fmt','yuv420p','-'],stdout=subprocess.PIPE)
T=[(520,600),(700,640),(560,860),(900,700),(1180,860),(1300,900),(600,400),(1100,560),(1500,650),(200,760)]
ref=None;S=[];n=0;acc=None;L=[]
win=cv2.createHanningWindow((128,128),cv2.CV_32F);keep=[]
while True:
    b=p.stdout.read(W*H*3//2)
    if len(b)<W*H*3//2:break
    f=np.frombuffer(b,np.uint8);y=f[:W*H].reshape(H,W).astype('f')
    if ref is None:ref=y
    sh=[]
    for (x0,y0) in T:
        d,r=cv2.phaseCorrelate(ref[y0:y0+128,x0:x0+128],y[y0:y0+128,x0:x0+128],win);sh.append((*d,r))
    S.append(sh);L.append([y[700:830,530:860].mean(),*[y[k:k+20,560:860].mean() for k in range(660,860,40)]]);keep.append(f.copy());n+=1
S=np.array(S);L=np.array(L);m=np.median(S[...,:2],1)
print(s,'frames',n,'| camera shift px: median|dx,dy|',np.abs(m).mean(0).round(3),'max',np.abs(m).max(0).round(3),'| spread between 10 patches',np.std(S[...,:2],1).mean().round(3))
print('   wall level: mean %.2f, frame-to-frame sd %.3f, slow drift %.2f'%(L[:,0].mean(),np.diff(L[:,0]).std()/2**.5,np.ptp(np.convolve(L[:,0],np.ones(20)/20,'valid'))))
A=np.array(keep);med=np.median(A[:,:W*H],0).reshape(H,W);mu=np.zeros((H,W));k=0
sd=np.zeros((H,W))
for a in range(0,H,60):
    q=A[:,a*W:(a+60)*W].astype('f');M=med[a:a+60].ravel();ok=np.abs(q-M)<12;mu[a:a+60]=((q*ok).sum(0)/np.maximum(ok.sum(0),1)).reshape(60,W);sd[a:a+60]=np.sqrt((((q-M)*ok)**2).sum(0)/np.maximum(ok.sum(0),1)).reshape(60,W)
C=np.median(A[:,W*H:],0).reshape(2,H//2,W//2);np.savez(out,Y=mu.astype('f'),sd=sd.astype('f'),C=C.astype('f'),S=S,L=L,n=n)
