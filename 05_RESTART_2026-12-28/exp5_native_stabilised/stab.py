"""Head-stabilised slow-motion from original YUV planes. No AI, no denoise, no sharpening. Only: registration, one resampling, tone curve on Y, chroma neutralisation on the white cap."""
from yuv import *
import sys
CFG={'P1':('cam3_0155_01',926,956,948,(1040,790),1400),'P2':('cam3_0155_01',1018,1040,1033,(1030,797),1400),'P3':('cam3_0150_00',534,547,542,(1690,1000),0)}
k=sys.argv[1];seg,a,b,ref,(cx,cy),off=CFG[k];F=load(seg,a,b);R=ref-a
half=45 if k!='P3' else 80;s=10 if k!='P3' else 6;N=2*half*s
lum=[f[0].astype(np.float32) for f in F]
def patch(y,c,r=48):return cv2.getRectSubPix(y,(2*r,2*r),c)
C={R:np.array([cx,cy],float)}
r=26 if k!='P3' else 60
def track(i,j):
    """position in j given i: template search then subpixel ECC (translation)"""
    c=C[i];T=patch(lum[i],tuple(c),r);q=10 if k!='P3' else 24;A=patch(lum[j],tuple(c),r+q);m=cv2.matchTemplate(A,T,cv2.TM_CCOEFF_NORMED);_,v,_,p=cv2.minMaxLoc(m)
    g=c+np.array(p)-q
    try:
        _,W=cv2.findTransformECC(T,patch(lum[j],tuple(g),r),np.eye(2,3,dtype=np.float32),cv2.MOTION_TRANSLATION,(3,60,1e-4));g=g+W[:,2]
    except cv2.error:pass
    C[j]=g;return v
sc={}
for j in range(R+1,len(F)):sc[j]=track(j-1,j)
for j in range(R-1,-1,-1):sc[j]=track(j+1,j)
print(k,'min track score %.2f'%min(sc.values()))
def render(i,mode):
    y,u,v=F[i];c=C[i];M=np.float32([[s,0,N/2-s*c[0]-.0+s/2-.5],[0,s,N/2-s*c[1]+s/2-.5]])
    Mc=np.float32([[2*s,0,N/2-s*c[0]+s-.5-s/2+s/2],[0,2*s,N/2-s*c[1]+s-.5]])
    Y=cv2.warpAffine(y.astype(np.float32),M,(N,N),flags=cv2.INTER_LANCZOS4,borderMode=cv2.BORDER_CONSTANT,borderValue=16)
    U,V=[cv2.warpAffine(p.astype(np.float32)-128,Mc,(N,N),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT) for p in(u,v)]
    if mode:
        U=U-ku*Y;V=V-kv*Y;t=np.clip((Y-lo)/(hi-lo),0,1);Z=255*t**gam;g=(Z+8)/(Y+8);Y=Z;U=U*np.minimum(g,2.2);V=V*np.minimum(g,2.2)
    return np.clip(np.dstack([Y+1.402*V,Y-.344136*U-.714136*V,Y+1.772*U]),0,255)[...,::-1].astype(np.uint8)
ref_y=patch(lum[R],tuple(C[R]),half);hi=np.percentile(ref_y,99.7);lo=np.percentile(ref_y,.5)*.8;gam=.72
yy=lum[R];mx,my=int(C[R][0]),int(C[R][1])
box=np.s_[my-half:my+half,mx-half:mx+half];Yb=yy[box];br=Yb>np.percentile(Yb,75) if k!='P3' else Yb>np.percentile(Yb,90)
up=lambda p:cv2.resize(p.astype(np.float32)-128,(1920,1080))[box]
ku,kv=.9*np.median((up(F[R][1])/yy[box])[br]),.9*np.median((up(F[R][2])/yy[box])[br]);print('neutral',ku,kv,'lo hi',lo,hi)
out=[];fnt=cv2.FONT_HERSHEY_SIMPLEX
for i in range(len(F)):
    A,B=render(i,0),render(i,1);cv2.imwrite(f'{k}_{a+i+off:05d}.png',B);o=np.hstack([A,B]);cv2.putText(o,f'frame {a+i+off}',(10,24),fnt,.7,(255,255,255),2);out.append(o)
p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{2*N}x{N}','-r','5','-i','-','-r','25','-c:v','libx264','-crf','12','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',f'{k}.mp4'],stdin=subprocess.PIPE)
for o in out+out[::-1]:p.stdin.write(o.tobytes())
p.stdin.close();p.wait();n=len(out);idx=np.linspace(0,n-1,12).astype(int)
t=[cv2.resize(out[i][:,N:],(480,480),interpolation=cv2.INTER_AREA) for i in idx]
for q,i in zip(t,idx):cv2.putText(q,str(a+i+off),(8,22),fnt,.7,(0,255,255),2)
cv2.imwrite(f'{k}_sheet.png',np.vstack([np.hstack(t[j:j+4]) for j in(0,4,8)]))
