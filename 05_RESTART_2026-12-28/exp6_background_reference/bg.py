"""Clean plate from person-free frames of the SAME view, then: what changed = person. Works on original Y/U/V planes."""
import sys;sys.path.insert(0,'../nat')
from yuv import *
x0,y0,w,h=800,640,400,340
def stack(seg,a,b,st):
    p=subprocess.run(['ffmpeg','-v','quiet','-i',f'../cut/{seg}.mkv','-vf',f"select='between(n,{a},{b})*not(mod(n,{st}))',crop={w}:{h}:{x0}:{y0}",'-fps_mode','passthrough','-pix_fmt','yuv420p','-f','rawvideo','-'],capture_output=True).stdout
    return np.frombuffer(p,np.uint8).reshape(-1,h*3//2,w).astype(np.float32)
sp=lambda S:(S[...,:h,:],S[...,h:h+h//4,:].reshape(*S.shape[:-2],h//2,w//2),S[...,h+h//4:,:].reshape(*S.shape[:-2],h//2,w//2))
P=np.concatenate([stack('cam3_0155_00',0,1399,7),stack('cam3_0155_01',0,860,7)])
Q=stack('cam3_0155_01',1200,1349,7);print('plate frames',len(P),len(Q))
med=np.median(P,0);sd=1.4826*np.median(np.abs(P-med),0)
print('camera shift plate vs after',cv2.phaseCorrelate(med[:h],np.median(Q,0)[:h]),'temporal sd median Y',np.median(sd[:h]))
F=stack('cam3_0155_01',926,956,1);np.savez_compressed('bg.npz',med=med,sd=sd,F=F.astype(np.uint8))
my,mu,mv=sp(med);out=[]
vis=lambda y,u,v:np.clip(rgb(y,u,v,0,0,w,h,2),0,1)[...,::-1]
for i in(13,16,19,21):
    y,u,v=sp(F[i]);up=lambda c:cv2.resize(c,(w,h),interpolation=cv2.INTER_LINEAR)
    # illumination-invariant change: luma ratio + chroma change, in noise units
    d=np.sqrt(((y-my)/np.maximum(3,2*sp(sd)[0]))**2+2*(up(u-mu)/2.5)**2+2*(up(v-mv)/2.5)**2);d=cv2.GaussianBlur(d,(0,0),.8)
    m=(d>5).astype(np.uint8);m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3)));n,l,s,_=cv2.connectedComponentsWithStats(m);k=1+np.argmax(s[1:,4]);m=(l==k).astype(np.uint8)
    M=cv2.resize(m.astype(np.float32),(w*2,h*2),interpolation=cv2.INTER_LINEAR)[...,None]
    g=vis(y,u,v);out.append(np.vstack([g**.75,(g*M+.92*(1-M))**.75,np.repeat(np.clip(cv2.resize(d,(w*2,h*2))/40,0,1)[...,None],3,2)]))
cv2.imwrite('plate.png',(vis(my,mu,mv)**.75*255).astype(np.uint8));cv2.imwrite('cut.png',(np.hstack(out)*255).astype(np.uint8))
