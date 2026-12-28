"""Illumination-normalised view: divide by the SMOOTH light field measured on the empty wall (no plate texture enters the picture)."""
import sys;sys.path.insert(0,'../nat')
from yuv import *
x0,y0,w,h=800,640,400,340
z=np.load('bg.npz')
def pl(f):f=f.astype(np.float32);return f[:h],f[h:h+h//4].reshape(h//2,w//2),f[h+h//4:].reshape(h//2,w//2)
def R(f,s):return np.clip(rgb(*pl(f),0,0,w,h,s),1/255,1)
P=R(z['med'],1)**2.2;W=np.zeros((h,w),bool);W[90:300,5:150]=1;W[60:170,150:350]=1
yy,xx=np.mgrid[0:h,0:w]/300.;A=np.stack([np.ones_like(xx),xx,yy,xx*xx,xx*yy,yy*yy],-1);L=[]
for c in range(3):
    m=W.copy()
    for _ in range(4):
        q=np.linalg.lstsq(A[m],np.log(P[...,c][m]),rcond=None)[0];r=np.log(P[...,c])-A@q;m=W&(np.abs(r)<2*np.median(np.abs(r[m])))
    L.append(np.exp(A@q));print('light field ch',c,'wall residual (log) %.3f'%np.std(r[m]))
L=np.stack(L,-1).astype(np.float32)
def norm(f,s,g=.42,wall=1.35):return np.clip((R(f,s)**2.2/cv2.resize(L,(w*s,h*s))/wall),0,1)**g
def grab(a,b,st=1):
    p=subprocess.run(['ffmpeg','-v','quiet','-i','../cut/cam3_0155_01.mkv','-vf',f"select='between(n,{a-1400},{b-1400})*not(mod(n-{a-1400},{st}))',crop={w}:{h}:{x0}:{y0}",'-fps_mode','passthrough','-pix_fmt','yuv420p','-f','rawvideo','-'],capture_output=True).stdout
    return np.frombuffer(p,np.uint8).reshape(-1,h*3//2,w)
if __name__=='__main__':
    ov=[cv2.putText((norm(f,1)[...,::-1]*255).astype(np.uint8).copy(),str(2262+8*i),(5,16),0,.5,(0,0,255),1) for i,f in enumerate(grab(2262,2502,8))]
    ov=ov[:30];cv2.imwrite('over.png',np.vstack([np.hstack(ov[i:i+6]) for i in range(0,len(ov)//6*6,6)]))
    G=grab(2326,2356);fr=[]
    for i,f in enumerate(G):fr.append(np.hstack([(R(f,2)[...,::-1]*255).astype(np.uint8),(norm(f,2)[...,::-1]*255).astype(np.uint8)]))
    for n in(2342,2345,2347):cv2.imwrite(f'norm_{n}_2x.png',fr[n-2326][:,w*2:])
    H,Wd=fr[0].shape[:2];p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{Wd}x{H}','-r','5','-i','-','-r','25','-c:v','libx264','-crf','14','-pix_fmt','yuv420p','-movflags','+faststart','wide_raw_vs_normalised.mp4'],stdin=subprocess.PIPE)
    for f in fr+fr[::-1]:p.stdin.write(f.tobytes())
    p.stdin.close();p.wait();cv2.imwrite('n3.png',np.hstack([fr[k][120:480,w*2+160:w*2+600] for k in(16,19,21)]))
    # joint visible through the brown region? depth of dark line across joint 118,165 -> 109,214
    def depth(f):
        y=f[:h].astype(np.float32);t=np.linspace(.15,.85,30);d=[]
        for o in range(-6,7):
            m=np.float32([[118-9*q+o,165+49*q] for q in t]);d.append(cv2.remap(y,m[:,0:1],m[:,1:2],1).mean())
        d=np.array(d);return (np.r_[d[:3],d[-3:]].mean()-d[4:9].min())/np.r_[d[:3],d[-3:]].mean(),d.round(0).tolist()
    print('joint depth plate',depth(z['med']));[print(n,depth(G[n-2326])) for n in(2342,2345,2347)]
