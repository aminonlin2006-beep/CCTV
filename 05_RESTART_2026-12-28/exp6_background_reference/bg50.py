import sys;sys.path.insert(0,'../nat')
from yuv import *
x0,y0,w,h=1400,760,520,320
def st(a,b,s):
    p=subprocess.run(['ffmpeg','-v','quiet','-i','../cut/cam3_0150_00.mkv','-vf',f"select='between(n,{a},{b})*not(mod(n,{s}))',crop={w}:{h}:{x0}:{y0}",'-fps_mode','passthrough','-pix_fmt','yuv420p','-f','rawvideo','-'],capture_output=True).stdout
    return np.frombuffer(p,np.uint8).reshape(-1,h*3//2,w)
P=st(0,410,5);med=np.median(P,0).astype(np.float32);F=st(534,547,1)
pl=lambda f:(f[:h].astype(np.float32),f[h:h+h//4].reshape(h//2,w//2).astype(np.float32),f[h+h//4:].reshape(h//2,w//2).astype(np.float32))
print('plate frames',len(P));r=[np.clip(rgb(*pl(med),0,0,w,h,2),0,1)**.75]
for n in(537,541,543):r.append(np.clip(rgb(*pl(F[n-534]),0,0,w,h,2),0,1)**.75)
for i,n in enumerate((537,541,543)):cv2.imwrite(f'close_{n}_2x.png',(r[i+1][...,::-1]*255).astype(np.uint8))
cv2.imwrite('close.png',(np.vstack([np.hstack(r[:2]),np.hstack(r[2:])])[...,::-1]*255).astype(np.uint8))
