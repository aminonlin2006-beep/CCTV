import subprocess,numpy as np,cv2
def load(seg,a,b,W=1920,H=1080):
    p=subprocess.run(['ffmpeg','-v','quiet','-i',f'../cut/{seg}.mkv','-vf',f"select='between(n,{a},{b})'",'-fps_mode','passthrough','-pix_fmt','yuv420p','-f','rawvideo','-'],capture_output=True).stdout
    F=np.frombuffer(p,np.uint8).reshape(-1,H*3//2,W);o=[]
    for f in F:
        y=f[:H];u=f[H:H+H//4].reshape(H//2,W//2);v=f[H+H//4:].reshape(H//2,W//2);o.append((y,u,v))
    return o
def rgb(y,u,v,x,Y0,w,h,s=1,full=True,interp=cv2.INTER_LANCZOS4,kr=.299,kb=.114):
    """crop planes, upsample luma & chroma separately straight to s x, then one matrix, no 8-bit intermediate"""
    x&=~1;Y0&=~1
    y=cv2.resize(y[Y0:Y0+h,x:x+w].astype(np.float32),(w*s,h*s),interpolation=interp)
    c=[cv2.resize(p[Y0//2:(Y0+h)//2,x//2:(x+w)//2].astype(np.float32)-128,(w*s,h*s),interpolation=cv2.INTER_CUBIC) for p in(u,v)]
    if not full:y=(y-16)*255/219;c=[q*255/224 for q in c]
    kg=1-kr-kb;R=y+2*(1-kr)*c[1];B=y+2*(1-kb)*c[0];Gc=(y-kr*R-kb*B)/kg;return np.dstack([R,Gc,B])/255
