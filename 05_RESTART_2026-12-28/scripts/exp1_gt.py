import sys,os;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import mdl as M,numpy as np,cv2,json,subprocess,time,os
from common import *; from skimage import data
os.makedirs('gt',exist_ok=True)
A=data.astronaut().astype(np.float32)/255
S=3;g=A[0:240,104:344]                       # GT crop 240x240, FFHQ-like framing
rng=np.random.default_rng(0);res={}
def seq(qp):
    big=cv2.copyMakeBorder(A,0,0,64,64,cv2.BORDER_REFLECT);fr=[]
    for i in range(9):
        dx,dy=(0,0) if i==4 else rng.uniform(-3,3,2)
        W=cv2.warpAffine(big,np.float32([[1,0,dx],[0,1,dy]]),(big.shape[1],big.shape[0]),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
        W=G(W,1.2);W=W[0:480,64+8:64+8+480];L=cv2.resize(W,(160,160),interpolation=cv2.INTER_AREA)
        fr.append(np.clip(L+rng.normal(0,2/255,L.shape),0,1))
    raw=(np.array(fr)[...,::-1]*255).round().astype(np.uint8)
    p=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','160x160','-r','25','-i','-','-c:v','libx265','-pix_fmt','yuv420p','-x265-params',f'qp={qp}:bframes=0:keyint=50:ref=1:log-level=none',f'gt/q{qp}.mkv']
    subprocess.run(p,input=raw.tobytes(),check=True)
    b=subprocess.run(['ffmpeg','-v','error','-i',f'gt/q{qp}.mkv','-f','rawvideo','-pix_fmt','rgb24','-'],capture_output=True).stdout
    return np.frombuffer(b,np.uint8).reshape(-1,160,160,3).astype(np.float32)/255
# GT window x offset: LR col = (104-8)/3=32
regs={'eyes':(75,125,85,175),'nose_mouth':(115,175,95,170),'face':(40,190,70,185)}
def score(o):
    o=rs(o,(240,240));y,t=Y(o),Y(g);d={}
    hb=lambda z:z-G(z,S*.6)                  # band mostly above LR Nyquist
    for n,(a,b,c,e) in regs.items():
        p,q=y[a:b,c:e],t[a:b,c:e];h,k=hb(y)[a:b,c:e],hb(t)[a:b,c:e]
        d[n]=dict(psnr=round(float(-10*np.log10(((p-q)**2).mean())),2),ssim=round(float(SS(p,q,data_range=1)),3),hf_ncc=round(ncc(h,k),3),hf_energy=round(float(h.std()/k.std()),2))
    return d
for qp in (int(sys.argv[1]),):
    F=[f[0:80,32:112] for f in seq(qp)];r=F[4];out={}
    out['bicubic']=rs(r,(240,240));out['gauss0.7_control']=rs(G(r,.7),(240,240))
    n=cv2.fastNlMeansDenoisingColored((r[...,::-1]*255).astype(np.uint8),None,4,5,7,15)[...,::-1].astype(np.float32)/255;out['NLM']=rs(n,(240,240))
    fu=fuse(F,4);out['fusion9']=fu;f1=rs(fu,(80,80))
    for d in (M.NONGEN,M.GAN):
        for k,m in d.items(): out[k]=m(r)
    out['fusion9+SwinIR_psnr']=M.NONGEN['SwinIR_psnr_x4'](f1)
    x=rs(r,(512,512))
    for k,m in M.FACE.items(): out[k]=m(x)
    for k,o in out.items(): res[k]=score(o);cv2.imwrite(f'gt/q{qp}_{k}.png',(rs(o,(240,240))[...,::-1]*255).astype(np.uint8))
    json.dump(res,open(f'gt/q{qp}.json','w'),indent=1)
    print('QP',qp);[print(f"{k:22s}",' | '.join(f"{n} {v['psnr']:5.2f} {v['ssim']:.3f} hf{v['hf_ncc']:+.3f} e{v['hf_energy']:.2f}" for n,v in s.items())) for k,s in res.items()]
cv2.imwrite('gt/GT.png',(g[...,::-1]*255).astype(np.uint8))
