"""Digital twin of the CAM3 chain: optics+ISP response (measured) -> noise -> denoise -> H.265 -> decode."""
import os,sys;os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np,cv2,subprocess
cwd=os.getcwd();os.chdir('/home/user/work/prof');sys.path.insert(0,'.')
import prep
from common import *
SUB=prep.SUB;CA=prep.COND['A'];cv2.setNumThreads(1)
CAM=prep.cam(CA)
GT_=[]
S1,GN,S2=.72,5.,1.18;S,N=CA['S'],CA['c']
def otf(n,s=1.,full=True):
    fy,fx=np.meshgrid(np.fft.fftfreq(n)*2*np.pi*s,np.fft.fftfreq(n)*2*np.pi*s,indexing='ij');w=fx**2+fy**2
    return ((1+GN)*np.exp(-w*S1**2/2)-GN*np.exp(-w*(S1**2+S2**2)/2)),w
def ff(a,H):return np.real(np.fft.ifft2(np.fft.fft2(a)*H)).astype('f')
HI,_=otf(N*S,S)
def codec(fr,qp):
    raw=np.clip(fr,0,255).round().astype(np.uint8);T=len(raw);yuv=b''.join(f.tobytes()+bytes([128])*(N*N//2) for f in raw)
    p=subprocess.run(['ffmpeg','-v','error','-f','rawvideo','-pix_fmt','yuv420p','-s',f'{N}x{N}','-r','25','-i','-','-c:v','libx265','-threads','1','-x265-params',f'qp={qp}:ipratio=1:bframes=0:keyint=50:ref=1:pools=none:frame-threads=1:log-level=none','-f','matroska','-'],input=yuv,capture_output=True,check=True).stdout
    q=subprocess.run(['ffmpeg','-v','error','-threads','1','-i','-','-f','rawvideo','-pix_fmt','gray','-'],input=p,capture_output=True,check=True).stdout
    return np.frombuffer(q,np.uint8).reshape(T,N,N).astype('f')
def truth(r):
    g,lm=prep.gt(r,CA);y=Y(g)*255;return y.astype('f'),lm
def shoot(y,seed,T=13,nr=6.,noise=5.,qp=30,isp=True):
    """y: high-resolution truth (0-255). contrast matched to the film face, then T moving frames"""
    rng=np.random.default_rng(seed);mu,sd,_=CAM*[255,255,1]
    lo=cv2.resize(ff(y,HI) if isp else y,(N,N),interpolation=cv2.INTER_AREA)[prep.facebox(CA)];a=sd/lo.std();b=mu-a*y.mean()
    v=rng.normal(0,.35,2);w=rng.normal(0,.25);fr=[]
    for i in range(T):
        t=i-T//2;d=v*t*S+(rng.normal(0,.1*S,2) if t else 0);M=cv2.getRotationMatrix2D((N*S/2,N*S/2),w*t,1.);M[:,2]+=d
        q=cv2.warpAffine(y,M,(N*S,N*S),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)*a+b
        # shot-like noise enters before the ISP sharpening, so it is boosted too
        n=rng.normal(0,noise,(N,N)).astype('f')*np.sqrt(np.clip(cv2.resize(q,(N,N),interpolation=cv2.INTER_AREA),5,255)/90)
        s=cv2.resize(ff(q,HI),(N,N),interpolation=cv2.INTER_AREA)+n
        u=np.clip(s,0,255).round().astype(np.uint8);fr.append(cv2.fastNlMeansDenoising(u,None,nr,3,9) if nr>0 else u)
    return codec(np.array(fr,'f'),qp),a,b
os.chdir(cwd)
