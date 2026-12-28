import cv2,numpy as np
from skimage.metrics import structural_similarity as SS
Y=lambda x:x@np.array([.299,.587,.114],np.float32)
def rs(x,s,i=cv2.INTER_CUBIC):
    if s[0]<x.shape[1]: i=cv2.INTER_AREA
    return np.clip(cv2.resize(x,s,interpolation=i),0,1)
G=lambda x,s:cv2.GaussianBlur(x,(0,0),s)
def ncc(a,b,m=None):
    if m is not None:a,b=a[m],b[m]
    a=a-a.mean();b=b-b.mean();return float((a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum()+1e-12))
def dis(ref,mov):
    """flow f with ref(x)=mov(x+f); computed on 3x upsampled uint8 luma"""
    d=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM);d.setFinestScale(0)
    return d.calc((ref*255).astype(np.uint8),(mov*255).astype(np.uint8),None)
def warp(x,f):
    h,w=f.shape[:2];g=np.mgrid[0:h,0:w].astype(np.float32)
    return cv2.remap(x,g[1]+f[...,0],g[0]+f[...,1],cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
def fuse(frames,k,s=3,leave=False):
    """DIS-aligned robust weighted mean at s x"""
    U=[rs(f,(f.shape[1]*s,f.shape[0]*s)) for f in frames];r=U[k];A=np.zeros_like(r);B=np.zeros(r.shape[:2]+(1,),np.float32)
    for i,u in enumerate(U):
        if i==k:
            if leave: continue
            w=np.ones_like(B);v=u
        else:
            fl=dis(Y(r),Y(u));v=warp(u,fl);w=np.exp(-(G(np.abs(Y(v)-Y(r)),1.5)/(9/255))**2)[...,None]
        A+=v*w;B+=w
    return np.clip(A/np.maximum(B,1e-6),0,1).astype(np.float32)
