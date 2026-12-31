import cv2, numpy as np, json, os, time
import onnxruntime as ort
ROOT='results/phase5_face_lab'
CLIP='CLIPS/cam3_01-56-32_to_41_orig_hevc_audio.mp4'
CLIP1='CLIPS/cam3_01-50-19_to_24_orig_hevc_audio.mp4'
ROI=(850,620,350,300); ROI1=(1350,760,450,320)
def frames(path, lo, hi):
    cap=cv2.VideoCapture(path); out={}; i=0
    while True:
        ok,f=cap.read()
        if not ok: break
        if lo<=i<=hi: out[i]=f
        i+=1
        if i>hi: break
    cap.release(); return out
def crop(f,roi):
    x,y,w,h=roi; return f[y:y+h,x:x+w].copy()
def classical(im):
    den=cv2.fastNlMeansDenoisingColored(im,None,4,4,7,21)
    lab=cv2.cvtColor(den,cv2.COLOR_BGR2LAB); l,a,b=cv2.split(lab)
    l=cv2.createCLAHE(clipLimit=1.6).apply(l)
    out=cv2.cvtColor(cv2.merge([l,a,b]),cv2.COLOR_LAB2BGR)
    # mild wiener
    h,w=out.shape[:2]; k=15; ax=np.arange(k)-k//2; xx,yy=np.meshgrid(ax,ax)
    psf=np.exp(-(xx**2+yy**2)/(2*0.85**2)); psf/=psf.sum()
    canvas=np.zeros((h,w),np.float32); canvas[:k,:k]=psf; canvas=np.roll(canvas,(-k//2,-k//2),axis=(0,1))
    H=np.fft.fft2(canvas); G=np.conj(H)/(np.abs(H)**2+0.01)
    ch=[np.clip(np.real(np.fft.ifft2(np.fft.fft2(c.astype(np.float32))*G)),0,255) for c in cv2.split(out)]
    return cv2.merge(ch).astype(np.uint8)
def ecc_fusion(anchor, stack):
    gray_a=cv2.cvtColor(anchor,cv2.COLOR_BGR2GRAY)
    aligned=[anchor.astype(np.float32)]; used=1; rejected=[]
    for idx,im in stack:
        warp=np.eye(2,3,dtype=np.float32)
        try:
            crit=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,50,1e-6)
            _,warp=cv2.findTransformECC(gray_a,cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),warp,cv2.MOTION_TRANSLATION,crit)
            if abs(warp[0,2])>8 or abs(warp[1,2])>8: raise ValueError('shift')
            aligned.append(cv2.warpAffine(im,warp,(im.shape[1],im.shape[0])).astype(np.float32)); used+=1
        except Exception as e:
            rejected.append([idx,str(e)[:60]])
    fused=np.median(np.array(aligned),axis=0).astype(np.uint8)
    return fused,used,rejected
def gfpgan(im):
    sess=ort.InferenceSession('/home/hatch/workspace/tools/cctv-models/gfpgan_1.4.onnx',providers=['CPUExecutionProvider'])
    inp=sess.get_inputs()[0].name
    x=cv2.resize(im,(512,512)); rgb=cv2.cvtColor(x,cv2.COLOR_BGR2RGB).astype(np.float32)/127.5-1
    out=sess.run(None,{inp:rgb.transpose(2,0,1)[None]})[0][0]
    res=np.clip((out.transpose(1,2,0)+1)*127.5,0,255).astype(np.uint8)
    return cv2.resize(cv2.cvtColor(res,cv2.COLOR_RGB2BGR),(im.shape[1],im.shape[0]))
def span(im):
    sess=ort.InferenceSession('/home/hatch/workspace/tools/cctv-models/span_nomosuni_256.onnx',providers=['CPUExecutionProvider'])
    inp=sess.get_inputs()[0].name
    x=cv2.resize(im,(256,256)); rgb=cv2.cvtColor(x,cv2.COLOR_BGR2RGB).astype(np.float32)/255
    out=sess.run(None,{inp:rgb.transpose(2,0,1)[None]})[0][0]
    res=np.clip(out.transpose(1,2,0)*255,0,255).astype(np.uint8)
    return cv2.resize(cv2.cvtColor(res,cv2.COLOR_RGB2BGR),(im.shape[1],im.shape[0]))
def psnr(a,b):
    mse=np.mean((a.astype(np.float32)-b.astype(np.float32))**2)
    return round(float(10*np.log10(255**2/mse)),2) if mse else 99.0
targets={'A_f100':(CLIP,100,ROI,(92,108)),'B_f185':(CLIP,185,ROI,(165,192)),'C_f200':(CLIP,200,ROI,(188,212)),'REF_f115':(CLIP1,115,ROI1,(100,122))}
manifest={'targets':{},'env':{'cpu':4,'ram_gb':7.8,'gpu':None},'not_run':['CodeFormer','RestoreFormer++','GPEN','VQFR','BasicVSR++','RVRT','RealBasicVSR','RAFT','HAT','DiffBIR/diffusion','BM3D']}
rows=[]
for name,(path,idx,roi,(lo,hi)) in targets.items():
    t0=time.time(); fs=frames(path,lo,hi); anchor=crop(fs[idx],roi)
    cv2.imwrite(f'{ROOT}/01_FRAME_SELECTION/{name}_source_SOURCE-OBSERVED.png',anchor)
    clas=classical(anchor); cv2.imwrite(f'{ROOT}/02_CLASSICAL/{name}_classical_PROCESSING-RECOVERED.png',clas)
    stack=[(i,crop(fs[i],roi)) for i in sorted(fs) if i!=idx]
    fused,used,rejected=ecc_fusion(clas,[(i,classical(im)) for i,im in stack])
    cv2.imwrite(f'{ROOT}/03_MULTIFRAME/{name}_ecc_median_PROCESSING-RECOVERED.png',fused)
    gf=gfpgan(fused); cv2.imwrite(f'{ROOT}/04_FACE_RESTORATION/{name}_gfpgan_MODEL-ESTIMATED.png',gf)
    blend=cv2.addWeighted(fused,0.7,gf,0.3,0); cv2.imwrite(f'{ROOT}/04_FACE_RESTORATION/{name}_gfpgan_blend30_MODEL-ESTIMATED.png',blend)
    sr=span(fused); cv2.imwrite(f'{ROOT}/05_SUPER_RESOLUTION/{name}_span_MODEL-ESTIMATED.png',sr)
    manifest['targets'][name]={'frame':idx,'window':[lo,hi],'used':used,'rejected':rejected,
      'psnr_classical_vs_source':psnr(clas,anchor),'psnr_ecc_vs_classical':psnr(fused,clas),
      'psnr_gfpgan_vs_ecc':psnr(gf,fused),'psnr_span_vs_ecc':psnr(sr,fused),'seconds':round(time.time()-t0,1)}
    cells=[anchor,clas,fused,gf,sr]
    rows.append(np.hstack([cv2.resize(c,(350,300)) for c in cells]))
    print(name,manifest['targets'][name])
sheet=np.vstack(rows)
cv2.imwrite(f'{ROOT}/08_FINAL_COMPARISON/contact_sheet_all_targets.jpg',sheet,[cv2.IMWRITE_JPEG_QUALITY,94])
# synthetic validation: degrade anchor A, restore classical, measure
a=cv2.imread(f'{ROOT}/01_FRAME_SELECTION/A_f100_source_SOURCE-OBSERVED.png')
small=cv2.resize(a,(a.shape[1]//4,a.shape[0]//4),interpolation=cv2.INTER_AREA)
small=cv2.GaussianBlur(small,(0,0),0.85)
rng=np.random.default_rng(7); noisy=np.clip(small.astype(np.float32)+rng.normal(0,4,small.shape),0,255).astype(np.uint8)
up=cv2.resize(noisy,(a.shape[1],a.shape[0]),interpolation=cv2.INTER_CUBIC)
rest=classical(up)
manifest['synthetic']={'bicubic_psnr_vs_ref':psnr(up,a),'classical_psnr_vs_ref':psnr(rest,a)}
cv2.imwrite(f'{ROOT}/07_VALIDATION/synthetic_degradation_compare.jpg',np.hstack([a,up,rest]),[cv2.IMWRITE_JPEG_QUALITY,94])
json.dump(manifest,open(f'{ROOT}/09_REPORTS/manifest.json','w'),ensure_ascii=False,indent=2)
print(json.dumps(manifest,ensure_ascii=False))
