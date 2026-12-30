#!/usr/bin/env python3
"""Phase 4: scene/camera calibration, chain simulation, calibrated recovery.
Labels: SOURCE-OBSERVED / PROCESSING-RECOVERED / MODEL-ESTIMATED / UNVERIFIED"""
import cv2, numpy as np, json, os, subprocess, hashlib, time
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),'../../..'))
OUT=os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT)
R={}
def grab(dav,t):
    p=f'/tmp/g_{os.path.basename(dav)}_{t}.png'
    subprocess.run(['ffmpeg','-v','error','-ss',str(t),'-i',dav,'-frames:v','1','-y',p],check=True)
    return cv2.imread(p)
def stack(dav,times):
    return np.stack([grab(dav,t).astype(np.float32) for t in times])
# 1 backgrounds: dav1 pre-move LED (t 2..14), dav1 post-move lamp on empty (120..280), dav2 lamp on empty pre-cover (10..110) but person 60-110? use 10..50
bgs={}
bgs['bg_pre_LED']=np.median(stack('.raw_dav/cam3_01-50_01-55.dav',[2,5,8,11,14]),axis=0)
bgs['bg_post_lamp_dav1']=np.median(stack('.raw_dav/cam3_01-50_01-55.dav',[150,190,230,270]),axis=0)
bgs['bg_post_lamp_dav2']=np.median(stack('.raw_dav/cam3_01-55_02-00.dav',[5,15,25,35,45]),axis=0)
for k,v in bgs.items(): cv2.imwrite(f'{OUT}/{k}.png',v.astype(np.uint8))
R['bg_diff_dav1_dav2_post']=float(np.abs(bgs['bg_post_lamp_dav1']-bgs['bg_post_lamp_dav2']).mean())
# noise: temporal std of empty stacks (includes codec)
for name,dav,times in [('noise_pre_LED','.raw_dav/cam3_01-50_01-55.dav',[3,6,9,12]),
 ('noise_post_lamp','.raw_dav/cam3_01-55_02-00.dav',[8,18,28,38])]:
    s=stack(dav,times); sd=s.std(axis=0)
    R[name]={'mean_std_gray':float(sd.mean()),'median_std':float(np.median(sd)),
             'mean_level':float(s.mean()),'channel_mean_BGR':[float(x) for x in s.mean(axis=(0,1,2))]}
# edge spread on cable: dav2 bg, scan horizontal line crossing cable diagonal; use gradient profile across strong edges
g=cv2.cvtColor(bgs['bg_post_lamp_dav2'].astype(np.uint8),cv2.COLOR_BGR2GRAY).astype(np.float32)
gx=np.abs(np.gradient(g,axis=1)); gy=np.abs(np.gradient(g,axis=0))
# PSF sigma estimate: fit erf width on top gradient rows of bucket edge x~150-330,y~200
prof=g[300,100:420].astype(np.float32)
d=np.abs(np.gradient(prof)); pk=int(np.argmax(d))
R['edge_peak_grad']=float(d[pk]); R['edge_x']=int(pk+100)
# sigma approx: edge height / (sqrt(2pi)*peak slope)
h=float(prof.max()-prof.min()); R['psf_sigma_px_est']=float(h/(np.sqrt(2*np.pi)*max(d[pk],1e-6)))
# geometry: FOV datasheet H86.9 V46.3, focal px
fx=960/np.tan(np.radians(86.9/2)); fy=540/np.tan(np.radians(46.3/2))
R['focal_px']={'fx':float(fx),'fy':float(fy)}
# head centers approx from phase1 ROIs: f185 ROI(850,620) mask(190,185); f100 similar ROI head ~(1040,800); f115 ROI(1350,760) mask(225,215)
heads={'f100':(1040,800),'f185':(1040,805),'f115':(1575,975)}
# assume head width 0.16m, face px widths 45,50,55 -> distance = fx*W/w
for k,w in [('f100',45),('f185',50),('f115',55)]:
    R[f'dist_{k}_m']=float(fx*0.16/w)
R['head_px']=heads
# lamp shadow: bg subtraction on target frames from clips (phase2 frames via clip)
def clipframe(clip,n):
    cap=cv2.VideoCapture(clip); fr=None
    for i in range(n+1):
        ok,fr=cap.read()
    cap.release(); return fr
clip2='CLIPS/cam3_01-56-32_to_41_orig_hevc_audio.mp4'; clip1='CLIPS/cam3_01-50-19_to_24_orig_hevc_audio.mp4'
targets={'f100':(clip2,100,(850,620,350,300),bgs['bg_post_lamp_dav2']),
 'f185':(clip2,185,(850,620,350,300),bgs['bg_post_lamp_dav2']),
 'f115':(clip1,115,(1350,760,450,320),bgs['bg_pre_LED'])}
for k,(clip,n,(x,y,w,h),bg) in targets.items():
    fr=clipframe(clip,n); roi=fr[y:y+h,x:x+w]; bgroi=bg[y:y+h,x:x+w]
    diff=np.abs(roi.astype(np.float32)-bgroi).mean(axis=2)
    cv2.imwrite(f'{OUT}/target_{k}_source.png',roi)
    cv2.imwrite(f'{OUT}/target_{k}_bgsub.png',np.clip(diff*3,0,255).astype(np.uint8))
    R[f'bgsub_{k}_mean']=float(diff.mean())
# calibrated recovery: Wiener deconvolution sigma from edge, capped, + shadow lift
sig=float(np.clip(R['psf_sigma_px_est'],0.6,1.6)); R['deconv_sigma_used']=sig
def wiener(img,sig,K=0.01):
    out=[]
    yy,xx=np.mgrid[-img.shape[0]//2:img.shape[0]//2,-img.shape[1]//2:img.shape[1]//2]
    H=np.exp(-2*(np.pi*sig)**2*((xx/img.shape[1])**2+(yy/img.shape[0])**2))
    H=np.fft.ifftshift(H)
    for c in range(3):
        F=np.fft.fft2(img[:,:,c].astype(np.float32))
        out.append(np.real(np.fft.ifft2(F*np.conj(H)/(np.abs(H)**2+K))))
    return np.clip(np.stack(out,axis=2),0,255).astype(np.uint8)
panels=[]
for k in targets:
    roi=cv2.imread(f'{OUT}/target_{k}_source.png')
    dec=wiener(roi,sig)
    lab=cv2.cvtColor(dec,cv2.COLOR_BGR2LAB); l,a,b=cv2.split(lab)
    clahe=cv2.createCLAHE(clipLimit=1.6,tileGridSize=(8,8)); rec=cv2.cvtColor(cv2.merge([clahe.apply(l),a,b]),cv2.COLOR_LAB2BGR)
    cv2.imwrite(f'{OUT}/target_{k}_calibrated_PROCESSING-RECOVERED.png',rec)
    big=lambda im: cv2.resize(im,(im.shape[1]*2,im.shape[0]*2),interpolation=cv2.INTER_NEAREST)
    panels.append(np.hstack([big(roi),big(rec)]))
    R[f'recovery_{k}']={'sharp_src':float(cv2.Laplacian(cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY),cv2.CV_64F).var()),
                        'sharp_rec':float(cv2.Laplacian(cv2.cvtColor(rec,cv2.COLOR_BGR2GRAY),cv2.CV_64F).var())}
W=max(p.shape[1] for p in panels); panels=[np.pad(p,((0,0),(0,W-p.shape[1]),(0,0))) for p in panels]
cv2.imwrite(f'{OUT}/recovery_comparison.jpg',np.vstack(panels),[cv2.IMWRITE_JPEG_QUALITY,92])
# chain simulation validation: synthetic known face-like pattern -> Bayer+blur+noise+gamma+H265 CBR1024 GOP50 (both AI modes approximated by ROI QP via x265 zones? use plain + roi crf offset not available; report)
rng=np.random.default_rng(7)
syn=np.full((1080,1920,3),90,np.uint8)
cv2.ellipse(syn,(960,540),(90,120),0,0,360,(180,160,200),-1)  # head
cv2.ellipse(syn,(1010,560),(28,14),0,0,360,(60,50,70),-1)    # mustache-like
cv2.circle(syn,(990,500),10,(40,40,40),-1); cv2.line(syn,(1030,510),(1050,560),(120,100,140),6)
cv2.imwrite(f'{OUT}/synthetic_known.png',syn)
def degrade(img,ai):
    im=cv2.GaussianBlur(img,(0,0),sig)
    # Bayer mosaic + demosaic
    bayer=np.zeros(im.shape[:2],np.uint8)
    bayer[0::2,0::2]=im[0::2,0::2,1]; bayer[0::2,1::2]=im[0::2,1::2,2]
    bayer[1::2,0::2]=im[1::2,0::2,0]; bayer[1::2,1::2]=im[1::2,1::2,1]
    im=cv2.cvtColor(bayer,cv2.COLOR_BayerBG2BGR)
    im=np.clip((im/255)**0.8*255+rng.normal(0,4,im.shape),0,255).astype(np.uint8)
    # rolling shutter skew 6px top-bottom
    M=np.float32([[1,0.006,0],[0,1,0]]); im=cv2.warpAffine(im,M,(1920,1080))
    # H265 CBR1024 GOP50, 2s static+slight move
    raw='/tmp/syn.raw'; 
    with open(raw,'wb') as fh:
        for i in range(50):
            fh.write(np.roll(im,i//10,axis=1).tobytes())
    out=f'/tmp/syn_{ai}.mp4'
    vf='crop=1920:1080' 
    cmd=['ffmpeg','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s','1920x1080','-r','25','-i',raw,
         '-c:v','libx265','-b:v','1024k','-maxrate','1024k','-bufsize','2048k','-g','50','-bf','0','-pix_fmt','yuv420p','-y',out]
    if ai=='aicoding': cmd[cmd.index('-g'):cmd.index('-g')]=['-x265-params','aq-mode=3:aq-strength=1.0']
    subprocess.run(cmd,check=True)
    cap=cv2.VideoCapture(out); fr=None
    for i in range(26): ok,fr=cap.read()
    cap.release(); return fr
for ai in ('plain','aicoding'):
    deg=degrade(syn,ai); cv2.imwrite(f'{OUT}/synthetic_degraded_{ai}_MODEL-ESTIMATED.png',deg)
    roi=slice(380,720),slice(820,1120)
    a=syn[roi].astype(np.float32); b=deg[roi].astype(np.float32)
    mse=float(((a-b)**2).mean()); R[f'synth_{ai}']={'psnr_roi':float(10*np.log10(255**2/max(mse,1e-9))),
      'mustache_darkness_src':float(syn[545:575,985:1040].mean()),'mustache_darkness_deg':float(deg[545:575,985:1040].mean())}
json.dump(R,open(f'{OUT}/phase4_metrics.json','w'),indent=1,ensure_ascii=False)
print(json.dumps(R,indent=1))
