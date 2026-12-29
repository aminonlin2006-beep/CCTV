"""LPIPS against the true photo for the saved exp6 outputs (generative models unaligned). Needs the exp6 working folder."""
import cv2,glob,json,numpy as np
from cctv_pipeline.metrics import lpips,_lp
r=lambda f:cv2.imread(f)[...,::-1].astype(np.float32)/255
O={}
for c in 'AB':
    g=sorted(glob.glob(f'/home/user/work/prof/out/{c}_*_GT.png'))
    for m in('bicubic','SCUNet_psnr','SwinIR_psnr_x4','RealESRGAN_x4plus','GFPGANv1.4','CodeFormer_w1.0','RestoreFormer'):
        O[c+' '+m]=round(float(np.mean([lpips(r(f),r(f.replace('GT',m))) for f in g])),3)
    print(c,len(g),{k[2:]:v for k,v in O.items() if k[0]==c},_lp.get('error'))
json.dump(O,open('/home/user/CCTV/benchmarks/results/profile_faces_lpips.json','w'),indent=1)
