import cv2,numpy as np
K=['bicubic','fusion9','SCUNet_psnr','SwinIR_psnr_x4','fusion9+SwinIR_psnr','RealESRGAN_x4plus','GFPGANv1.4','CodeFormer_w0.5','CodeFormer_w1.0','RestoreFormer','RestoreFormer++']
R=[]
for q in(28,36):
    t=[]
    for n,p in [('GT','gt/GT.png')]+[(k,f'gt/q{q}_{k}.png') for k in K]:
        i=cv2.imread(p);cv2.putText(i,n,(3,234),0,.5,(0,255,255),1);t.append(i)
    R+=[np.hstack(t[:6]),np.hstack(t[6:])]
cv2.imwrite('gt/sheet.png',np.vstack(R))
