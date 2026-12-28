import cv2,numpy as np
M=[('raw_bicubic','A SOURCE (bicubic)'),('fusion','B fusion 7f'),('SCUNet_psnr','B/C SCUNet-PSNR'),('SwinIR_psnr_x4','C SwinIR-PSNR'),('fusion+SwinIR_psnr','C fusion+SwinIR'),('RealESRGAN_x4plus','C RealESRGAN'),('realesr_general_x4v3','C realesr-general'),('GFPGANv1.4','C GFPGAN'),('CodeFormer_w0.5','C CodeFormer .5'),('CodeFormer_w1.0','C CodeFormer 1.0'),('RestoreFormer','C RestoreFormer'),('RestoreFormer++','C RestoreFormer++')]
for n in('eye_brow_nose_crossGOP','ear_cheek_sameGOP','nose_moustache_sameGOP'):
    t=[]
    for m,l in M:
        i=cv2.imread(f'cam3/{n}__{m}.png');b=np.zeros((22,i.shape[1],3),np.uint8);b[:]=(60,60,60) if l[0]!='C' else (20,20,150)
        cv2.putText(b,l+(' | MODEL-ESTIMATED' if l[0]=='C' else ''),(4,16),0,.42,(255,255,255),1);t.append(np.vstack([b,i]))
    cv2.imwrite(f'cam3/BOARD_{n}.png',np.vstack([np.hstack(t[k:k+4]) for k in(0,4,8)]))
