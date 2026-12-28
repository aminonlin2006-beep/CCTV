import sys;sys.path.insert(0,'/home/user/CCTV/05_RESTART_2026-12-28/scripts')
import mdl as M;from wide import *;import os
X,Y_,CW,CH=130,70,152,128;k=int(sys.argv[1])
for n in list(range(2339,2348))[k::2]:
    x=corr(np.clip(rgb(*pl(F[n-2326]),0,0,w,h,1),0,1),1,.35)[Y_:Y_+CH,X:X+CW].astype(np.float32)
    o={'raw':np.clip(cv2.resize(np.clip(rgb(*pl(F[n-2326]),0,0,w,h,1),0,1)[Y_:Y_+CH,X:X+CW],None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC),0,1),'light':np.clip(cv2.resize(x,None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC),0,1),'SCUNet':np.clip(cv2.resize(M.NONGEN['SCUNet_psnr'](x),None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC),0,1),'SwinIR':M.NONGEN['SwinIR_psnr_x4'](x)}
    for m,v in o.items():cv2.imwrite(f'win_{n}_{m}.png',(np.clip(v,0,1)[...,::-1]*255).round().astype(np.uint8))
    print(n,flush=True)
