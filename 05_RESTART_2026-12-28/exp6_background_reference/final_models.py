"""Test winners: far view -> SwinIR_psnr_x4 (cond. A), close view -> SCUNet_psnr (cond. B). Input = light-normalised native pixels."""
import sys;sys.path.insert(0,'/home/user/CCTV/05_RESTART_2026-12-28/scripts')
import mdl as M;from norm import *
up=lambda x:np.clip(cv2.resize(x.astype(np.float32),None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC),0,1)
sv=lambda n,v:cv2.imwrite(n,(np.clip(v,0,1)[...,::-1]*255).round().astype(np.uint8))
if sys.argv[1]=='far':
    k=int(sys.argv[2])
    for n in ([*range(2339,2348)]+[2358,2366])[k::2]:
        x=norm(grab(n,n)[0],1)[84:204,150:290].astype(np.float32)
        sv(f'fin_{n}_input.png',up(x));sv(f'fin_{n}_SwinIR.png',M.NONGEN['SwinIR_psnr_x4'](x));sv(f'fin_{n}_SCUNet.png',up(M.NONGEN['SCUNet_psnr'](x)))
else:
    for n in(537,541,543):
        x=cv2.imread(f'close_{n}_2x.png');x=cv2.resize(x,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)[120:320,120:340,::-1].astype(np.float32)/255
        sv(f'fin_{n}_input.png',up(x));sv(f'fin_{n}_SCUNet.png',up(M.NONGEN['SCUNet_psnr'](x)))
