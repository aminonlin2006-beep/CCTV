"""Diffusion track: ResShift (4-step residual-shifting diffusion, x4). Several seeds => seed variance shows which pixels are sampled, not measured."""
import sys,os;H=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,H)
import mdl as M,numpy as np,torch,cv2,json;from common import *
torch.set_num_threads(4);sys.path.insert(0,M.DEPS+'/ResShift')
from omegaconf import OmegaConf;from ldm.util import instantiate_from_config as I
c=OmegaConf.load(M.DEPS+'/ResShift/configs/realsr_swinunet_realesrgan256_journal.yaml')
from ldm.util import get_obj_from_str as gs
mk=lambda k:gs(c[k].target)(**OmegaConf.to_container(c[k].params,resolve=True))
def ld(n,f):
    s=torch.load(M.W+f,map_location='cpu',weights_only=False);s=s.get('state_dict',s);s={k.replace('module.','').replace('_orig_mod.',''):v for k,v in s.items()};print(f,n.load_state_dict(s,strict=True));return n.eval().float()
U=ld(mk('model'),'resshift_realsrx4_s4_v3.pth');V=ld(mk('autoencoder'),'autoencoder_vq_f4.pth');D=mk('diffusion')
def run(x,seed):
    h,w=x.shape[:2];S=128;y=np.pad(x,((0,S-h),(0,S-w),(0,0)),'reflect');t=M.T(y)*2-1;torch.manual_seed(seed)
    o=D.p_sample_loop(y=t,model=U,first_stage_model=V,noise=None,clip_denoised=False,model_kwargs={'lq':t},progress=False)
    return np.clip(M.N(o)/2+.5,0,1)[:h*4,:w*4]
if __name__=='__main__':
    k=sys.argv[1];src=cv2.imread(sys.argv[2])[...,::-1].astype(np.float32)/255;n=int(sys.argv[3]);out=sys.argv[4]
    x=cv2.resize(src,(n,n),interpolation=cv2.INTER_AREA);R=[run(x,s) for s in range(4)]
    for s,r in enumerate(R[:2]): cv2.imwrite(f'{out}_seed{s}.png',(rs(r,(3*n,3*n))[...,::-1]*255).astype(np.uint8))
    sd=np.std([Y(r) for r in R],0)*255;print(k,'seed std mean/max',sd.mean().round(2),sd.max().round(1))
    np.save(out+'_sd.npy',rs(sd.astype(np.float32)/255,(3*n,3*n)))
