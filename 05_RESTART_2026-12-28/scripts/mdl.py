"""Uniform CPU wrappers. All take/return float32 RGB HxWx3 in [0,1]."""
import os,sys,types,torch,numpy as np,cv2,time,functools
if not hasattr(torch.jit,"script"): torch.jit.script=lambda f,*a,**k:f   # torch 2.16 removed it; spandrel CodeFormer needs it
import spandrel,spandrel_extra_arches; spandrel_extra_arches.install()
DEPS=os.environ.get('CCTV_DEPS','/home/user');W=DEPS+'/weights/'; torch.set_grad_enabled(False); torch.set_num_threads(1)
T=lambda x:torch.from_numpy(np.ascontiguousarray(x.transpose(2,0,1))).float()[None]
N=lambda t:t[0].numpy().transpose(1,2,0).astype(np.float32)
@functools.lru_cache(None)
def sp(f): return spandrel.ModelLoader(device='cpu').load_from_file(W+f).eval()
def gen(f):
    def r(x):
        h,w=x.shape[:2];p=(-h)%64,(-w)%64
        y=np.pad(x,((0,p[0]),(0,p[1]),(0,0)),'reflect');m=sp(f);o=N(m(T(y)))
        return np.clip(o[:h*m.scale,:w*m.scale],0,1)
    return r
@functools.lru_cache(None)
def rf(f,multi,head):
    sys.path.insert(0,DEPS+'/RFPP')
    import importlib.util
    s=importlib.util.spec_from_file_location('vq',DEPS+'/RFPP/RestoreFormer/modules/vqvae/vqvae_arch.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
    kw=dict(n_embed=1024,embed_dim=256,ch=64,out_ch=3,ch_mult=(1,2,2,4,4,8),num_res_blocks=2,attn_resolutions=(16,),dropout=0.0,in_channels=3,resolution=512,z_channels=256,double_z=False,enable_mid=True,fix_decoder=False,fix_codebook=True,fix_encoder=False,head_size=head,ex_multi_scale_num=int(multi))

    n=m.VQVAEGANMultiHeadTransformer(**kw);d=torch.load(W+f,map_location='cpu',weights_only=False);d=d.get('state_dict',d)
    print(f,n.load_state_dict({k[6:]:v for k,v in d.items() if k.startswith('vqvae.') and 'utility_counter' not in k},strict=True));return n.eval()
def face(kind,w=None):
    def r(x512):
        t=T(x512)*2-1
        if kind=='gfpgan': o=sp('GFPGANv1.4.pth').model(t); o=o[0] if isinstance(o,(tuple,list)) else o
        elif kind=='codeformer': o=sp('codeformer.pth').model(t,weight=w); o=o[0] if isinstance(o,(tuple,list)) else o
        else: o=rf(*{'rf':('RestoreFormer.ckpt',False,8),'rfpp':('RestoreFormer++.ckpt',True,4)}[kind])(t)[0]
        return np.clip(N(o)/2+.5,0,1)
    return r
NONGEN={'FBCNN':gen('fbcnn_color.pth'),'SCUNet_psnr':gen('scunet_psnr.pth'),'Restormer_motion':gen('restormer_motion.pth'),'Restormer_defocus':gen('restormer_defocus.pth'),'SwinIR_psnr_x4':gen('SwinIR_realx4_psnr.pth')}
GAN={'RealESRGAN_x4plus':gen('RealESRGAN_x4plus.pth'),'realesr_general_x4v3':gen('realesr-general-x4v3.pth'),'SwinIR_gan_x4':gen('SwinIR_realx4_gan.pth')}
FACE={'GFPGANv1.4':face('gfpgan'),'CodeFormer_w0.5':face('codeformer',.5),'CodeFormer_w1.0':face('codeformer',1.),'RestoreFormer':face('rf'),'RestoreFormer++':face('rfpp')}
