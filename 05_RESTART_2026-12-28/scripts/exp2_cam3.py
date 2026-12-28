"""CAM3: identical inputs for every method; held-out prediction.
Metric 1 (heldout RMSE): restore source frame, warp to an unseen target frame with ONE flow field (from raw frames, shared by all methods),
 area-downsample to 1x, compare to raw target luma. gaussian blurs are controls: a method must beat them, not only raw.
Metric 2 (HF-NCC): band-pass agreement of restored(source) vs restored(target) in region; chance = p95 over random displacements."""
import sys,os;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import mdl as M,numpy as np,cv2,json,os
from common import *
W={'eye_brow_nose_crossGOP':dict(p='c55',roi=(84,72),src=[2347,2348],tgt=[2350,2352],fus=range(2343,2350),reg=(46,72,64,92),indep=True),
'ear_cheek_sameGOP':dict(p='c55',roi=(84,72),src=[2431,2433],tgt=[2435,2436],fus=range(2428,2435),reg=(56,90,38,82),indep=False),
'nose_moustache_sameGOP':dict(p='c50',roi=(250,205),src=[540,541],tgt=[542,543],fus=range(537,542),reg=(42,108,45,85),indep=False)}
name=sys.argv[1];w=W[name];x0,y0=w['roi'];n=112
def raw(f): return cv2.imread(f"raw/{w['p']}_f{f:05d}.png")[...,::-1].astype(np.float32)/255
ref=Y(raw(w['src'][-1]))[y0:y0+n,x0:x0+n];k=np.percentile(ref,99.5)
L=lambda f:np.repeat((np.clip(Y(raw(f))[y0:y0+n,x0:x0+n]/k,0,1)**.7)[...,None],3,2).astype(np.float32)
B=n*3
def nlm(x):return np.repeat(cv2.fastNlMeansDenoising((x[...,0]*255).astype(np.uint8),None,4,7,15)[...,None]/255,3,2).astype(np.float32)
MT={'raw_bicubic':lambda x:x,**{f'gauss{s}_control':(lambda x,s=s:G(x,s)) for s in(.5,.8,1.2)},'NLM':nlm,**M.NONGEN,**M.GAN}
MT={k:(lambda x,f=f:rs(f(x),(B,B))) for k,f in MT.items()}
MT.update({k:(lambda x,f=f:rs(f(rs(x,(512,512))),(B,B))) for k,f in M.FACE.items()})
def fus(anchor):   # neighbours only from the source side when anchor is a source frame
    fr=list(w['fus']) if anchor in w['fus'] else [anchor];return fuse([L(f) for f in fr],fr.index(anchor)) if len(fr)>1 else rs(L(anchor),(B,B))
MT['fusion']=None;MT['fusion+SwinIR_psnr']=None
a,b,c,d=w['reg'];sl=np.s_[a*3:b*3,c*3:d*3];rng=np.random.default_rng(1);out={}
fl={(s,t):dis(G(Y(rs(L(t),(B,B))),1.5),G(Y(rs(L(s),(B,B))),1.5)) for s in w['src'] for t in w['tgt']}
hb=lambda z:G(z,1.5)-G(z,5)
for m,f in MT.items():
    def run(fr,m=m,f=f):
        if m=='fusion':return fus(fr)
        if m=='fusion+SwinIR_psnr':return rs(M.NONGEN['SwinIR_psnr_x4'](rs(fus(fr),(n,n))),(B,B))
        return f(L(fr))
    R={fr:run(fr).astype(np.float32) for fr in w['src']+w['tgt']};e=[];h=[];ch=[]
    for (s,t),q in fl.items():
        v=warp(Y(R[s]),q);one=cv2.resize(v,(n,n),interpolation=cv2.INTER_AREA)[a:b,c:d];T=Y(L(t))[a:b,c:d]
        e.append(255*np.sqrt(((one-T)**2).mean()))
        p,z=hb(v),hb(Y(R[t]));h.append(ncc(p[sl],z[sl]))
        for _ in range(60):
            i,j=rng.integers(0,B-(b-a)*3),rng.integers(0,B-(d-c)*3)
            if abs(i-a*3)+abs(j-c*3)>24: ch.append(ncc(p[sl],z[i:i+(b-a)*3,j:j+(d-c)*3]))
    own=cv2.resize(Y(R[w['src'][-1]]),(n,n),interpolation=cv2.INTER_AREA)[a:b,c:d]
    out[m]=dict(heldout_rmse=round(float(np.mean(e)),2),hf_ncc=round(float(np.mean(h)),3),chance_p95=round(float(np.percentile(ch,95)),3),reproj_rmse=round(float(255*np.sqrt(((own-Y(L(w['src'][-1]))[a:b,c:d])**2).mean())),2))
    cv2.imwrite(f'cam3/{name}__{m}.png',(R[w['src'][-1]][...,::-1]*255).astype(np.uint8))
json.dump(out,open(f'cam3/{name}.json','w'),indent=1)
print(name,'independent' if w['indep'] else 'NOT independent');[print(f'{m:22s}',v) for m,v in out.items()]
