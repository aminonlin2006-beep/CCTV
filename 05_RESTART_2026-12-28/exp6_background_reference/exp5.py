import sys;sys.path.insert(0,'/home/user/CCTV/05_RESTART_2026-12-28/scripts');sys.path.insert(0,'.')
import mdl as M,time;from prep import *
cond,part=sys.argv[1],int(sys.argv[2]);c=COND[cond];S,n,L=c['S'],c['n'],c['L'];sig=json.load(open('cal.json'))[cond];B=n*S;hb=lambda y:G(y,.45*S)-G(y,1.6*S)
os.makedirs('out',exist_ok=True)
def regions(lm):
    e=lm[:2].mean(0);r={}
    for k,p,a in(('eye',e,.13),('nose',lm[2]-[.05*L*S,0],.12),('mouth',lm[3:].mean(0),.12)):
        h=a*L*S;x,y=np.clip(p-(c['c']-n)*S/2,h,B-h-1);r[k]=np.s_[int(y-h):int(y+h),int(x-h):int(x+h)]
    m=B/2;r['face']=np.s_[int(m-.42*L*S):int(m+.45*L*S),int(m-.32*L*S):int(m+.36*L*S)];return r
sz=lambda o:rs(o,(B,B));res={};tm={}
for i in range(part,len(SUB),4):
    g,lm=gt(SUB[i],c);o=(c['c']-n)*S//2;t=g[o:o+B,o:o+B];rg=regions(lm);F,_=degrade(g,c,sig,1000+i);r=F[4];O={}
    def do(k,f):
        q=time.time();O[k]=sz(f());tm[k]=tm.get(k,0)+time.time()-q
    do('bicubic',lambda:r);do('gauss0.5',lambda:G(r,.5));do('fusion',lambda:fuse(F,4,S));f1=rs(O['fusion'],(n,n))
    for d in(M.NONGEN,M.GAN):
        for k,m in d.items():do(k,lambda:m(r))
    do('fusion+SwinIR_psnr',lambda:M.NONGEN['SwinIR_psnr_x4'](f1))
    do('DELIVERED_blend',lambda:.65*O['fusion+SwinIR_psnr']+.35*sz(M.GAN['realesr_general_x4v3'](f1)))
    x=rs(r,(512,512))
    for k,m in M.FACE.items():do(k,lambda:m(x))
    Yt=Y(t);d={}
    for k,v in O.items():
        y=Y(v);d[k]={}
        for a,s in rg.items():
            p,q=hb(y)[s],hb(Yt)[s];z=ncc(p,q);e=p.std()/q.std()
            d[k][a]=dict(hf=z,psnr=float(-10*np.log10(((y[s]-Yt[s])**2).mean())),energy=float(e),false=float(e*np.sqrt(max(0,1-z*z))))
        cv2.imwrite(f'out/{cond}_{i:02d}_{k}.png',(v[...,::-1]*255).astype(np.uint8))
    cv2.imwrite(f'out/{cond}_{i:02d}_GT.png',(t[...,::-1]*255).astype(np.uint8));res[i]=d;json.dump(res,open(f'res_{cond}_{part}.json','w'))
    print(cond,i,{k:round(v,1) for k,v in tm.items()} if i==part else '',flush=True)
