import json,glob,numpy as np,sys
for c in 'AB':
    D={};[D.update(json.load(open(f))) for f in glob.glob(f'res_{c}_*.json')]
    if len(D)<8:continue
    ids=sorted(D,key=int);print(c,'subjects',len(ids));rng=np.random.default_rng(0);B=rng.integers(0,len(ids),(4000,len(ids)));T=[]
    g=lambda m,r,k:np.array([D[i][m][r][k] for i in ids])
    for m in D[ids[0]]:
        s=f'{m:20s}';t=0
        for r in('eye','nose','mouth','face'):
            d=g(m,r,'hf')-g('bicubic',r,'hf');b=d[B].mean(1);lo,hi=np.percentile(b,[2.5,97.5]);t=d.mean() if r=='face' else t
            s+=f" {r} {g(m,r,'hf').mean():.3f} [{lo:+.3f},{hi:+.3f}] {100*(d>0).mean():3.0f}%"
        T.append((t,s+f" | face psnr {g(m,'face','psnr').mean():.2f} false {g(m,'face','false').mean():.2f}"))
    [print(s) for _,s in sorted(T,reverse=True)]
