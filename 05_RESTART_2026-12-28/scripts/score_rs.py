import cv2,numpy as np,json
from common import *
B=cv2.imread('gt/GT.png')[...,::-1].astype(np.float32)/255;g=Y(B);hb=lambda z:z-G(z,1.8)
for q in(28,36):
    for s in(0,1):
        y=Y(cv2.imread(f'gt/q{q}_ResShift_seed{s}.png')[...,::-1].astype(np.float32)/255);r={}
        for n,(a,b,c,e) in dict(eyes=(75,125,85,175),nose_mouth=(115,175,95,170),face=(40,190,70,185)).items():
            p,t=y[a:b,c:e],g[a:b,c:e];r[n]=dict(psnr=round(float(-10*np.log10(((p-t)**2).mean())),2),ssim=round(float(SS(p,t,data_range=1)),3),hf_ncc=round(ncc(hb(y)[a:b,c:e],hb(g)[a:b,c:e]),3),hf_energy=round(float(hb(y)[a:b,c:e].std()/hb(g)[a:b,c:e].std()),2))
        print(q,s,r);j=json.load(open(f'gt/q{q}.json'));j[f'ResShift_seed{s}']=r;json.dump(j,open(f'gt/q{q}.json','w'),indent=1)
