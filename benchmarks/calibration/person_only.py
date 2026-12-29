"""Remove the empty scene and cast shadow; fuse only the pixels of the person's head.

Usage: person_only.py SEGMENT OUT_DIR
The clean plate is the median of 140 frames before the person enters. Seed polygons are
hand-drawn; GrabCut works on light ratio to the plate, brightness and red-difference change.
Mask edges at collar, hand and jaw are cut lines, not anatomy. Window E (chin) is
unreliable: background leaks below the chin. PROCESSING-RECOVERED, no model.
"""
import sys
import cv2,numpy as np,subprocess
W,H,X,Y=340,300,900,680
def rd(sel):
    b=subprocess.run(['ffmpeg','-v','error','-i',sys.argv[1],'-map','0:v:0','-vf',f"select='{sel}',crop={W}:{H}:{X}:{Y}",'-fps_mode','passthrough','-f','rawvideo','-pix_fmt','yuv420p','-'],capture_output=True).stdout
    x=np.frombuffer(b,np.uint8).reshape(-1,H*3//2,W);y=x[:,:H].astype('f');c=x[:,H:].reshape(len(x),2,H//2,W//2).astype('f')
    return y,np.stack([[cv2.resize(p,(W,H),interpolation=1)-128 for p in q] for q in c]).astype('f')
y,c=rd('lt(n,700)*not(mod(n,5))');print('empty frames',len(y))
P=np.median(y,0);PC=np.median(c,0);sd=1.4826*np.median(np.abs(y-P),0)
print('noise one frame (gray levels) median %.2f p95 %.2f'%(np.median(sd),np.percentile(sd,95)))
v,vc=rd('between(n,900,1060)')
g=lambda a,s:cv2.GaussianBlur(a.astype('f'),(0,0),s)
cv2.setNumThreads(2);cv2.setRNGSeed(1)
O={'A':(946,range(941,951),(80,60,172,154),[(87,88),(90,68),(118,68),(145,90),(149,104),(154,116),(147,126),(148,136),(140,145),(124,138),(96,120)]),
   'B':(1031,range(1018,1042),(86,66,164,160),[(100,108),(111,78),(134,80),(150,106),(149,126),(138,140),(131,151),(115,140),(99,122)]),
   'E':(980,range(970,998),(142,84,220,196),[(153,135),(168,104),(177,93),(200,116),(207,142),(203,156),(193,168),(180,186),(170,174),(161,152)])}
def feat(k):
    i=k-900;r=np.clip((g(v[i],.5)+4)/(g(P,.5)+4),0,2)
    return np.stack([np.clip(r*110,0,255),np.clip(v[i]*1.5,0,255),np.clip(128+4*(vc[i][1]-PC[1]),0,255)],-1).astype('u1')
def seg(k,poly):   # poly in frame coordinates
    f=feat(k);m=np.full(P.shape,cv2.GC_BGD,np.uint8);p=np.zeros(P.shape,np.uint8);cv2.fillPoly(p,[np.int32(poly)],1)
    m[cv2.dilate(p,np.ones((3,3)),iterations=7)>0]=cv2.GC_PR_BGD;m[p>0]=cv2.GC_PR_FGD;m[cv2.erode(p,np.ones((3,3)),iterations=4)>0]=cv2.GC_FGD
    # empty-scene test: a pixel equal to the empty scene in light and colour is background
    i=k-900;same=(np.abs(g(v[i]-P,.8))<1.2*np.maximum(g(sd,1),2))&(np.abs(g(vc[i][1]-PC[1],1))<2.5)&(np.abs(g(vc[i][0]-PC[0],1))<3)
    m[same&(m==cv2.GC_PR_BGD)]=cv2.GC_BGD
    cv2.grabCut(f,m,None,np.zeros((1,65)),np.zeros((1,65)),6,cv2.GC_INIT_WITH_MASK)
    a=((m==1)|(m==3)).astype(np.uint8);n,l,s,_=cv2.connectedComponentsWithStats(a);
    return (l==1+np.argmax(s[1:,4])).astype('f') if n>1 else a.astype('f')
out={}
for n,(ref,ks,(x0,y0,x1,y1),poly) in O.items():
    t=g(v[ref-900],.8);pm=np.zeros(P.shape,np.uint8);cv2.fillPoly(pm,[np.int32(poly)],255);T={ref:(1.,np.eye(2,3,dtype='f'))}
    tt=t[y0:y1,x0:x1]
    for st in(1,-1):
        k=ref+st;m=np.array([[1,0,x0],[0,1,y0]],'f')
        while k in ks:
            mi=cv2.dilate(cv2.warpAffine(pm[y0:y1,x0:x1],m,P.shape[::-1],flags=cv2.INTER_NEAREST),np.ones((3,3)))
            try:c,m=cv2.findTransformECC(tt,g(v[k-900],.8),m.copy(),cv2.MOTION_AFFINE,(3,80,1e-5),mi,3)
            except cv2.error:break
            T[k]=(c,m@np.array([[1,0,-x0],[0,1,-y0],[0,0,1]],'f'));k+=st
    use=sorted(k for k in T if T[k][0]>.97);acc=[];al=[];cc=[]
    for k in use:
        M=T[k][1].astype('f');pp=(M[:,:2]@np.float32(poly).T+M[:,2:]).T;a=seg(k,pp)
        w=lambda q,f=cv2.INTER_LANCZOS4:cv2.warpAffine(q.astype('f'),M,P.shape[::-1],flags=f|cv2.WARP_INVERSE_MAP)
        acc.append(w(v[k-900]));al.append(np.clip(w(g(a,.5),cv2.INTER_LINEAR),0,1));cc.append([w(q,1) for q in vc[k-900]])
    acc,al,cc=map(np.array,(acc,al,cc));wt=np.maximum(al-.5,0)*2+1e-4;F=(acc*wt).sum(0)/wt.sum(0);A=al.mean(0);C=(cc*wt[:,None]).sum(0)/wt.sum(0)
    iou=[np.minimum(q,A).sum()/np.maximum(q,A).sum() for q in al]
    print(n,'frames',len(use),use[0],use[-1],'mask agreement between frames %.3f'%np.mean(iou));out[n]=dict(F=F,A=A,C=C,al=al,box=(x0,y0,x1,y1),ref=ref,use=use)
np.savez(sys.argv[2]+'/person_only.npz',**{f'{n}_{k}':o[k] for n,o in out.items() for k in('F','A','C')})
r=[]
for n,o in out.items():
    x0,y0,x1,y1=o['box'];y1=y0+min(y1-y0,x1-x0+30);s=np.s_[y0:y1,x0:x1];a=o['A'][s];rf=np.clip(v[o['ref']-900][s]*1.8,0,255);fg=np.clip(o['F'][s]*1.8,0,255)
    q=[cv2.resize(i.astype('u1'),(620,int(620*(y1-y0)/(x1-x0))),interpolation=cv2.INTER_CUBIC) for i in(rf,a*255,fg*np.clip(a*2-.5,0,1)+200*(1-np.clip(a*2-.5,0,1)))]
    r.append(np.hstack(q))
cv2.imwrite(sys.argv[2]+'/person_only.png',np.vstack(r))
