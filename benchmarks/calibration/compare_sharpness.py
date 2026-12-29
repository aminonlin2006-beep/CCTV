import cv2,numpy as np
z=np.load('reg.npz');R,F,ok=z['R'],z['F'],z['ok']
ok=cv2.erode(ok.astype(np.uint8),np.ones((9,9)))>0
L=lambda a:np.log(np.maximum(a.mean(2),1))
hp=lambda g,s:g-cv2.GaussianBlur(g,(0,0),s)
lf,lr=L(F),L(R)
for s in(0,.6,1,1.4,1.8,2.4,3):
    b=cv2.GaussianBlur(lr,(0,0),s) if s else lr
    # local alignment tolerated: best shift per 60 px tile
    A,B=hp(lf,10),hp(b,10);cc=[]
    for y in range(20,A.shape[0]-80,50):
        for x in range(20,A.shape[1]-80,50):
            if ok[y:y+60,x:x+60].mean()<.9:continue
            c=cv2.matchTemplate(B[y-6:y+66,x-6:x+66].astype('f'),A[y:y+60,x:x+60].astype('f'),cv2.TM_CCOEFF_NORMED);v=c.max();j=np.unravel_index(c.argmax(),c.shape)
            t=B[y-6+j[0]:y+54+j[0],x-6+j[1]:x+54+j[1]];cc.append((v,A[y:y+60,x:x+60].std()/t.std()))
    cc=np.array(cc);print('extra blur %.1f px: match %.3f, film/phone contrast %.2f, tiles %d'%(s,np.median(cc[:,0]),np.median(cc[:,1]),len(cc)))
r=F[ok]/R[ok].mean(1,keepdims=True)*1.;p=R[ok].mean(0);print('phone wall BGR',p.round(),'film wall BGR',F[ok].mean(0).round())
