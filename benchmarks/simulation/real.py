import numpy as np,cv2
z=np.load('/home/user/work/ref/reg.npz');R,F,ok=z['R'].astype('f'),z['F'].astype('f'),z['ok'].astype(np.uint8);print(R.shape,F.shape,ok.mean())
W=np.load('wiener.npz');fy,fx=np.meshgrid(*[np.fft.fftfreq(n)*2*np.pi for n in F.shape[:2]],indexing='ij');w=np.hypot(fx,fy)
wi=lambda a:np.real(np.fft.ifft2(np.fft.fft2(a)*np.interp(w,W['cen'],W['H']))).astype('f')
y=lambda a:a@np.array([.114,.587,.299],'f')
f0=y(F);r=y(R);g=lambda a,s:cv2.GaussianBlur(a,(0,0),s);r=g(r,.45)
f1=wi(f0-f0.mean())+f0.mean()
loc=lambda a:a/np.maximum(g(a,12),1)-1
A={'raw film':loc(f0),'after filter':loc(f1)};B=loc(r);ok=cv2.erode(ok,np.ones((9,9)));T={k:[] for k in A}
for yy in range(10,F.shape[0]-60,40):
    for xx in range(10,F.shape[1]-60,40):
        if ok[yy:yy+48,xx:xx+48].mean()<.95:continue
        for k,a in A.items():
            t=a[yy:yy+48,xx:xx+48];s=B[yy-5:yy+53,xx-5:xx+53]
            if s.shape!=(58,58):continue
            c=cv2.matchTemplate(s,t,cv2.TM_CCOEFF_NORMED);j=np.unravel_index(c.argmax(),c.shape);q=s[j[0]:j[0]+48,j[1]:j[1]+48]
            T[k].append((c.max(),t.std()/q.std(),np.sqrt(np.mean((t-q)**2))))
for k,v in T.items():v=np.array(v);print(k,'tiles',len(v),'match %.3f contrast film/phone %.2f difference %.4f'%tuple(np.median(v,0)))
a,b=np.array(T['raw film']),np.array(T['after filter']);print('tiles closer to the phone photo after filter: %d/%d'%((b[:,2]<a[:,2]).sum(),len(a)))
