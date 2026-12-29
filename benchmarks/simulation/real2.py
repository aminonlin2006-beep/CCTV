# tune filter strength on the phone photo, leave-one-tile-out
src=open('real.py').read().split("A={'raw film'")[0];exec(src)
B=loc(r);ok=cv2.erode(ok,np.ones((9,9)));H0=np.interp(w,W['cen'],W['H'])/W['H'][:2].max()
ps=[0,.2,.35,.5,.65,.8,1.];E=[];C=[];K=[]
for p in ps:
    a=loc(np.real(np.fft.ifft2(np.fft.fft2(f0-f0.mean())*np.minimum(H0,1)**p)).astype('f')+f0.mean());e=[];c_=[];k_=[]
    for yy in range(10,F.shape[0]-60,40):
        for xx in range(10,F.shape[1]-60,40):
            if ok[yy:yy+48,xx:xx+48].mean()<.95:continue
            t=a[yy:yy+48,xx:xx+48];s=B[yy-5:yy+53,xx-5:xx+53]
            if s.shape!=(58,58):continue
            c=cv2.matchTemplate(s,t,cv2.TM_CCOEFF_NORMED);j=np.unravel_index(c.argmax(),c.shape);q=s[j[0]:j[0]+48,j[1]:j[1]+48]
            e.append(np.sqrt(np.mean((t-q)**2)));c_.append(c.max());k_.append(t.std()/q.std())
    E.append(e);C.append(c_);K.append(k_)
E,C,K=map(np.array,(E,C,K));n=E.shape[1]
for i,p in enumerate(ps):print('power',p,'diff %.4f match %.3f contrast %.2f'%(np.median(E[i]),np.median(C[i]),np.median(K[i])),'better than raw %d/%d'%((E[i]<E[0]).sum(),n))
ch=[int(np.median(np.delete(E,i,1),1).argmin()) for i in range(n)];print('LOO choice',[ps[c] for c in ch],'held-out diff %.4f raw %.4f'%(np.median([E[c,i] for i,c in enumerate(ch)]),np.median(E[0])))
