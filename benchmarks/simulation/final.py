import numpy as np,cv2
z=np.load('/home/user/work/ref/plate.npz');W=np.load('wiener.npz');V=z['v'].astype('f');VC=z['vc'].astype('f');X0,Y0=900,680
fy,fx=np.meshgrid(*[np.fft.fftfreq(n)*2*np.pi for n in(300+80,340+80)],indexing='ij');H=np.minimum(np.interp(np.hypot(fx,fy),W['cen'],W['H'])/W['H'][:2].max(),1)
def wi(a,p=1.):
    q=cv2.copyMakeBorder(a,40,40,40,40,cv2.BORDER_REFLECT);return np.real(np.fft.ifft2(np.fft.fft2(q)*H**p)).astype('f')[40:-40,40:-40]
g=lambda a,s:cv2.GaussianBlur(a,(0,0),s)
rgb=lambda Y,c:np.stack([Y+1.402*c[1],Y-.344136*c[0]-.714136*c[1],Y+1.772*c[0]],-1)
lin=lambda x:(np.clip(x,1,255)/255)**2.2
WIN={'B':(1031,range(1024,1037),[(990,752),(1050,752),(1056,790),(1050,815),(1036,822),(1030,834),(1018,836),(1000,820),(985,800)]),'A':(946,range(944,948),[(985,745),(1050,765),(1058,800),(1048,802),(1046,820),(1020,822),(988,806),(980,790)])}
ROI={'B':{'cheek':(1030,1040,808,816),'dark patch under brim':(1044,1048,796,801),'sideburn':(1026,1029,801,806),'jaw lower':(1020,1029,821,830),'nose side':(1042,1046,808,813)},'A':{'cheek':(1027,1034,798,808),'dark patch under brim':(1040,1045,777,782),'hair before ear':(1021,1024,792,800),'jaw lower':(1025,1036,812,820)}}
B0={}
for n,(r,fr,poly) in WIN.items():
    m=np.zeros((300,340),np.uint8);cv2.fillPoly(m,[np.int32(np.array(poly)-[X0,Y0])],255);t=g(V[r-900],.8);A=[];Ac=[];co=[]
    for k in fr:
        M=np.eye(2,3,dtype='f')
        if k!=r:
            try:c,M=cv2.findTransformECC(t,g(V[k-900],.8),M,cv2.MOTION_EUCLIDEAN,(3,80,1e-5),m,3)
            except cv2.error:continue
            if c<.93:continue
            co.append(c)
        w=lambda q:cv2.warpAffine(q,M,(340,300),flags=cv2.INTER_LANCZOS4|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REFLECT)
        A.append(w(V[k-900]));Ac.append([w(VC[k-900][0]),w(VC[k-900][1])])
    s=g((m>0).astype('f'),2);Y=np.mean(A,0)*s+V[r-900]*(1-s);C=np.mean(Ac,0)*s+VC[r-900]*(1-s)
    print(n,'frames used',len(A),'corr %.3f'%np.median(co))
    F=rgb(wi(Y,.5),C);raw=rgb(V[r-900],VC[r-900]);B0[n]=(raw,F)
    each=[lin(rgb(wi(a),c)) for a,c in zip(A,Ac)]
    med=lambda I,b:np.median(I[b[2]-Y0:b[3]-Y0,b[0]-X0:b[1]-X0].reshape(-1,3),0)
    print('  shadow alone would leave R .68 G .36 B .27')
    for nm,b in ROI[n].items():
        q=np.array([med(I,b)/med(I,ROI[n]['cheek']) for I in each]);print('  %-22s light vs cheek R %.2f G %.2f B %.2f'%(nm,*q.mean(0)),'+-',q.std(0).round(2))
    e=lin(rgb(wi(Y),C))[m>0];print('  darkest 1%% in head = veiling light bound: %s of cheek'%(np.percentile(e,1,0)/med(lin(rgb(wi(Y),C)),ROI[n]['cheek'])).round(2))
# display: same white balance (hat = neutral) and gain for raw and corrected
rows=[]
for n,(raw,F) in B0.items():
    c=(960,735,1080,845) if n=='B' else (960,735,1080,845);x0,y0,x1,y1=c
    hat=np.median(F[(775 if n=='B' else 770)-Y0:(788 if n=='B' else 780)-Y0,(1015 if n=='B' else 1005)-X0:(1035 if n=='B' else 1018)-X0].reshape(-1,3),0);gn=(hat/hat.mean())**-.8
    ims=[]
    for I in(raw,F):
        q=lin(I*gn);q=q*1.9;q=q/(1+q*.45);q=np.clip(q,0,1)**(1/2.2)
        q=q[y0-Y0:y1-Y0,x0-X0:x1-X0][...,::-1];ims.append((np.clip(cv2.resize(q,None,fx=7,fy=7,interpolation=cv2.INTER_LANCZOS4),0,1)*255).astype('u1'))
    for i,tx in zip(ims,('raw film','corrected (real pixels)')):
        s=tx+(' 01:56:37' if n=='B' else ' 01:56:34');cv2.putText(i,s,(12,755),0,.8,(0,0,0),5,16);cv2.putText(i,s,(12,755),0,.8,(255,255,255),2,16)
    rows.append(np.hstack(ims))
cv2.imwrite('final_faces.png',np.vstack(rows))
# un-zoomed view: whole crop at 2x
ims=[]
for n,(raw,F) in B0.items():
    for I in(raw,F):
        q=lin(I*gn)*1.9;q=np.clip(q/(1+q*.45),0,1)**(1/2.2);ims.append((np.clip(cv2.resize(q[...,::-1],None,fx=2.4,fy=2.4,interpolation=cv2.INTER_CUBIC),0,1)*255).astype('u1'))
cv2.imwrite('final_wide.png',np.vstack([np.hstack(ims[:2]),np.hstack(ims[2:])]))
