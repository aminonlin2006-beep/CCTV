import numpy as np,cv2
exec(open('s3.py').read().split("S={982")[0])
Lt=np.load('light.npz');L=Lt['L'];P=Lt['P'];g=lambda a,s:cv2.GaussianBlur(np.asarray(a,'f'),(0,0),s)
print('camera',C.round(2),'lamp',L.round(2))
# face geometry, frame 1031 (hat top P[4]); face ~0.13 m lower
fc=P[4]+[0,.15,0];v=L-fc;D=np.linalg.norm(v);v/=D
print('lamp-face distance %.2f m, elevation of lamp above face %.0f deg (wall frame y down)'%(D,np.degrees(np.arcsin(-v[1]))))
for n,N in(('cheek facing camera',(C-fc)/np.linalg.norm(C-fc)),('front of face (looking right)',np.array([1,0,0.])),('under nose/chin',np.array([0,1.,0])),('forehead under brim',np.array([.9,0,-.43]))):print('  lamp incidence cos on',n,'%.2f'%max(0,N@v))
# cable shadow on wall: residual of wall light after smooth fit, blue and green
m=np.zeros((1080,1920),np.uint8);cv2.fillPoly(m,[np.array([[560,625],[1000,715],[1200,765],[1130,840],[985,850],[950,960],[560,940]])],1);cv2.circle(m,(900,752),55,0,-1);cv2.line(m,(930,760),(1140,865),0,34)
ys,xs=np.nonzero(m);B=lin(cv2.medianBlur(np.clip(W[...,2],0,255).astype('u1'),31).astype(float));x,y=(xs-850)/300,(ys-790)/200
A=np.stack([x**i*y**j for i in range(3) for j in range(3-i)],1);c=np.linalg.lstsq(A,B[ys,xs],rcond=None)[0];r=B[ys,xs]/(A@c)-1
print('wall light residual after smooth quadratic: sd %.1f%%, p1 %.1f%%, p99 %.1f%%'%(100*r.std(),*100*np.percentile(r,[1,99])))
for s in range(560,1200,80):
    k=(xs>=s)&(xs<s+80);print('  x',s,'%.1f%%'%(100*r[k].mean()),end='')
print();q=np.zeros((1080,1920),'f');q[ys,xs]=r;cv2.imwrite('resid.png',np.clip(128+q[600:960,540:1220]*600,0,255))
# penumbra of a cable, bulb 6 cm
for d in(.02,.03,.05):
    print('cable %.0f cm:'%(d*100),[ 'at %.1f m from lamp: full-shadow length %.2f m, max light loss on wall %.0f%%'%(s,(s*d/(.06-d) if d<.06 else 99),100*min(1,(d*D/s)/(.06*(D-s)/s+1e-9) if d*D/s<.06*(D-s)/s else 1)) for s in(.3,1.,2.)])
