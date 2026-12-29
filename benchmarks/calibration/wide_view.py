import sys;sys.path.insert(0,'.')
import numpy as np,cv2,pickle
from rotation_calibration import *
D=[tuple(x[:400] for x in PA[p]) for p in use];z=solve(D,SH).x
R1=cv2.Rodrigues(z[2:5])[0];R2=cv2.Rodrigues(z[17:20])[0];f,a=SH
# one wide view, axes of the middle pose tilted 8 degrees up
W,H=2200,2300;g=850
y,x=np.mgrid[0:H,0:W].astype(float);az=(x-W/2)/g;el=(y-H*.5)/g
v=np.stack([np.cos(el)*np.sin(az),np.sin(el),np.cos(el)*np.cos(az)],-1).reshape(-1,3)
out=np.zeros((H,W,3),np.uint8)
for im,R in((I['up'],R2),(I['down'],R1.T),(I['m36'],np.eye(3))):
    c=v@R.T;q=pix(c,f,a);ok=(c[:,2]>.4)&(q[:,0]>2)&(q[:,0]<1917)&(q[:,1]>2)&(q[:,1]<1077);q[~ok]=-9
    w=cv2.remap(im,q[:,0].reshape(H,W).astype('f'),q[:,1].reshape(H,W).astype('f'),cv2.INTER_LINEAR);k=ok.reshape(H,W);out[k]=w[k]
cv2.imwrite('pan.png',out)
