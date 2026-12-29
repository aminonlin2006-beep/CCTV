import numpy as np,cv2,sys,os,io,contextlib
from scipy.optimize import least_squares
sys.path.insert(0,'/home/user/work/calib');cwd=os.getcwd();os.chdir('/home/user/work/calib')
with contextlib.redirect_stdout(io.StringIO()):
    from sc2 import ray,pix,SH
    ns={};exec(open('cal.py').read().split("def proj")[0],ns)
os.chdir(cwd);P,Q=ns['P'],ns['Q'];f,a=SH;BX,BY=.41,.234
n=ray(Q,f,a);n=n[:,:2]/n[:,2:]
X=np.c_[(P[:,0]-2)*BX,(P[:,1]-3)*BY,np.zeros(len(P))]
def e(q):
    Y=X@cv2.Rodrigues(q[:3])[0].T+q[3:6];return ((Y[:,:2]/Y[:,2:]-n)*f).ravel()
t=least_squares(e,[0,0,.2,0,1,5.],loss='soft_l1');R=cv2.Rodrigues(t.x[:3])[0];T=t.x[3:6];C=-R.T@T
if C[2]>0:pass
print('wall joints',len(P),'rms %.1f px'%np.sqrt((e(t.x)**2).mean()),'camera in wall frame (m): x %.2f y(down) %.2f dist %.2f'%tuple(C))
np.savez('geo.npz',R=R,T=T,C=C,f=f,a=a)
