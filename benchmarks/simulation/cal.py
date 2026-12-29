from simcam import *
from concurrent.futures import ProcessPoolExecutor
e=np.load('e1.npz');fl=e['sd'][640:700,700:790];print('film: wall temporal sd %.2f'%np.median(fl),'face hf ratio %.3f'%CAM[2])
def one(z):
    i,nr,no=z;os.chdir('/home/user/work/prof');y,_=truth(SUB[i]);F,a,b=shoot(y,i,5,nr,no);h=prep.stat(F[2]/255,prep.facebox(CA))[2]
    flat,_,_=shoot_flat(nr,no,i);return h,flat
def shoot_flat(nr,no,i):
    rng=np.random.default_rng(i);fr=[]
    base=88+cv2.GaussianBlur(rng.normal(0,30,(N,N)).astype('f'),(0,0),1.2)
    for _ in range(8):
        u=np.clip(base+rng.normal(0,no,(N,N)),0,255).round().astype(np.uint8);fr.append(cv2.fastNlMeansDenoising(u,None,nr,3,9) if nr>0 else u)
    F=codec(np.array(fr,'f'),30);return np.median(F.std(0)),0,0
if __name__=='__main__':
    with ProcessPoolExecutor(4) as ex:
        for nr in(0,4,8,12):
            for no in(2,5,8):
                r=np.array(list(ex.map(one,[(i,nr,no) for i in range(0,35,5)])));print('NR',nr,'noise',no,'-> face hf %.3f, wall sd %.2f'%tuple(np.median(r,0)))
