from yuv import *
for seg,a,b,box,n in(('cam3_0155_01',930,954,(660,960,830,1130),'01:56 crop'),('cam3_0150_00',535,548,(880,1080,1500,1800),'01:50 crop')):
    F=load(seg,a,b);Y=np.stack([f[0] for f in F]);k=Y[:,box[0]:box[1],box[2]:box[3]]
    print(seg,'whole: <16 %.2f%% >235 %.2f%%'%((Y<16).mean()*100,(Y>235).mean()*100),'|',n,'<16 %.2f%%, >235 %.2f%%'%((k<16).mean()*100,(k>235).mean()*100),'pcts',np.percentile(k,[.1,1,5,50,99]))
    h=np.bincount(Y.ravel(),minlength=256);print(' hist 0..20',(h[:21]/h.sum()*1e4).round(1).tolist())
F=load('cam3_0155_01',936,954)
o=[]
for i in(0,3,6,9,12,15,18):
    y,u,v=F[i];o.append(np.vstack([np.clip(rgb(y,u,v,930,700,130,130,3,fl),0,1) for fl in(False,True)]))
cv2.imwrite('cmp.png',np.hstack(o)[...,::-1]*255)
