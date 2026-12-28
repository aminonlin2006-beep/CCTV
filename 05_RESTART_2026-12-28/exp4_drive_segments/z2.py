import cv2,numpy as np
# frame -> head pos from sheet I (tile 480x422, crop 500x440 @600,640; scale 1.0417)
c=cv2.VideoCapture('cam7_0145_01.mkv');F={};i=0
while i<=604:
    ok,im=c.read()
    if i>=556: F[i]=im
    i+=1
import csv
rows=[];fr=list(range(558,602,4))+[603]
for n in fr:
    # locate brightest cap blob near expected track
    t=(n-562)/24; x0=int(745+t*10); y0=int(700+t*13)
    g=cv2.GaussianBlur(cv2.cvtColor(F[n],6),(9,9),0)
    x1,y1=max(690,x0-50),max(660,y0-45)
    _,v,_,p=cv2.minMaxLoc(g[y1:y1+90,x1:x1+110]);cx,cy=x1+p[0],y1+p[1]
    r=F[n][cy-25:cy+45,cx-35:cx+35]
    r=cv2.normalize(r,None,0,255,cv2.NORM_MINMAX);r=cv2.resize(r,(560,560),interpolation=cv2.INTER_CUBIC)
    cv2.putText(r,f'f{n} ({cx},{cy}) 8x',(6,22),0,.6,(255,255,255),2);rows.append(r)
cv2.imwrite('sheets/Z2.png',np.vstack([np.hstack(rows[k:k+4]) for k in(0,4,8)]))
cv2.imwrite('sheets/f586_full.png',F[586])
