"""Mortar joints -> wall coordinate system (unit = 1 block length, 1 course height). Joint ends read by eye on the 4x clean plate."""
import cv2,numpy as np
J=[(0,0,32,21,22,72),(1,0,137,40,127,88),(2,0,235,60,226,111),(3,0,328,80,321,123),(2.5,1,274,128,264,175),(3.5,1,364,142,355,189),(0,2,15,146,5,193),(1,2,118,165,109,214),(2,2,219,180,210,226),(.5,3,51,213,43,262),(1.5,3,151,231,143,275),(1,4,83,278,75,327)]
A=np.float64([[u,v] for u,v,*_ in J]+[[u,v+1] for u,v,*_ in J]);B=np.float64([[a,b] for _,_,a,b,*_ in J]+[[c,d] for *_,c,d in J])
H,_=cv2.findHomography(A,B);P=lambda q,H=H:cv2.perspectiveTransform(np.float64(q).reshape(-1,1,2),H)[:,0]
e=np.hypot(*(P(A)-B).T);print('fit residual px rms %.2f max %.2f'%(np.sqrt((e**2).mean()),e.max()))
L=[]
for i in range(len(J)):                       # leave-one-joint-out
    k=np.array([j not in(i,i+len(J)) for j in range(len(A))]);h,_=cv2.findHomography(A[k],B[k]);L+=list(np.hypot(*(P(A[~k],h)-B[~k]).T))
print('leave-one-out px median %.2f max %.2f'%(np.median(L),max(L)))
I=np.linalg.inv(H);c=np.array([[235,155]]);d=P(P(c,I)+[[1,0]])-c,P(P(c,I)+[[0,1]])-c;print('near head: block length %.1f px, course %.1f px'%(np.hypot(*d[0][0]),np.hypot(*d[1][0])))
im=cv2.imread('win_2342_light.png');s=4;o=np.array([130,70])
W=cv2.imread('plate.png');W=cv2.resize(W,None,fx=2,fy=2)
def ln(img,a,b,off,sc,col):q=((P([a,b])-off)*sc).round().astype(int);cv2.line(img,tuple(map(int,q[0])),tuple(map(int,q[1])),col,1,cv2.LINE_AA)
for img,off in((im,o),(W,np.array([0,0]))):
    for v in range(0,7):ln(img,(-1,v),(5,v),off,4,(0,255,255))
    for v in range(0,6):
        for u in np.arange(-1,5)+(.5 if v%2 else 0):ln(img,(u,v),(u,v+1),off,4,(0,255,255))
cv2.imwrite('grid.png',W);cv2.imwrite('grid_person.png',im)
