import cv2,csv,hashlib,numpy as np
w=csv.writer(open('frames_cam3.csv','w'));w.writerow('window,frame,utc_nominal,clip_index,pict_type,packet_bytes,laplacian_var_head,mean_abs_diff_prev_head,crop_xywh_in_1080p,crop_png_sha256'.split(','))
for p,o,a,b,base,cr,hd,cl in[('c55',2245,2326,2446,'01:55:00','880 660 260 240',(100,85,85,85),'cam3_01-56-32_to_41'),('c50',419,526,545,'01:50:00','1400 760 520 320',(200,150,170,160),'cam3_01-50-19_to_24')]:
    T=[l.strip().strip(',').split(',') for l in open(cl+'.frames') if l.strip()];pr=None
    for f in range(a,b):
        q=f'raw/{p}_f{f:05d}.png';g=cv2.cvtColor(cv2.imread(q),6)
        x,y,ww,h=hd;g=g[y:y+h,x:x+ww].astype(float);d='' if pr is None else round(float(np.abs(g-pr).mean()),2);pr=g
        m,s=divmod(f/25,60);t=f"{base[:3]}{int(base[3:5])+int(m):02d}:{s:05.2f}"
        w.writerow([p,f,t,f-o,T[f-o][1],T[f-o][0],round(cv2.Laplacian(g,6).var(),1),d,cr,hashlib.sha256(open(q,'rb').read()).hexdigest()[:16]])
