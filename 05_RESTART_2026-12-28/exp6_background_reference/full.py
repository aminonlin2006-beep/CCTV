from norm import *
G=grab(2300,2470);p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w*4}x{h*2}','-r','8','-i','-','-r','24','-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart','full_raw_vs_normalised.mp4'],stdin=subprocess.PIPE)
C=[]
for i,f in enumerate(G):
    n=2300+i;a=(R(f,2)[...,::-1]*255).astype(np.uint8);b=(norm(f,2)[...,::-1]*255).astype(np.uint8);v=np.hstack([a,b]).copy();cv2.putText(v,f'frame {n}',(w*2+10,h*2-14),0,.7,(0,0,255),2);p.stdin.write(v.tobytes())
    if n in(2334,2342,2347,2358,2366,2374,2398,2406,2430):C.append(cv2.putText(b[120:480,240:660].copy(),str(n),(6,22),0,.7,(0,0,255),2))
p.stdin.close();p.wait();cv2.imwrite('nine_normalised.png',np.vstack([np.hstack(C[i:i+3]) for i in(0,3,6)]));print(len(G),len(C))
