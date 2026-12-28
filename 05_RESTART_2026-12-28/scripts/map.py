import subprocess,numpy as np
import os;C=os.environ.get('CCTV_REPO','/home/user/CCTV')+'/CLIPS/'
def rd(p,vf,w,h):
    b=subprocess.run(['ffmpeg','-v','error','-i',C+p,'-vf',vf,'-vsync','0','-f','rawvideo','-pix_fmt','bgr24','-'],capture_output=True).stdout
    return np.frombuffer(b,np.uint8).reshape(-1,h,w,3).astype(int)
a='cam3_01-56-32_to_41_orig_hevc_audio.mp4';c='cam3_01-50-19_to_24_orig_hevc_audio.mp4'
for clip,cr,(x,y,w,h),f0 in [(a,'cam3_f02343_2353_nose_eye_lossless.mkv',(910,695,190,170),2343),(a,'cam3_f02428_2438_ear_sideburn_lossless.mkv',(915,695,190,170),2428),(c,'cam3_f00526_534_nose_hand_lossless.mkv',(1410,860,280,220),526)]:
    A=rd(clip,f'format=bgr24,crop={w}:{h}:{x}:{y}',w,h);B=rd(cr,'null',w,h);print(clip,len(A),len(B))
    for k in(0,len(B)//2,len(B)-1):
        d=np.abs(A-B[k]).mean((1,2,3));o=np.argsort(d)[:3]
        print(f0+k,[(int(i),round(float(d[i]),3)) for i in o],'offset',f0+k-int(o[0]))
