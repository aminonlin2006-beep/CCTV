import subprocess,sys,numpy as np
n=sys.argv[1];W,H=480,270
p=subprocess.Popen(['ffmpeg','-v','quiet','-threads','1','-i',n+'.mkv','-vf',f'scale={W}:{H}:flags=area,format=gray','-fps_mode','passthrough','-f','rawvideo','-'],stdout=subprocess.PIPE)
F=[]
while len(b:=p.stdout.read(W*H))==W*H: F.append(np.frombuffer(b,np.uint8).reshape(H,W))
F=np.stack(F);F=F[:,20:240].astype(np.int16)
# local block motion vs 5 frames earlier: max 16x16 block mean
d=np.abs(F[5:]-F[:-5])[:, :208].reshape(len(F)-5,13,16,30,16).mean((2,4))
m=np.r_[np.zeros(5),d.reshape(len(d),-1).max(1)]
np.save(n+'_m.npy',m)
t=np.where(m>6)[0];seg=[]
for i in t:
    if seg and i-seg[-1][1]<=15: seg[-1][1]=i
    else: seg.append([i,i])
print(n,len(F),'median %.1f'%np.median(m),'active:',[(int(a),int(b),round(float(m[a:b+1].max()))) for a,b in seg if b-a>=2])
