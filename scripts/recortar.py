"""python recortar.py pasta [ini-fim,ini-fim (segundos)] -> alpha.mkv (cinza sem perda, quadro n = quadro n de cfr.mp4)
Fora dos intervalos o alfa sai preto. Ler: cv2.VideoCapture(...).read()[1][...,0]"""
import sys,cv2,subprocess as sp,numpy as np,onnxruntime as ort
d=sys.argv[1];c=cv2.VideoCapture(f"{d}/cfr.mp4");fps,W,H=c.get(5),int(c.get(3)),int(c.get(4))
R=[tuple(float(x) for x in p.split("-")) for p in sys.argv[2].split(",")] if len(sys.argv)>2 else [(0,1e9)]
o=ort.SessionOptions();o.intra_op_num_threads=8;s=ort.InferenceSession(f"{d}/models/rvm.onnx",o);Z=[np.zeros((1,1,1,1),np.float32)]*4
ratio=np.array([min(1,512/max(W,H))],np.float32)
def passo(f,r):
  x=cv2.cvtColor(f,cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2,0,1)[None]/255
  q=s.run(None,dict(src=x,r1i=r[0],r2i=r[1],r3i=r[2],r4i=r[3],downsample_ratio=ratio));return q[1][0,0],q[2:]
p=sp.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","gray","-s",f"{W}x{H}","-r",str(fps),"-i","-","-c:v","ffv1","-g","1","-pix_fmt","gray",f"{d}/alpha.mkv"],stdin=sp.PIPE)
n=k=0;r=None;preto=np.zeros((H,W),np.uint8).tobytes()
while 1:
  ok,f=c.read()
  if not ok:break
  if any(a<=n/fps<=b for a,b in R):
    if r is None:
      r=Z
      for _ in range(8):_,r=passo(f,r)  # aquece no primeiro quadro do trecho
    a,r=passo(f,r);p.stdin.write((a*255).astype(np.uint8).tobytes());k+=1
  else:r=None;p.stdin.write(preto)
  n+=1
p.stdin.close();sys.exit(p.wait() or print("quadros",n,"recortados",k))
