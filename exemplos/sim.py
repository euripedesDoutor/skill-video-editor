# simulação de fluido 2D (fogo) guiada pela mão rastreada -> fire.npy (T por quadro) + hand.npy
import numpy as np,cv2,json
from scipy.fft import dctn,idctn
from scipy.ndimage import gaussian_filter1d
W,H=640,360;K=W/848
T=json.load(open("track.json"));F0,F1=712,868
P=np.full((F1-F0,2),np.nan);last=None
for n in range(F0,F1):
  if n>=833:break
  best=None
  for q in T[n]['h']:
    q=np.array(q);c=q[[0,5,9,13,17]].mean(0)*.55+q[9]*.45
    if c[0]<470:continue
    d=0 if last is None else np.hypot(*(c-last))
    if best is None or d<best[0]:best=(d,c)
  if best:P[n-F0]=best[1];last=best[1]
ok=~np.isnan(P[:,0]);x=np.arange(len(P));print("rastreados",ok.sum(),"até",x[ok].max()+F0)
P=np.stack([gaussian_filter1d(np.interp(x,x[ok],P[ok,i]),1.0) for i in(0,1)],1);np.save("hand.npy",P)
yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
ky=2*np.cos(np.pi*np.arange(H)/H)-2;kx=2*np.cos(np.pi*np.arange(W)/W)-2;L=ky[:,None]+kx[None];L[0,0]=1
rng=np.random.default_rng(4)
def noise(s):return cv2.resize(rng.standard_normal((H//s+2,W//s+2)).astype(np.float32),(W,H),interpolation=cv2.INTER_CUBIC)
adv=lambda f,u,v,dt:cv2.remap(f,xx-u*dt,yy-v*dt,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
def mac(f,u,v,dt):
  a=adv(f,u,v,dt);b=adv(a,u,v,-dt);r=a+.5*(f-b)
  m=cv2.dilate(a,np.ones((3,3)));n=cv2.erode(a,np.ones((3,3)));return np.clip(r,n,m)
u=np.zeros((H,W),np.float32);v=u.copy();t=u.copy();O=[];S=4;dt=1/S
psi=noise(14);psi2=noise(14)
for i in range(F1-F0):
  n=i+F0
  on=np.clip((n-716)/9,0,1)*np.clip((834-n)/7,0,1)
  boost=1+1.1*np.exp(-((n-720)/4.5)**2)
  hx,hy=P[i]*K;vx,vy=((P[i]-P[i-1])*K if i else (0,0))
  for s in range(S):
    a=(s+1)/S;cx=hx-vx*(1-a);cy=hy-vy*(1-a)
    if s%2==0:psi=.8*psi+.6*noise(12)
    d=((xx-cx)/33)**2+((yy-cy+13)/16)**2
    src=np.exp(-d*1.4)*np.clip(.72+.5*psi,0,1.5)*on
    t=np.maximum(t,np.clip(src*1.45*boost,0,1.7))
    k=np.exp(-d)*.35*on;u+=(vx*.7-u)*k;v+=(vy*.7-2-v)*k
    v-=t*2.0*dt*boost**.5
    # turbulência + confinamento de vorticidade
    w=cv2.Sobel(v,-1,1,0,scale=.125)-cv2.Sobel(u,-1,0,1,scale=.125);m=np.abs(w)
    gx=cv2.Sobel(m,-1,1,0);gy=cv2.Sobel(m,-1,0,1);g=np.sqrt(gx*gx+gy*gy)+1e-4
    u+=.32*gy/g*w*dt*2;v-=.32*gx/g*w*dt*2
    tm=np.clip(t,0,1);u+=cv2.Sobel(psi,-1,0,1)*tm*.55*dt;v-=cv2.Sobel(psi,-1,1,0)*tm*.55*dt
    u,v=adv(u,u,v,dt),adv(v,u,v,dt)
    dv=np.zeros_like(u);dv[:,1:-1]=(u[:,2:]-u[:,:-2])/2;dv[1:-1]+=(v[2:]-v[:-2])/2;dv-=np.clip(t-.15,0,1)*.13
    p=idctn(dctn(dv,type=2)/L,type=2).astype(np.float32)
    u[:,1:-1]-=(p[:,2:]-p[:,:-2])/2;v[1:-1]-=(p[2:]-p[:-2])/2
    u*=.992;v*=.992
    t=mac(t,u,v,dt);t=np.clip(t-dt*(1+3.5*(n>=830))*(.043+.055*(1-np.clip(t,0,1))),0,None)
  O.append(t.astype(np.float16))
O=np.stack(O);np.save("fire.npy",O)
def ramp(t):
  t=np.clip(t,0,1.4)[...,None]
  return np.concatenate([np.clip((t-.62)/.8,0,1)**1.6*.75,np.clip((t-.2)/.85,0,1)**1.35,np.clip((t-.04)/.5,0,1)**1.2],-1)
c=cv2.VideoCapture("cfr.mp4");o=[]
for n in(717,720,724,732,745,760,772,777,790,810,828,833,837,842,850,860):
  c.set(1,n);f=c.read()[1]/255.;b=ramp(cv2.resize(O[n-F0].astype(np.float32),(848,478),interpolation=cv2.INTER_CUBIC))
  o.append(((1-(1-f)*(1-b))*255).astype(np.uint8))
cv2.imwrite("fire.jpg",cv2.resize(np.vstack([np.hstack(o[i:i+4]) for i in range(0,16,4)]),None,fx=.6,fy=.6))
print([round(float(z.sum()),0) for z in O[::8].astype(np.float32)])
