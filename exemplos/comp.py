import numpy as np,cv2,json,sys
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import LinearNDInterpolator
cv2.setNumThreads(1)
OW,OH=1920,1080;S=OW/848;FPS=30;N=1027;F0,F1=712,868
A=np.load("alpha.npy",mmap_mode="r");FIRE=np.load("fire.npy",mmap_mode="r");HP=np.load("hand.npy");TR=json.load(open("track.json"));G=np.load("wb.npy")
sm=lambda x:np.clip(x,0,1)**2*(3-2*np.clip(x,0,1))
back=lambda x:1+2.2*(np.clip(x,0,1)-1)**3+1.2*(np.clip(x,0,1)-1)**2
font=lambda z:ImageFont.truetype("models/Anton.ttf",z)
WH,YE,BL,RD,OR=(255,255,255),(255,214,10),(70,150,255),(255,70,60),(255,140,30)
R='''Tá, 0|esse .26|provavelmente .36/é .72|um .78|dos .86|maiores .92|testes 1.28/que 3.0|eu 3.1|já 3.36/fiz 4.7|com 4.98|o 5.14|GPT-6.3 5.2|Astra 5.9
Eu 6.75|vou 7.02|pedir 7.12|pra 7.24|ele 7.34/editar 7.46|esse 7.6|vídeo 7.74/colocar 8.14|legenda* 8.46|dinâmica* 8.88/colocar 9.86|coisa 10.44|atrás 10.82/texto* 11.24|atrás* 11.4|de* 11.6|mim* 11.78
E 13.45|eu 13.8|vou 14.04|pedir 14.12/pra 14.24|ele 14.34|me 14.4|colocar 14.5/com 14.66|uma 14.82|camisa 14.88/do 15.08|Cruzeiro^ 15.18
Eu 16.1|tô 16.36|com 16.42|a 16.52|camisa 16.56/do 16.74|Flamengo~ 16.88|agora 17.18/mas 17.66|no 18.16|vídeo 18.42/se 18.96|tudo 19.16|der 19.32|certo 19.46/eu 19.72|vou 19.78|estar 19.84/com 19.92|a 20.04|camisa 20.16|do 20.34|Cruzeiro^ 20.46
Eu 21.55|vou 21.78|pedir 21.86|pra 21.98|ele 22.06/colocar, 22.14|mano, 22.52|sei 22.86|lá 23.02/bota 23.26|um 23.46|efeito 23.54|de 23.74|FOGO! 23.9/aqui 24.14|na 24.26|minha 24.32|mão 24.44/que 25.02|me 25.18|ilumina! 25.28|e 25.7|tal 25.82/faz 26.2|o 26.56|meu 26.62|favor 26.7/Obrigado 27.6
Eu 28.46|não 28.68|faço 28.74|ideia 28.9/se 29.06|isso 29.2|vai 29.26|dar 29.34|certo 29.42/só 30.0|espero 30.14|que 30.34|tenha 30.42/uma 30.5|edição* 30.58|muito* 30.96|pica* 31.38/esse 31.78|vídeo 31.94/e 32.2|eu 32.5|espero 32.6|que 32.96/dê* 33.16|certo* 33.38'''
GR=[]
for g in R.replace("\n","/").split("/"):
  w=[]
  for q in g.split("|"):
    x,t=q.rsplit(" ",1);m=x[-1];col={"*":YE,"^":BL,"~":RD,"!":OR}.get(m);w.append((x.rstrip("*^~!").upper(),float(t),col))
  GR.append(w)
def spr(txt,z,col,st):
  f=font(z);l,t,r,b=f.getbbox(txt);p=34
  im=Image.new("RGBA",(r-l+2*p,int(z*1.62)+2*p));sh=Image.new("L",im.size)
  ImageDraw.Draw(sh).text((p-l,p+8),txt,font=f,fill=210,stroke_width=st)
  im.putalpha(Image.fromarray(cv2.GaussianBlur(np.array(sh),(0,0),9)))
  ImageDraw.Draw(im).text((p-l,p),txt,font=f,fill=col+(255,),stroke_width=st,stroke_fill=(12,12,16,255));return np.array(im).astype(np.float32)/255,r-l
def paste(o,im,cx,cy,sc=1.,al=1.):
  h,w=im.shape[:2];x0=cx-w*sc/2;y0=cy-h*sc/2
  a,b=int(np.floor(y0)),int(np.floor(x0));H=int(h*sc)+3;W=int(w*sc)+3
  a2,b2=max(a,0),max(b,0);e,g=min(a+H,o.shape[0]),min(b+W,o.shape[1])
  if e<=a2 or g<=b2:return
  pm=im.copy();pm[...,:3]*=pm[...,3:]
  q=cv2.warpAffine(pm,np.float32([[sc,0,x0-b2],[0,sc,y0-a2]]),(g-b2,e-a2),flags=cv2.INTER_LINEAR)
  o[a2:e,b2:g]=o[a2:e,b2:g]*(1-q[...,3:]*al)+q[...,2::-1]*al
CAP=[]
for i,g in enumerate(GR):
  end=min(GR[i+1][0][1] if i+1<len(GR) else 34.3,g[-1][1]+1.1);z=92
  if any(c for _,_,c in g):z=104
  sp=26;L=[spr(t,z,c or WH,7)for t,_,c in g];H=[spr(t,z,c or YE,7)for t,_,c in g];tot=sum(x[1] for x in L)+sp*(len(g)-1);x=OW/2-tot/2;P=[]
  for l in L:P.append(x+l[1]/2);x+=l[1]+sp
  CAP.append((g,end,L,H,P))
def captions(o,t):
  for g,end,L,H,P in CAP:
    if g[0][1]<=t<end:
      for k,(w,s,c) in enumerate(g):
        if t<s-1e-6:continue
        nx=g[k+1][1] if k+1<len(g) else end;e=(t-s+1/30)/.17;act=t<nx
        sc=back(e) if e<1 else 1.;sc*=1.03 if act and c is None else 1.
        paste(o,(H if act else L)[k][0],P[k],955+14*(1-min(e,1)),max(sc,.3),min(1,e*2))
def big(txt,w,col):
  z=100;f=font(z);l,t,r,b=f.getbbox(txt);z=int(z*w/(r-l));f=font(z);l,t,r,b=f.getbbox(txt);p=50
  im=Image.new("L",(r-l+2*p,b-t+2*p));ImageDraw.Draw(im).text((p-l,p-t),txt,font=f,fill=255);m=np.array(im).astype(np.float32)/255
  sh=np.roll(cv2.GaussianBlur(m,(0,0),16),(12,10),(0,1))*.55
  a=m+(1-m)*sh;rgb=np.array(col,np.float32)/255*(m/np.maximum(a,1e-3))[...,None];return np.dstack([rgb,a])
B1=big("TEXTO",620,(250,250,250));B2=big("ATRÁS",800,(250,250,250));B3=big("DE MIM",640,YE)
BT=[(B1,345,225,11.24,-1),(B2,1440,225,11.4,1),(B3,1530,600,11.6,1)];BO=13.3
def behind(o,t):
  for im,x,y,s,d in BT:
    s-=.05;
    if t<s or t>BO+.3:continue
    e=sm((t-s)/.28);q=sm((t-BO)/.3);bx=x-d*0+d*(1-e)*500+d*q*900+d*(t-s)*7
    k=int((1-e)*60)
    paste(o,im,bx,y,1+.05*(1-back((t-s)/.35)),.96*min(1,(t-s)/.1))
def ramp(t):
  t=np.clip(t,0,1.4)[...,None]
  return np.concatenate([np.clip((t-.62)/.7,0,1)**1.5*.72,np.clip((t-.12)/1.0,0,1)**1.35*.97,np.clip((t-.03)/.45,0,1)**1.1],-1)
EN=np.array([float(np.clip(FIRE[i].astype(np.float32),0,1.2).sum()) for i in range(F1-F0)]);EN/=np.percentile(EN,80);EN=np.clip(gaussian_filter1d(EN,1.0),0,1.2)
fl=np.random.default_rng(1).standard_normal(F1-F0);FL=EN*(1+.10*gaussian_filter1d(fl,.8)/.5)
yy,xx=np.mgrid[0:478,0:848].astype(np.float32)
FACES=[np.array(x['f'],np.float32) if x['f'] else None for x in TR]
def fpts(n):
  q=[(FACES[k],w) for k,w in((n-1,.25),(n,.5),(n+1,.25)) if FACES[k] is not None];return sum(a*w for a,w in q)/sum(w for _,w in q)
def light(n,a):
  i=n-F0;T=np.clip(FIRE[i].astype(np.float32),0,1.2);m=T.sum()+1e-3
  h,w=T.shape;lx=(T.sum(0)*np.arange(w)).sum()/m*848/w;ly=(T.sum(1)*np.arange(h)).sum()/m*478/h
  if m<30:lx,ly=HP[i]
  # corpo: volume "inflado" a partir do recorte; rosto: malha 3D dos marcos faciais
  z=cv2.GaussianBlur(a,(0,0),22)*60+cv2.GaussianBlur(a,(0,0),7)*14
  p=fpts(n);x0,y0=np.floor(p[:,:2].min(0)).astype(int);x1,y1=np.ceil(p[:,:2].max(0)).astype(int);y0=max(y0,0);x0=max(x0,0)
  st=2;gx,gy=np.meshgrid(np.arange(x0,x1,st),np.arange(y0,y1,st));fz=-LinearNDInterpolator(p[:,:2],p[:,2])(gx,gy)
  M=(~np.isnan(fz)).astype(np.float32);fz=np.where(M>0,fz,np.nanmin(fz)).astype(np.float32)
  k=cv2.GaussianBlur(M,(0,0),3)+1e-3;fz=cv2.GaussianBlur(fz*M,(0,0),3.2)/np.maximum(cv2.GaussianBlur(M,(0,0),3.2),1e-3)
  dfx=cv2.Sobel(fz,-1,1,0,scale=.125)/st;dfy=cv2.Sobel(fz,-1,0,1,scale=.125)/st
  dx=cv2.Sobel(z,-1,1,0,scale=.125);dy=cv2.Sobel(z,-1,0,1,scale=.125)
  W=(x1-x0,y1-y0);rs=lambda q:cv2.resize(q,W)
  wm=np.zeros_like(a);er=cv2.erode(M,np.ones((5,5)));wm[y0:y1,x0:x1]=cv2.GaussianBlur(rs(er),(0,0),5)
  X=np.zeros_like(a);Y=X.copy();X[y0:y1,x0:x1]=np.clip(rs(dfx),-1.1,1.1);Y[y0:y1,x0:x1]=np.clip(rs(dfy),-1.1,1.1)
  dx=dx*(1-wm)+X*wm;dy=dy*(1-wm)+Y*wm
  nz=1/np.sqrt(dx*dx+dy*dy+1);nx,ny=-dx*nz,-dy*nz
  vx,vy,vz=lx-xx,ly-yy,110-z*.5;d=np.sqrt(vx*vx+vy*vy+vz*vz)
  lam=np.clip((nx*vx+ny*vy+nz*vz)/d*.60+.40,0,1)
  body=lam**1.15*np.minimum((330/d)**1.25,1.35)
  d2=np.sqrt(vx*vx+vy*vy+150**2);wall=.26*(190/d2)**1.8
  return (body*np.clip(a*1.6-.6,0,1)+wall*(1-a))*FL[i]
def frame(n,f):
  t=n/FPS;f=f.astype(np.float32)/255;a=A[n].astype(np.float32)/255
  f=np.clip(f*G[n],0,1);li=None
  if F0<=n<F1:
    i=n-F0;L=cv2.GaussianBlur(light(n,a),(0,0),1.2);amb=1-.52*min(1,EN[i]);lin=f**2.2
    lin=lin*amb+(lin*3.0+.006)*L[...,None]*np.array([.10,.42,1.],np.float32);f=lin
    mx=f.max(2,keepdims=True)+1e-5;f=np.clip(f*np.where(mx>.75,.75+.25*np.tanh((mx-.75)/.25),mx)/mx,0,1)**(1/2.2)
  o=cv2.resize(f,(OW,1082),interpolation=cv2.INTER_CUBIC)[1:1081]
  bl=cv2.GaussianBlur(o,(0,0),1.6);o=o+.35*(o-bl);o=np.clip(o,0,1);o=o+.10*(o-.5)*(1-np.abs(2*o-1));o=np.clip(o,0,1)
  if 11.15<t<BO+.35:
    m=a.copy();
    for q in TR[n]['h']:
      q=np.array(q,np.float32);hm=np.zeros_like(a);cv2.fillConvexPoly(hm,cv2.convexHull(q).astype(np.int32),1)
      hm=cv2.GaussianBlur(cv2.dilate(hm,np.ones((9,9))),(0,0),5);m=np.where(hm>.05,np.maximum(m,np.minimum(1,m*2.6)*hm),m)
    m=cv2.resize(m,(OW,1082),interpolation=cv2.INTER_CUBIC)[1:1081];m=sm((m-.06)/.86)[...,None];u=o.copy();behind(u,t);o=u*(1-m)+o*m
  if F0<=n<F1:
    T=cv2.resize(FIRE[n-F0].astype(np.float32),(OW,OH),interpolation=cv2.INTER_CUBIC);b=ramp(T)
    m=cv2.resize(a,(OW,1082))[1:1081];hx,hy=HP[n-F0]*S;Y,Xx=np.ogrid[0:OH,0:OW]
    near=np.exp(-(((Xx-hx)/190)**2+((Y-hy+60)/150)**2)**2);occ=(1-.64*np.clip(m*1.1,0,1)*near)[...,None]
    sml=cv2.resize(b,(480,270),interpolation=cv2.INTER_AREA);gl=cv2.resize(.22*cv2.GaussianBlur(sml,(0,0),5)+.24*cv2.GaussianBlur(sml,(0,0),20)+.2*cv2.GaussianBlur(sml,(0,0),50),(OW,OH))*np.array([.45,.8,1.],np.float32)
    soft=.65*b+.35*cv2.GaussianBlur(b,(0,0),3)
    o=o*(1-.80*sm((T-.04)/.8)[...,None]*occ**3);o=1-(1-o)*(1-np.clip(soft*occ,0,1))*(1-np.clip(gl,0,.9))
    embers(o,n)
  # zoom suave nos momentos de ênfase
  z=1+.045*sm((t-23.9)/.5)*(1-sm((t-27.5)/.5))+.06*sm((t-30.96)/.18)*(1-sm((t-31.9)/.3))
  if z>1.0005:
    cx,cy=OW*.5,OH*.35;o=cv2.warpAffine(o,np.float32([[z,0,cx-z*cx],[0,z,cy-z*cy]]),(OW,OH),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
  captions(o,t);return (np.clip(o,0,1)*255+.5).astype(np.uint8)
rg=np.random.default_rng(7);EM=[]
for n in range(718,834):
  for _ in range(6 if n<724 else rg.poisson(1.1)):EM.append((n,rg.normal(0,34),rg.uniform(-9,-4)*(1.5 if n<724 else 1),rg.normal(0,1.3 if n>=724 else 5),rg.integers(12,34),rg.uniform(0,6.3),rg.uniform(1.2,2.8)))
def embers(o,n):
  l=np.zeros((OH,OW,3),np.float32);k=0
  for b,x,vy,vx,L,ph,r in EM:
    g=n-b
    if 0<=g<L:
      hx,hy=HP[b-F0]*S
      pos=lambda g:(hx+x+vx*g+12*np.sin(ph+g*.3),hy-60+vy*g-.05*g*g)
      p,q=pos(g),pos(g-.7);f=(1-g/L);c=(.12*f,.5*f+.1,1.*min(1,f*1.6))
      cv2.line(l,tuple(int(v*8) for v in p),tuple(int(v*8) for v in q),c,max(1,int(r)),cv2.LINE_AA,3);k=1
  if k:l=l+1.2*cv2.GaussianBlur(l,(0,0),5);o[:]=1-(1-o)*(1-np.clip(l,0,1))
if __name__=="__main__":
  import subprocess
  m=sys.argv[1];c=cv2.VideoCapture("cfr.mp4")
  if m=="still":
    o=[]
    for n in map(int,sys.argv[3:]):
      c.set(1,n);o.append(cv2.resize(frame(n,c.read()[1]),(960,540),interpolation=cv2.INTER_AREA))
    cv2.imwrite(sys.argv[2],np.vstack([np.hstack(o[i:i+2]) for i in range(0,len(o),2)]))
  else:
    a,b=int(sys.argv[3]),int(sys.argv[4]);c.set(1,a)
    p=subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","1920x1080","-r","30","-i","-","-c:v","libx264","-threads","2","-crf","16","-preset","fast","-pix_fmt","yuv420p","-colorspace","bt709","-color_primaries","bt709","-color_trc","bt709","-vf","scale=out_color_matrix=bt709",sys.argv[2]],stdin=subprocess.PIPE)
    for n in range(a,b):p.stdin.write(frame(n,c.read()[1]).tobytes())
    p.stdin.close();sys.exit(p.wait())
