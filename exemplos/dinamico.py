# edição dinâmica vertical: cortes, câmera virtual, texto/objetos atrás da pessoa, cartões e legendas
import numpy as np,cv2,json,sys,math
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import gaussian_filter1d
cv2.setNumThreads(1)
D="v3";W,H=1080,1920;S=1.5;FPS=30
TR=json.load(open(f"{D}/track.json"));WD=json.load(open(f"{D}/words.json",encoding="utf8"))
SEG=[(2.72,9.12),(9.62,16.95),(17.22,21.40),(24.02,26.02),(31.12,32.45),(32.72,39.50),(40.05,43.40),(44.92,50.95),(53.15,61.70),(62.15,64.65)]
SF=[(round(a*30),round(b*30)) for a,b in SEG];FR=[(n,i) for i,(a,b) in enumerate(SF) for n in range(a,b)];N=len(FR);OFF=np.cumsum([0]+[b-a for a,b in SF])
def to(t):  # tempo de origem -> tempo de saída
  for i,(a,b) in enumerate(SF):
    if t*30<b:return (OFF[i]+max(0,t*30-a))/30
  return N/30
TER,CRE,INK,YE,WH=(217,119,87),(245,241,232),(24,22,20),(255,214,10),(255,255,255)
font=lambda z,f="Anton":ImageFont.truetype({"Anton":f"{D}/models/Anton.ttf","b":"C:/Windows/Fonts/segoeuib.ttf","r":"C:/Windows/Fonts/segoeui.ttf","m":"C:/Windows/Fonts/consola.ttf"}[f],int(z))
cl=lambda x:min(1.,max(0.,x));sm=lambda x:cl(x)**2*(3-2*cl(x))
back=lambda x:1+2.4*(cl(x)-1)**3+1.4*(cl(x)-1)**2
env=lambda t,s,d,i=.18,o=.18:sm((t-s)/i)*sm((s+d-t)/o)
F=lambda im:np.array(im.convert("RGBA")).astype(np.float32)/255
def paste(o,im,cx,cy,sc=1.,al=1.,rot=0.):
  if al<=.01 or sc<=.01:return
  h,w=im.shape[:2];r=math.hypot(w,h)*sc/2+3 if rot else 0;hw,hh=(r,r) if rot else (w*sc/2+2,h*sc/2+2)
  x0,y0=max(0,int(cx-hw)),max(0,int(cy-hh));x1,y1=min(W,int(cx+hw)+1),min(H,int(cy+hh)+1)
  if x1<=x0 or y1<=y0:return
  pm=im.copy();pm[...,:3]*=pm[...,3:]
  M=cv2.getRotationMatrix2D((w/2,h/2),rot,sc);M[0,2]+=cx-w/2-x0;M[1,2]+=cy-h/2-y0
  q=cv2.warpAffine(pm,M,(x1-x0,y1-y0),flags=cv2.INTER_AREA if sc<.6 else cv2.INTER_LINEAR);o[y0:y1,x0:x1]=o[y0:y1,x0:x1]*(1-q[...,3:]*al)+q[...,2::-1]*al
def shadow(im,b=16,dy=10,k=.5):
  p=b*3;c=Image.new("RGBA",(im.width+2*p,im.height+2*p));a=np.zeros((c.height,c.width),np.float32);a[p+dy:p+dy+im.height,p:p+im.width]=np.array(im)[...,3]
  s=Image.fromarray((cv2.GaussianBlur(a,(0,0),b)*k).astype(np.uint8));k0=Image.new("RGBA",c.size,(0,0,0,0));k0.putalpha(s);c.alpha_composite(im,(p,p)) ;k0.alpha_composite(c);return k0
def word(t,z,col,st=8):
  f=font(z);l,tp,r,b=f.getbbox(t);p=st+4;im=Image.new("RGBA",(r-l+2*p,int(z*1.55)+2*p));ImageDraw.Draw(im).text((p-l,p),t,font=f,fill=col+(255,),stroke_width=st,stroke_fill=INK+(255,));return F(shadow(im,8,7,.7)),r-l
def big(t,w,col):
  f=font(200);l,_,r,_=f.getbbox(t);f=font(200*w/(r-l));l,a,r,b=f.getbbox(t);im=Image.new("RGBA",(r-l+8,b-a+8));ImageDraw.Draw(im).text((4-l,4-a),t,font=f,fill=col+(255,));return F(shadow(im,20,12,.65))
logo=lambda n,s,c=None:Image.open(f"{D}/logos/{n}.png").convert("RGBA").resize((s,s),Image.LANCZOS) if c is None else tint(logo(n,s),c)
def tint(im,c):k=Image.new("RGBA",im.size,c+(0,));k.putalpha(im.getchannel("A"));return k
def card(w,h,bg=CRE,r=44):
  im=Image.new("RGBA",(w*2,h*2));ImageDraw.Draw(im).rounded_rectangle((0,0,w*2-1,h*2-1),r*2,fill=bg+(255,));return im.resize((w,h),Image.LANCZOS)
def tile(n,s,bg,c=None,k=.62):
  im=card(s,s,bg,s//4);g=logo(n,int(s*k),c);im.alpha_composite(g,((s-g.width)//2,)*2);return im
def chip(n,txt,bg,fg,c=None):
  f=font(74,"b");w=int(f.getlength(txt));im=card(w+230,170,bg,50);g=logo(n,110,c);im.alpha_composite(g,(35,30));ImageDraw.Draw(im).text((175,85),txt,font=f,fill=fg,anchor="lm");return F(shadow(im))
# ---------- imagens
IMG=dict(anth=chip("anthropic","Anthropic",CRE,INK,INK),claude=chip("claude-color","Claude",CRE,INK),blend=F(shadow(tile("blender",190,(234,118,0),WH))),
 logoB=F(logo("claude-color",512)),logoS=F(logo("claude-color",120)))
def duelo(n,bg,fg,t1,t2,lc):  # cartões do "estão falando que ele está superando"
  im=card(420,350,bg);g=logo(n,130,lc);im.alpha_composite(g,(145,28));e=ImageDraw.Draw(im);e.text((210,208),t1,font=font(58,"b"),fill=fg,anchor="mm");e.text((210,282),t2,font=font(48,"r"),fill=fg,anchor="mm");return F(shadow(im))
V1=duelo("claude-color",CRE,INK,"Claude","Opus 5.6",None);V2=duelo("openai",(32,33,35),WH,"GPT-6.3","Astra",WH)
VB=card(120,120,TER,60);ImageDraw.Draw(VB).text((60,58),"VS",font=font(58),fill=WH,anchor="mm");VB=F(shadow(VB))
TAG=(lambda f:(lambda im:(ImageDraw.Draw(im).text((im.width//2,40),"O QUE ESTÃO FALANDO",font=f,fill=WH,anchor="mm"),F(shadow(im)))[1])(card(620,84,TER,42)))(font(46,"b"))
PR="Cláudio, pega as skills que tu achar boa, instala e edita esse vídeo"
def chat(t):  # digita no ritmo da fala
  ch=0;pos=0
  for w,s,e in WD:
    if 16.2<=s<20.1 and to(s)<=t:
      pos+=len(w.strip(".,"))+1+(1 if w[-1] in".," else 0);
  txt=PR[:min(pos,len(PR))];im=card(960,360,CRE);d=ImageDraw.Draw(im);im.alpha_composite(logo("claude-color",70),(40,34));d.text((128,68),"Claude",font=font(48,"b"),fill=INK,anchor="lm")
  d.rounded_rectangle((36,126,924,326),30,fill=(255,255,255,255),outline=(220,210,196),width=3);f=font(46,"r");L=[""]
  for w in txt.split(" "):
    if f.getlength(L[-1]+" "+w)>820:L.append(w)
    else:L[-1]=(L[-1]+" "+w).strip()
  for i,l in enumerate(L[:3]):d.text((64,140+i*58),l,font=f,fill=INK)
  if int(t*4)%2==0:
    i=min(len(L),3)-1;x=68+f.getlength(L[i]);d.rectangle((x,150+i*58,x+5,194+i*58),fill=TER)
  return F(shadow(im))
def done(p):
  im=card(720,170,CRE,50);d=ImageDraw.Draw(im);d.ellipse((34,30,144,140),fill=(76,160,96));q=[(64,88),(84,108),(118,66)];k=cl(p*2);d.line([q[0],q[1]] if k<.5 else q,fill=WH,width=13,joint="curve");d.text((180,85),"Vídeo editado",font=font(66,"b"),fill=INK,anchor="lm");return F(shadow(im))
def bars(p):
  im=card(640,340,INK);d=ImageDraw.Draw(im)
  for i,h in enumerate((70,110,155,210,275)):
    k=back((p-.10*i)/.35)if p>.1*i else 0;d.rounded_rectangle((50+i*112,310-h*max(.02,k),134+i*112,310),14,fill=TER if i==4 else (140,120,108))
  return F(shadow(im))
def clock(p):
  im=Image.new("RGBA",(640,640));d=ImageDraw.Draw(im);d.ellipse((20,20,620,620),fill=CRE,outline=TER,width=36)
  for k in range(12):
    a=k*math.pi/6;d.line([(320+r*math.sin(a),320-r*math.cos(a)) for r in(215,250)],fill=INK,width=14)
  for r,a,w,c in((130,p*2.2,26,INK),(205,p*26,18,TER)):d.line([(320,320),(320+r*math.sin(a),320-r*math.cos(a))],fill=c,width=w)
  d.ellipse((296,296,344,344),fill=INK);return F(shadow(im.resize((320,320),Image.LANCZOS)))
def upd(p):
  im=card(820,200,CRE);d=ImageDraw.Draw(im);im.alpha_composite(logo("claude-color",70),(40,30));d.text((130,64),"Atualizações",font=font(52,"b"),fill=INK,anchor="lm");d.rounded_rectangle((40,126,780,164),19,fill=(222,212,198));d.rounded_rectangle((40,126,40+40+700*sm(p),164),19,fill=TER);return F(shadow(im))
# ---------- modelos 3D próprios (malha -> sólido)
def knot(nu=190,nv=20,p=2,q=3):
  u=np.linspace(0,2*np.pi,nu,endpoint=False);c=lambda u:np.stack([(2+np.cos(q*u))*np.cos(p*u),(2+np.cos(q*u))*np.sin(p*u),1.2*np.sin(q*u)],-1)
  P=c(u);T=c(u+1e-3)-P;T/=np.linalg.norm(T,axis=1,keepdims=True);B=np.cross(T,P);B/=np.linalg.norm(B,axis=1,keepdims=True);Nn=np.cross(B,T)
  v=np.linspace(0,2*np.pi,nv,endpoint=False);V=(P[:,None]+.55*(np.cos(v)[None,:,None]*Nn[:,None]+np.sin(v)[None,:,None]*B[:,None])).reshape(-1,3)/3.4
  i,j=np.mgrid[0:nu,0:nv];g=lambda a,b:(a%nu)*nv+b%nv;Q=np.stack([g(i,j),g(i+1,j),g(i+1,j+1),g(i,j+1)],-1).reshape(-1,4);return V,Q,np.tile(np.array(TER)/255.,(len(Q),1))
def planet(nu=96,nv=52):
  r=np.random.default_rng(5);K=r.normal(0,2.2,(9,3));ph=r.uniform(0,6.3,9)
  u,v=np.meshgrid(np.linspace(0,2*np.pi,nu,endpoint=False),np.linspace(.02,np.pi-.02,nv),indexing="ij");V=np.stack([np.sin(v)*np.cos(u),np.cos(v),np.sin(v)*np.sin(u)],-1).reshape(-1,3)
  h=np.sin(V@K.T+ph).sum(1)/4.5;V=V*(.68+.13*np.clip(h,0,1))[:,None];i,j=np.mgrid[0:nu,0:nv-1];g=lambda a,b:(a%nu)*nv+b;Q=np.stack([g(i,j),g(i,j+1),g(i+1,j+1),g(i+1,j)],-1).reshape(-1,4)
  m=h[Q].mean(1);C=np.where(m[:,None]>.62,[.95,.95,.97],np.where(m[:,None]>.08,[.36,.70,.36],[.16,.45,.86]))
  a=np.linspace(0,2*np.pi,72,endpoint=False);R=np.concatenate([np.stack([q*np.cos(a),.22*q*np.sin(a),q*np.sin(a)],-1) for q in(.96,1.18)]);n=len(V);k=np.arange(72);Q2=np.stack([k,(k+1)%72,(k+1)%72+72,k+72],-1)+n
  return np.vstack([V,R]),np.vstack([Q,Q2]),np.vstack([C,np.tile(np.array(TER)/255.,(72,1))])
MESH=[knot(),planet()]
def draw3d(o,mesh,cx,cy,R,ang,solid,al):
  V,Q,C=mesh;a,b=ang,.45;Ry=np.array([[math.cos(a),0,math.sin(a)],[0,1,0],[-math.sin(a),0,math.cos(a)]]);Rx=np.array([[1,0,0],[0,math.cos(b),-math.sin(b)],[0,math.sin(b),math.cos(b)]]);P=V@Ry.T@Rx.T
  s=int(R*2.7);k=2;c=s*k/2;per=3.6/(3.6-P[:,2]);xy=np.stack([c+P[:,0]*R*k*per,c-P[:,1]*R*k*per],-1);q=P[Q];n=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);n/=np.linalg.norm(n,axis=1,keepdims=True)+1e-9;n*=np.where(n[:,2:]<0,-1,1)
  L=np.array([-.45,.65,.62]);dif=np.clip(n@L,0,1);sp=np.clip(n@np.array([-.25,.36,.90]),0,1)**28;col=C*(.25+.85*dif)[:,None]+.55*sp[:,None]
  z=q[...,2].mean(1);od=np.argsort(z);im=np.zeros((s*k,s*k,4),np.float32);lim=np.quantile(q[...,1].mean(1),1-cl(solid)) if 0<solid<1 else(-9 if solid>=1 else 9);ym=q[...,1].mean(1)
  for i in od:
    p=xy[Q[i]].astype(np.int32)
    if ym[i]>=lim:cv2.fillConvexPoly(im,p,(*[float(x) for x in np.clip(col[i],0,1)],1.),cv2.LINE_AA)
    elif z[i]>-.25:cv2.polylines(im,[p],True,(1.,.80,.68,.95),2,cv2.LINE_AA)
  im=cv2.resize(im,(s,s),interpolation=cv2.INTER_AREA);al2=np.maximum(im[...,3:],1e-4);im[...,:3]/=al2;paste(o,im,cx,cy,1,al)
# ---------- textos atrás (início em tempo de origem, duração, desenho)
T3,TD=big("3",330,YE),big("D",350,YE)
BIG=[(3.34,1.75,[(big("OPUS",960,WH),540,-250,-1),(big("5.6",330,TER),850,120,1)]),
 (8.5,1.35,[(big("SURREAL",1040,TER),540,-150,1)]),(13.05,1.35,[(big("SKILL",560,WH),540,-430,-1),(big("GRATUITA",1040,YE),540,-150,1)]),
 (35.24,1.45,[(T3,215,-20,-1),(TD,865,-20,1)]),(38.3,1.5,[(big("NÍVEL",520,WH),540,-440,-1),(big("PROFISSIONAL",1050,TER),540,-195,1)]),
 (49.98,1.5,[(big("SURREAL",1050,YE),540,-150,-1)]),(57.14,1.5,[(big("MUITA",500,WH),540,-405,-1),(big("GENTE",900,TER),540,-165,1)]),(63.5,3,[(big("OPUS 5.6",1040,WH),540,-235,1)])]
BIG=[(to(s),d,L) for s,d,L in BIG];BIG[-1]=(BIG[-1][0],N/30-BIG[-1][0]+1,BIG[-1][2])
HIT=[b[0] for b in BIG]
# ---------- câmera
fx=np.array([np.mean([p[:2] for p in f["f"]],0) if f["f"] else [np.nan]*2 for f in TR]);ok=~np.isnan(fx[:,0]);fx=np.stack([gaussian_filter1d(np.interp(np.arange(len(fx)),np.flatnonzero(ok),fx[ok,i]),14) for i in(0,1)],1)
BZ=[1.0,1.16,1.03,1.12,1.24,1.04,1.18,1.03,1.14,1.04]
EMP=[(6.9,1.2,.08),(10.0,2.2,.06),(18.96,1.2,.10),(24.9,1.3,.20),(31.38,1.2,.06),(42.14,1.2,.10),(47.4,1.4,.05),(55.5,1.3,.10),(59.3,1.5,.09)];EMP=[(to(a),b,c) for a,b,c in EMP]
rs=np.random.default_rng(2).normal(0,1,(N+9,2))
def cam(k):
  n,i=FR[k];t=k/30;a=OFF[i];z=BZ[i]+.035*(k-a)/max(1,SF[i][1]-SF[i][0])
  z+=sum(c*env(t,s,d,.28,.35) for s,d,c in EMP);sh=0
  for h in HIT:
    d=t-h
    if 0<=d<.9:z+=.10*math.exp(-d/.22)*sm(d/.05);sh+=13*math.exp(-d/.13)
  s=S*z;x,y=fx[n];ox=np.clip(540-x*s,W-720*s,0);oy=np.clip(590-y*s,H-1280*s,0);ox=np.clip(ox+rs[k,0]*sh,W-720*s,0);oy=np.clip(oy+rs[k,1]*sh,H-1280*s,0);return s,ox,oy,x*s+ox,y*s+oy
# ---------- legendas
FIX={"Antropoc":"Anthropic","Cloud":"Claude","um...":"","lançado":"lançado há"};COL={"5.6":TER,"Anthropic":TER,"Claude":TER,"Cláudio":TER,"surreal":YE,"3D":YE,"profissional":YE,"gratuita":YE,"Opus":TER}
PEQ=set("a o e é um uma de da do que com por no na em eu ele me sobre foi mais tu quais para esse está".split())
def quebrar(fr):  # programação dinâmica: evita palavra sozinha e grupo terminando em palavra de ligação
  n=len(fr);best=[(0,[])]+[None]*n
  for b in range(1,n+1):
    for a in range(max(0,b-5),b):
      g=fr[a:b];c=sum(len(q[0])+1 for q in g)-1;k=1+(max(0,c-16)**2)*.6+(5 if len(g)==1 and c<9 else 0)+(3.5 if b<n and g[-1][0].lower() in PEQ else 0)+max(0,9-c)*.25+(4 if g[-1][1]-g[0][1]>1.9 else 0)
      if best[b] is None or best[a][0]+k<best[b][0]:best[b]=(best[a][0]+k,best[a][1]+[g])
  return best[n][1]
KEEP=[(w,s) for w,s,e in WD if any(a-.45<=s<b for a,b in SEG) and not 25.9<s<30];G=[];fr=[];sg=lambda t:sum(t>=a-.45 for a,_ in SEG)
for i,(w0,s) in enumerate(KEEP):
  w=FIX.get(w0,w0);fr.append((w.strip(".,").upper(),to(s),COL.get(w.strip(".,"))))
  if i+1==len(KEEP) or w0[-1]=="." or sg(KEEP[i+1][1])!=sg(s):G+=quebrar(fr);fr=[]
CAP=[]
for i,g in enumerate(G):
  end=min(G[i+1][0][1] if i+1<len(G) else N/30,g[-1][1]+1.2);z=104;f=font(z);sp=26
  while sum(f.getlength(w) for w,_,_ in g)+sp*(len(g)-1)>960:z-=4;f=font(z)
  a=[word(w,z,c or WH) for w,_,c in g];b=[word(w,z,c or YE) for w,_,c in g];x=540-(sum(q[1] for q in a)+sp*(len(g)-1))/2;P=[]
  for q in a:P.append(x+q[1]/2);x+=q[1]+sp
  CAP.append((g,end,a,b,P))
def captions(o,t):
  for g,end,a,b,P in CAP:
    if g[0][1]-1e-6<=t<end:
      for k,(w,s,c) in enumerate(g):
        if t<s-1e-6:continue
        act=t<(g[k+1][1] if k+1<len(g) else end);e=(t-s+1/30)/.17;sc=max(.3,back(e))*(1.03 if act else 1);paste(o,(b if act else a)[k][0],P[k],1400+16*(1-cl(e)),sc,cl(e*2))
# ---------- objetos: (início origem, duração, função(o,p,u,fy,al)); camada atrás/frente
def pop(im,x,y,r=0,k=1.):return lambda o,p,d,fy,al:paste(o,im(p) if callable(im) else im,x,y+6*math.sin(p*3),k*max(.05,back(p/.24)),al,r*(1-sm(p/.35)))
TOP=215
def chatf(o,p,d,fy,al):paste(o,chat(p+to(16.22)),540,TOP+15,max(.05,back(p/.24)),al)
def vsf(o,p,d,fy,al):
  k=sm((p-(to(46.7)-to(46.2)))/.35);paste(o,V2,800,215+22*k,(max(.05,back((p-.1)/.24)) if p>.1 else 0)*(.92-.14*k),al*(1-.3*k),-6*k)
  paste(o,V1,280,215,max(.05,back(p/.24))*(.92+.08*k),al,4*(1-sm(p/.3)));paste(o,VB,548,215,(max(.05,back((p-.2)/.2)) if p>.2 else 0),al)
FRONT=[(5.12,1.4,pop(IMG["anth"],540,190,8)),(6.9,1.25,pop(IMG["claude"],540,190,-8)),(16.22,None,chatf),(20.5,1.0,pop(done,540,200,5)),(31.4,2.3,pop(bars,540,165,0,.72)),(41.5,1.75,pop(IMG["blend"],215,330,-20)),
 (46.2,2.9,vsf),(46.0,3.0,pop(TAG,540,1190)),(53.7,1.5,pop(clock,540,170,0,.85)),(61.0,1.7,pop(lambda p:upd(p/1.2),540,190,4))]
FRONT=[(to(s),(to(20.22)-to(16.22)) if d is None else d,f) for s,d,f in FRONT]
rq=np.random.default_rng(8);QM=big("?",150,TER);QP=[(x,rq.uniform(-60,330),rq.uniform(0,.35),rq.uniform(.7,1.3)) for x in(110,250,400,700,840,980)]
def ques(o,p,d,fy,al):
  for x,y,s,z in QP:paste(o,QM,x,fy-330+y-40*p,max(0,back((p-s)/.25)) *z if p>s else 0,al,14*math.sin(p*4+x))
LG=[(rq.uniform(60,1020),rq.uniform(0,1.6),rq.uniform(.5,1.25),rq.uniform(330,620)) for _ in range(26)]
def logos(o,p,d,fy,al):
  for x,s,z,v in LG:
    if p>s:paste(o,IMG["logoS"],x+25*math.sin(p*3+x),1250-v*(p-s)*1.5,z,al*.95,90*(p-s))
def halo(o,p,d,fy,al):paste(o,IMG["logoB"],540,fy-30,1.55*max(.05,back(p/.4)),al,-38*p)
def m1(o,p,d,fy,al):
  k=sm((p-(to(36.0)-to(34.3)))/.5);draw3d(o,MESH[0],540,fy-250-40*k,(230+60*k)*max(.05,back(p/.35)),p*1.9,cl((p-1.6)/1.3),al)
def m2(o,p,d,fy,al):draw3d(o,MESH[1],700,fy-290,265*max(.05,back(p/.35)),p*1.7,cl((p-.35)/1.0),al)
BACK=[(14.2,1.6,ques),(34.3,3.9,m1),(40.9,2.45,m2),(57.0,2.7,logos),(62.9,9,halo)];BACK=[(to(s),d,f) for s,d,f in BACK]
CUT=[OFF[i] for i in(1,2,3,5,6,7,8)]
pt=np.random.default_rng(3);PT=[(h,pt.uniform(0,6.28),pt.uniform(350,1500),pt.uniform(3,9),pt.uniform(.4,.9)) for h in HIT for _ in range(46)]
VG=1-.38*np.clip((np.hypot((np.mgrid[0:H,0:W][1]-540)/760,(np.mgrid[0:H,0:W][0]-900)/1180)-.55),0,1)[...,None].astype(np.float32)
CA=cv2.VideoCapture(f"{D}/alpha.mkv");CP=[-9]
def alpha(n):
  if n!=CP[0]+1:CA.set(1,n)
  CP[0]=n;return CA.read()[1][...,0]
def frame(k,f):
  t=k/30;n=FR[k][0];s,ox,oy,fX,fY=cam(k);M=np.float32([[s,0,ox],[0,s,oy]])
  o=cv2.warpAffine(f,M,(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)/255
  o=np.clip(o+.45*(o-cv2.GaussianBlur(o,(0,0),1.8)),0,1);g=o.mean(2,keepdims=True);o=np.clip(g+(o-g)*1.12,0,1);o=o+.16*(o-.5)*(1-np.abs(2*o-1));o=np.clip(o,0,1)
  be=[(b,env(t,b[0],b[1],.12,.2)) for b in BIG if b[0]<=t<b[0]+b[1]];ob=[(q,cl((t-q[0])/.12)*sm((q[0]+q[1]-t)/.18)) for q in BACK if q[0]<=t<q[0]+q[1]]
  if be or ob:
    m=cv2.warpAffine(alpha(n),M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)/255;m=np.clip((m-.06)/.86,0,1);m=(m*m*(3-2*m))[...,None]
    dk=max([e for _,e in be]+[.65*e for _,e in ob]);u=o.copy();gy=u.mean(2,keepdims=True);u=(u*(1-.45*dk)+gy*.45*dk)*(1-.58*dk)
    if be:
      e=be[0][1];gl=cv2.GaussianBlur(cv2.resize(m[...,0],(270,480)),(0,0),13);u+=cv2.resize(gl,(W,H))[...,None]*np.array(TER[::-1],np.float32)/255*.75*e
    fy=max(fY,520)
    for (st,d,fn),al in ob:fn(u,t-st,d,fy,al)
    for (st,d,L),_ in be:
      p=t-st;out=sm((p-d+.2)/.2)
      for j,(im,x,dy,sg) in enumerate(L):
        q=p-.09*j
        if q<0:continue
        paste(u,im,x+sg*(1-sm(q/.2))*420+sg*p*9+sg*out*700,max(fy+dy,im.shape[0]/2-40),1.0+.35*(1-sm(q/.2))+.02*p,cl(q/.08)*(1-out))
    o=u*(1-m)+o*m
  h=[t-q for q in HIT if 0<=t-q<.95]
  if h:
    d=h[0]
    for hh,a,v,r,l in PT:
      if abs(t-hh-d)<1e-6 and d<l:
        R=v*(1-math.exp(-d*3))/3+120;x,y=540+R*math.cos(a),620+R*math.sin(a)*1.1+300*d*d;cv2.circle(o,(int(x*8),int(y*8)),int(r*8*(1-d/l)+4),[c/255 for c in(TER if int(a*50)%2 else YE)[::-1]],-1,cv2.LINE_AA,3)
    o=o+(1-o)*.38*math.exp(-d/.06)
  vg=max([env(t,a,b,.25,.3) for a,b,c in EMP if c>=.10]+[0]);o=o*(1+(VG-1)*(.55+.9*vg))
  for st,d,fn in FRONT:
    if st<=t<st+d:fn(o,t-st,d,fY,cl((t-st)/.08)*sm((st+d-t)/.16))
  c=min([k-q for q in CUT if 0<=k-q<5]+[9])
  if c<5:
    r=int(16*(1-c/5));o=np.dstack([np.roll(o[...,0],r,1),o[...,1],np.roll(o[...,2],-r,1)])
    if c<3:o=.5*o+.5*cv2.blur(o,(1,int(70*(1-c/3))+1))
  captions(o,t);return (np.clip(o,0,1)*255+.5).astype(np.uint8)
if __name__=="__main__":
  import subprocess
  c=cv2.VideoCapture(f"{D}/cfr.mp4")
  def rd(n,st={"p":-9}):
    if n!=st["p"]+1:c.set(1,n)
    st["p"]=n;return c.read()[1]
  if sys.argv[1]=="info":
    print(N,N/30,[round(x,2) for x in HIT]);r=[]
    for n in sorted({FR[k][0] for k in range(N) for b in BIG+BACK if b[0]-.05<=k/30<=b[0]+b[1]+.05}):
      if r and n<=r[-1][1]+12:r[-1][1]=n
      else:r.append([n,n])
    open(f"{D}/trechos.txt","w").write(",".join(f"{a/30-.01:.2f}-{b/30+.02:.2f}" for a,b in r));print(sum(b-a+1 for a,b in r),"quadros a recortar")
    for g in G:print(round(g[0][1],2)," ".join(w for w,_,_ in g))
  elif sys.argv[1]=="still":
    o=[cv2.resize(frame(k,rd(FR[k][0])),(432,768),interpolation=cv2.INTER_AREA) for k in [int(to(float(x))*30+.5) for x in sys.argv[3:]]];cv2.imwrite(sys.argv[2],np.hstack(o))
  else:
    a,b=int(sys.argv[3]),min(N,int(sys.argv[4]))
    p=subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s",f"{W}x{H}","-r","30","-i","-","-vf","scale=out_color_matrix=bt709","-c:v","libx264","-threads","2","-crf","18","-preset","fast","-pix_fmt","yuv420p","-colorspace","bt709","-color_primaries","bt709","-color_trc","bt709",sys.argv[2]],stdin=subprocess.PIPE)
    for k in range(a,b):p.stdin.write(frame(k,rd(FR[k][0])).tobytes())
    p.stdin.close();sys.exit(p.wait())
