import sys;sys.argv=["x"]
import numpy as np,wave,dinamico as d  # exemplos/dinamico.py na mesma pasta
from scipy.signal import butter,sosfilt
from scipy.io import wavfile
SR=48000;a=np.frombuffer(wave.open("v3/audio.wav").readframes(10**9),np.int16).reshape(-1,2).astype(np.float64)/32768
P=[]
for x,y in d.SF:
  q=a[x*1600:y*1600].copy();q=np.pad(q,((0,(y-x)*1600-len(q)),(0,0)));k=480;q[:k]*=np.linspace(0,1,k)[:,None];q[-k:]*=np.linspace(1,0,k)[:,None];P.append(q)
v=np.vstack(P);wavfile.write("v3/voz.wav",SR,(v*32767).astype(np.int16));N=len(v);o=np.zeros(N);r=np.random.default_rng(1)
bp=lambda x,l,h:sosfilt(butter(2,[l,h],"band",fs=SR,output="sos"),x)
def add(t,x,g):
  i=max(0,int(t*SR));e=min(N,i+len(x));o[i:e]+=x[:e-i]*g
def whoosh(D,l,h,pk=.5):
  n=int(D*SR);t=np.linspace(0,1,n);w=np.where(t<pk,(t/pk)**2,((1-t)/(1-pk))**2);return bp(r.standard_normal(n),l,h)*w
def boom(D=.6,f=46):x=np.arange(int(D*SR))/SR;return np.sin(2*np.pi*(f*x+3.2*(1-np.exp(-x*16))))*np.exp(-x*6)*np.minimum(1,x*300)
def pop(f=520):x=np.arange(int(.09*SR))/SR;return np.sin(2*np.pi*(f*x+900*x*x*4))*np.exp(-x*45)*np.minimum(1,x*900)
def click():n=int(.018*SR);return bp(r.standard_normal(n),1800,6500)*np.exp(-np.arange(n)/n*5)
for h in d.HIT:add(h-.28,whoosh(.42,350,4200,.75),.30);add(h,boom(),.42)
for t,_,_ in d.FRONT:add(t,pop(),.16);add(t-.08,whoosh(.2,900,5000),.10)
for t,_,_ in d.BACK:add(t,pop(400),.12)
for c in d.CUT:add(c/30-.1,whoosh(.24,600,5000,.6),.14)
t=d.to(16.3)
while t<d.to(20.1):add(t,click(),r.uniform(.10,.2));t+=r.uniform(.055,.11)
c=d.to(20.72);x=np.arange(int(.5*SR))/SR;add(c,(np.sin(2*np.pi*880*x)+np.sin(2*np.pi*1318.5*x)*(x>.09))*np.exp(-x*8)*np.minimum(1,x*400),.07)
wavfile.write("v3/sfx.wav",SR,(np.clip(o,-1,1)*32767).astype(np.int16));print(N/SR)
