import numpy as np
from scipy.signal import butter,sosfilt
from scipy.io import wavfile
SR=48000;N=int(34.24*SR);o=np.zeros(N);r=np.random.default_rng(3)
bp=lambda x,a,b:sosfilt(butter(2,[a,b],'band',fs=SR,output='sos'),x)
def add(t,x,g):
  i=int(t*SR);e=min(N,i+len(x));o[i:e]+=x[:e-i]*g
def whoosh(d,a,b):
  n=int(d*SR);x=r.standard_normal(n);w=np.sin(np.pi*np.linspace(0,1,n))**2;return bp(x,a,b)*w
for t in(11.15,11.32,11.52):add(t,whoosh(.34,500,3500),.20)
add(13.25,whoosh(.4,400,2500),.16)
def thud(d,f):
  x=np.arange(int(d*SR))/SR;return np.sin(2*np.pi*(f*x+18*(1-np.exp(-x*18))/18))*np.exp(-x*7)*np.minimum(1,x*200)
add(11.45,thud(.5,55),.22);add(30.96,whoosh(.3,300,3000),.15);add(31.38,thud(.5,50),.2)
# fogo: ignição + ronco + estalos seguindo a energia da chama
E=np.load("fire.npy").astype(np.float32).clip(0,1.2).sum((1,2));E=E/np.percentile(E,80);E=np.clip(E,0,1.4)
t=np.arange(N)/SR;env=np.interp(t,712/30+np.arange(len(E))/30,E,left=0,right=0)
o+=env*(bp(r.standard_normal(N),60,420)*.16+bp(r.standard_normal(N),700,4500)*.035)
add(23.85,whoosh(.7,90,900),.6);add(23.95,thud(.6,60),.3)
for _ in range(95):
  a=r.uniform(24,27.75);n=int(r.uniform(.002,.012)*SR);add(a,bp(r.standard_normal(n+200),1200,9000)*np.exp(-np.arange(n+200)/n*3),r.uniform(.05,.28))
add(27.75,whoosh(.45,300,2600),.2)
wavfile.write("sfx.wav",SR,(np.clip(o,-1,1)*32767).astype(np.int16))
