import cv2,numpy as np
from scipy.ndimage import median_filter,gaussian_filter1d
A=np.load("alpha.npy",mmap_mode="r");c=cv2.VideoCapture("cfr.mp4");M=[]
for n in range(1027):
  f=c.read()[1].astype(np.float32)/255;r=f[8:70,600:800];w=(A[n][8:70,600:800]<20)
  M.append(r[w].mean(0) if w.sum()>500 else [np.nan]*3)
M=np.array(M);x=np.arange(len(M));ok=~np.isnan(M[:,0]);M=np.stack([np.interp(x,x[ok],M[ok,i]) for i in range(3)],1)
Y=M.mean(1,keepdims=True);C=M/Y;tc=np.median(C,0)*.5+np.array([1,.995,1.0])*.5
g=(tc/C)**.85*(np.median(Y)/Y)**.55;g=gaussian_filter1d(g,1.,axis=0);np.save("wb.npy",g.astype(np.float32));print(ok.sum(),g.min(0),g.max(0),tc)
