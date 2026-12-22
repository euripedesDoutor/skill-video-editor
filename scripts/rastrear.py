"""python rastrear.py pasta -> track.json (h: mãos com 21 pontos; f: rosto x,y,z)"""
import sys,cv2,json,numpy as np,mediapipe as mp
from mediapipe.tasks import python as P
from mediapipe.tasks.python import vision as V
d=sys.argv[1];b=lambda n:P.BaseOptions(model_asset_path=f"{d}/models/{n}");M=V.RunningMode.VIDEO
H=V.HandLandmarker.create_from_options(V.HandLandmarkerOptions(base_options=b("hand.task"),running_mode=M,num_hands=2,min_hand_detection_confidence=.3,min_tracking_confidence=.3))
F=V.FaceLandmarker.create_from_options(V.FaceLandmarkerOptions(base_options=b("face.task"),running_mode=M,min_face_detection_confidence=.3))
c=cv2.VideoCapture(f"{d}/cfr.mp4");fps=c.get(5);W,A=c.get(3),c.get(4);o=[]
while 1:
  k,f=c.read()
  if not k:break
  im=mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(f[:,:,::-1]));t=int(len(o)*1000/fps)
  h=H.detect_for_video(im,t);g=F.detect_for_video(im,t)
  o.append(dict(h=[[[round(p.x*W,1),round(p.y*A,1)] for p in q] for q in h.hand_landmarks],f=[[round(p.x*W,1),round(p.y*A,1),round(p.z*W,1)] for p in g.face_landmarks[0]] if g.face_landmarks else None))
json.dump(o,open(f"{d}/track.json","w"));print("quadros",len(o),"rosto",sum(x["f"] is not None for x in o),"mão",sum(bool(x["h"]) for x in o))
