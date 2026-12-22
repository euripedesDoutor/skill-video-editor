"""python modelos.py pasta_dos_modelos"""
import sys,os,urllib.request as u
d=sys.argv[1];os.makedirs(d,exist_ok=True);B="https://storage.googleapis.com/mediapipe-models/"
for n,l in {"hand.task":B+"hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task","face.task":B+"face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
"rvm.onnx":"https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx","Anton.ttf":"https://github.com/google/fonts/raw/main/ofl/anton/Anton-Regular.ttf"}.items():
  p=os.path.join(d,n)
  if not os.path.exists(p):u.urlretrieve(l,p+".tmp");os.replace(p+".tmp",p)
  print(n,os.path.getsize(p))
