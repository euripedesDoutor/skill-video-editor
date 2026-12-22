"""python transcrever.py pasta ["vocabulário esperado"] [idioma]"""
import sys,json,wave,numpy as np
from faster_whisper import WhisperModel
sys.stdout.reconfigure(encoding="utf8")
d=sys.argv[1];voc=sys.argv[2] if len(sys.argv)>2 and sys.argv[2] else None;lg=sys.argv[3] if len(sys.argv)>3 else "pt"
# lê o WAV direto: evita incompatibilidades entre faster-whisper e PyAV
a=np.frombuffer(wave.open(f"{d}/a16.wav").readframes(10**9),np.int16).astype(np.float32)/32768
K=dict(device="cpu",compute_type="int8",cpu_threads=8)
try:m=WhisperModel("large-v3-turbo",local_files_only=True,**K)  # já baixado: não consulta a rede
except Exception:m=WhisperModel("large-v3-turbo",**K)
seg,_=m.transcribe(a,language=lg,word_timestamps=True,beam_size=5,initial_prompt=voc)
o=[]
for g in seg:
  print(f"{g.start:6.2f} {g.end:6.2f} {g.text}")
  for w in g.words:
    if o and w.word and not w.word.startswith(" "):o[-1][0]+=w.word.strip();o[-1][2]=round(float(w.end),2)
    else:o.append([w.word.strip(),round(float(w.start),2),round(float(w.end),2)])
json.dump(o,open(f"{d}/words.json","w",encoding="utf8"),ensure_ascii=False,indent=0)
for w,s,e in o:
  if e-s>.8:print("conferir tempo:",w,s,e)
