"""python preparar.py video pasta [fps]"""
import sys,os,subprocess as s
v,d=sys.argv[1:3];fps=sys.argv[3] if len(sys.argv)>3 else "30";os.makedirs(d,exist_ok=True)
ff=lambda *a:s.run(["ffmpeg","-v","error","-y","-i",v,*a],check=True)
ff("-vf",f"fps={fps}","-c:v","libx264","-crf","8","-preset","veryfast","-pix_fmt","yuv420p","-an",f"{d}/cfr.mp4")
tem=s.run(["ffprobe","-v","error","-select_streams","a","-show_entries","stream=index","-of","csv=p=0",v],capture_output=True,text=True).stdout.strip()
if tem:ff("-vn","-ac","1","-ar","16000",f"{d}/a16.wav");ff("-vn","-ac","2","-ar","48000",f"{d}/audio.wav")
dur=float(s.run(["ffprobe","-v","error","-show_entries","format=duration","-of","csv=p=0",v],capture_output=True,text=True).stdout)
ff("-vf",f"fps={30/dur:.5f},scale=320:-2,tile=6x5","-frames:v","1",f"{d}/folha.jpg")
print("pronto:",d,"| duração",round(dur,2),"s | áudio:",bool(tem))
