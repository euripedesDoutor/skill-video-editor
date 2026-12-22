"""python legendas.py pasta saida.mp4 [largura altura] -- edite pasta/words.json antes, se houver erro"""
import sys,json,subprocess as sp,os,re
d,out=sys.argv[1],os.path.abspath(sys.argv[2]);W,H=map(int,sys.argv[3:5]) if len(sys.argv)>4 else (1920,1080)
w=json.load(open(f"{d}/words.json",encoding="utf8"));G=[];g=[]
PEQ=set("a o e é um uma de da do que com por no na em eu ele me para esse está the of to and".split())
def quebrar(fr):  # programação dinâmica: evita palavra sozinha e grupo terminando em palavra de ligação
  best=[(0,[])]+[None]*len(fr)
  for b in range(1,len(fr)+1):
    for a in range(max(0,b-5),b):
      q=fr[a:b];c=sum(len(x[0])+1 for x in q)-1
      v=best[a][0]+1+max(0,c-17)**2*.6+(5 if len(q)==1 and c<9 else 0)+(3.5 if b<len(fr) and q[-1][0].lower() in PEQ else 0)+max(0,9-c)*.25+(4 if q[-1][1]-q[0][1]>1.9 else 0)
      if best[b] is None or v<best[b][0]:best[b]=(v,best[a][1]+[q])
  return best[-1][1]
for i,x in enumerate(w):
  g.append(x);n=w[i+1] if i+1<len(w) else None
  if not n or n[1]-x[2]>.35 or re.search(r"[.!?]$",x[0]):G+=quebrar(g);g=[]
def t(s):c=max(0,round(s*100));return f"{c//360000}:{c//6000%60:02}:{c//100%60:02}.{c%100:02}"
z=int(min(W,H)*(.095 if W>H else .115));mv=int(H*(.07 if W>H else .24))
L=[f"[Script Info]\nScriptType: v4.00+\nPlayResX: {W}\nPlayResY: {H}\nWrapStyle: 0\n\n[V4+ Styles]\nFormat: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding\nStyle: L,Anton,{z},&H00FFFFFF,&H00FFFFFF,&H00100C0C,&H80000000,0,0,0,0,100,100,1,0,1,{max(3,z//16)},2,2,{W//12},{W//12},{mv},1\n\n[Events]\nFormat: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text"]
lim=lambda s:s.strip(".,").upper().replace("{","(").replace("}",")")
for i,g in enumerate(G):
  fim=min(g[-1][2]+.6,G[i+1][0][1] if i+1<len(G) else 1e9)
  for k,x in enumerate(g):
    e=g[k+1][1] if k+1<len(g) else fim
    # palavras futuras ficam invisíveis para o grupo não pular de lugar
    p=[("{\\alpha&HFF&}" if j>k else "{\\1c&H0AD6FF&\\fscx70\\fscy70\\t(0,90,\\fscx108\\fscy108)\\t(90,170,\\fscx100\\fscy100)}" if j==k else "")+lim(q[0])+"{\\r}" for j,q in enumerate(g)]
    if e>x[1]:L.append(f"Dialogue: 0,{t(x[1])},{t(e)},L,,0,0,0,,"+" ".join(p))
open(f"{d}/legenda.ass","w",encoding="utf8").write("\n".join(L)+"\n")
# com track.json, o corte acompanha o rosto (essencial no vertical)
cx="(iw-ow)/2";cmd=""
if os.path.exists(f"{d}/track.json"):
  import numpy as np
  from scipy.ndimage import gaussian_filter1d
  q=sp.run(["ffprobe","-v","error","-select_streams","v","-show_entries","stream=width,height,r_frame_rate","-of","json",f"{d}/cfr.mp4"],capture_output=True,text=True).stdout
  q=json.loads(q)["streams"][0];w0,h0=q["width"],q["height"];a,b=map(int,q["r_frame_rate"].split("/"));fps=a/b
  X=np.array([np.mean([p[0] for p in f["f"]]) if f["f"] else np.nan for f in json.load(open(f"{d}/track.json"))]);ok=~np.isnan(X)
  if ok.any():
    e=max(W/w0,H/h0);X=gaussian_filter1d(np.interp(np.arange(len(X)),np.flatnonzero(ok),X[ok]),20)
    X=np.clip(X*e-W/2,0,max(0,round(w0*e)-W));cx=f"{X[0]:.0f}"
    open(f"{d}/corte.cmd","w").write("".join(f"{i/fps:.4f} crop x {x:.0f};\n" for i,x in enumerate(X)));cmd="sendcmd=f=corte.cmd,"
au=["-i","audio.wav","-map","0:v","-map","1:a","-af","loudnorm=I=-14:TP=-2","-ar","48000","-c:a","aac","-b:a","192k"] if os.path.exists(f"{d}/audio.wav") else []
sp.run(["ffmpeg","-v","error","-y","-i","cfr.mp4",*au,"-vf",f"{cmd}scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,crop={W}:{H}:{cx}:(ih-oh)/2,ass=legenda.ass:fontsdir=models","-c:v","libx264","-crf","18","-preset","fast","-pix_fmt","yuv420p","-movflags","+faststart",out],cwd=d,check=True)
print("ok",out,len(G),"grupos")
