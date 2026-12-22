"""python cortes.py pasta ini fim [limiar_dB] [pausa_min] -> seg.json (trechos com fala) """
import sys,json,wave,numpy as np
d,a0,b0=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]);L=float(sys.argv[4]) if len(sys.argv)>4 else -33;G=float(sys.argv[5]) if len(sys.argv)>5 else .2
a=np.frombuffer(wave.open(f"{d}/a16.wav").readframes(10**9),np.int16)/32768.
h=160;w=np.sqrt(np.convolve(a*a,np.ones(640)/640,"same"))[::h];r=20*np.log10(w+1e-6);on=r>L
S=[];i=int(a0*100);E=min(len(on),int(b0*100))
while i<E:
  if on[i]:
    j=i
    while j<E and on[j]:j+=1
    if j-i>=4:
      if S and i/100-S[-1][1]<G:S[-1][1]=j/100
      else:S.append([i/100,j/100])
    i=j
  else:i+=1
S=[[max(a0,x-.07),min(b0,y+.11)] for x,y in S if y-x>.12]
U=[]
for x,y in S:
  if U and x<=U[-1][1]+.02:U[-1][1]=max(U[-1][1],y)
  else:U.append([x,y])
S=U
json.dump(S,open(f"{d}/seg.json","w"));W=json.load(open(f"{d}/words.json",encoding="utf8"))
print(len(S),"trechos |",round(sum(y-x for x,y in S),1),"s de",b0-a0)
print("cortado:",[f"{S[i][1]:.2f}-{S[i+1][0]:.2f}" for i in range(len(S)-1)])
print("CONFERIR palavras quase todas fora:",[(w,s,e) for w,s,e in W if a0<=s<b0 and sum(max(0,min(e,y)-max(s,x)) for x,y in S)<.35*(e-s)])
