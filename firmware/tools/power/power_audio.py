# power_audio.py RUN_SECONDS LEVEL_DB [modes] : demo audio sent straight into the board over USB
# (mixed with its microphone), one run per mode; power from meterd.py's meter_now.json
import serial,time,sys,json,threading,wave
from pathlib import Path
import numpy as np
RUN=float(sys.argv[1]); LEVEL=float(sys.argv[2]); SRC=sys.argv[3]; MODES=sys.argv[4] if len(sys.argv)>4 else 'agl'
NOISE_DBFS=-85.0   # quiet-room floor (INMP441 self-noise is about -87 dBFS)
w=wave.open(str(Path(__file__).resolve().parents[3]/'demo_sounds'/'all_demo.wav')); assert w.getframerate()==16000 and w.getnchannels()==1
pcm=np.frombuffer(w.readframes(w.getnframes()),np.int16).astype(np.float32)*10**(LEVEL/20)
if SRC=='quiet': pcm=pcm*0
pcm=pcm+np.random.default_rng(0).normal(0,32768*10**(NOISE_DBFS/20),len(pcm))
pcm=np.clip(pcm,-32768,32767).astype('<i2').tobytes()
def meter():
    d=json.load(open('meter_now.json'))
    if time.time()-d['t']>3: raise SystemExit('meter logger stopped')
    return d
s=serial.Serial('/dev/ttyACM0',921600,timeout=0.3)
stop=threading.Event()
def feed():
    s.write(b'I'); time.sleep(0.05)
    CH=640; pos=0; t0=time.time(); sent=0                # 20 ms chunks, kept ~0.5 s ahead
    while not stop.is_set():
        if sent/32000 < time.time()-t0+0.5:
            c=pcm[pos:pos+CH]; pos+=CH
            if pos>=len(pcm): pos=0
            s.write(c); sent+=len(c)
        else: time.sleep(0.005)
log=open('power_log2.txt','a'); res=[]
for k in MODES:
    s.write(k.encode()); time.sleep(5); s.reset_input_buffer(); s.write(b'z'); time.sleep(0.2)
    stop.clear(); th=threading.Thread(target=feed); th.start()
    a=meter(); t0=time.time(); last=None; alerts={}
    while time.time()-t0<RUN:
        l=s.readline().decode(errors='replace').strip()
        if l.startswith('[stats]'): last=l
        if '>>> ALERT' in l: c=l.split('>>> ALERT')[1].strip(); alerts[c]=alerts.get(c,0)+1
    b=meter(); stop.set(); th.join(); time.sleep(1.0)    # 300 ms quiet ends injection on the board
    n=b['n']-a['n']
    if n<RUN*100*0.9: print(f'WARNING: meter gave only {n} samples ({n/RUN:.0f}/s); run not valid',flush=True)
    if n==0: n=1
    r=dict(mode=k,audio=SRC,level_db=LEVEL,mW=round(1000*(b['e']-a['e'])/(n*0.01),1),V=round((b['v']-a['v'])/n,4),
           mA=round(1000*(b['a']-a['a'])/n,2),samples=n,alerts=alerts,meter_reinits=b['reinits'],stats=last)
    res.append(r); l=json.dumps(r); print(l,flush=True); log.write(l+'\n'); log.flush()
    while s.in_waiting: print('  ',s.readline().decode(errors='replace').strip())
print('done')
