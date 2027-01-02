"""Two chats take turns on one server: seconds to the first letter of every answer.

    python3 scripts/chats_take_turns.py --lithium target/release/lithium --model FILE.gguf --limit 1200 \\
        --serve-args "--chats-cache 2G --home DIR" -o out.json

On Linux with systemd the server runs in a control group with the same hard limit. Python standard library only."""
import argparse,json,os,subprocess,time,urllib.request
a=argparse.ArgumentParser(); a.add_argument('--lithium'); a.add_argument('--model'); a.add_argument('--limit',type=int); a.add_argument('--rounds',type=int,default=3); a.add_argument('--tokens',type=int,default=24); a.add_argument('--serve-args',default=''); a.add_argument('-o'); a=a.parse_args()
PARTS=["The harbour master keeps a log of every ship that enters the bay, with its flag, cargo, draught and the hour of the tide.","Each entry is checked against the signal book, and errors are struck out in red ink but never erased.","When fog closes the channel, the pilot boat waits behind the breakwater until the horn has sounded three times.","Salt, timber and copper pay different dues, and a ship that carries all three is charged for the heaviest."]
DOCS=[" ".join(f"Rule {i+1}. {PARTS[(i+k)%4]}" for i in range(12)) for k in (0,2)]
ASK=["What is written in the log?","What happens in fog?","Which goods pay dues?","Who checks the entries?"]
def post(port,msgs):
    r=urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',json.dumps(dict(messages=msgs,max_tokens=a.tokens,temperature=0,stream=True)).encode(),{'Content-Type':'application/json'})
    t=time.time(); first=None; text=''; last=None
    for l in urllib.request.urlopen(r,timeout=1200):
        if not l.startswith(b'data: ') or b'[DONE]' in l: continue
        d=json.loads(l[6:]); last=d
        c=(d.get('choices') or [{}])[0].get('delta',{}).get('content')
        if c:
            first=first or time.time()-t; text+=c
    return first,time.time()-t,text,last
port=8123
cmd=(['systemd-run','--user','--scope','--quiet','-p',f'MemoryMax={a.limit}M','-p','MemorySwapMax=0'] if os.path.exists('/run/systemd/system') else [])+[a.lithium,'serve',a.model,'--memory',f'{a.limit}M','--context','2048','--address',f'127.0.0.1:{port}']+a.serve_args.split()
p=subprocess.Popen(cmd,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True)
try:
    for _ in range(300):
        try: urllib.request.urlopen(f'http://127.0.0.1:{port}/health',timeout=2); break
        except Exception:
            if p.poll() is not None: raise SystemExit(p.stderr.read()[-800:])
            time.sleep(1)
    rows=[]; chats=[[dict(role='system',content='Answer in one sentence.\n'+d)] for d in DOCS]
    for r in range(a.rounds):
        for c,m in enumerate(chats):
            m.append(dict(role='user',content=ASK[r])); f,t,x,last=post(port,m); m.append(dict(role='assistant',content=x))
            rows.append(dict(round=r+1,chat='AB'[c],first_s=f,total_s=t,text=x,usage=last.get('usage'),timings=last.get('lithium') or last.get('timings')))
            s=f"round {r+1} chat {'AB'[c]}  first letter {f:.2f} s  all {t:.2f} s  {rows[-1]['usage']}"; print(s,flush=True)
    if a.o: json.dump(rows,open(a.o,'w'),indent=1)
finally: p.terminate(); p.wait()
