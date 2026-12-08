import json,sys,time,urllib.request,hashlib
text=open('realprompt.txt').read()
body={"model":"q4","messages":[{"role":"user","content":"Summarise the following document in detail.\n\n"+text}],"temperature":0,"max_tokens":200,"stream":True,"stream_options":{"include_usage":True}}
res=[]
for rep in range(3):
    # vary the head slightly so the prefix cache cannot skip the prefill on the second rep
    body["messages"][0]["content"]=f"[{rep}] Summarise the following document in detail.\n\n"+text
    req=urllib.request.Request("http://127.0.0.1:8099/v1/chat/completions",data=json.dumps(body).encode(),headers={"content-type":"application/json"})
    t0=time.time(); first=None; n=0; usage=None; out=[]
    with urllib.request.urlopen(req,timeout=600) as r:
        for line in r:
            line=line.decode().strip()
            if not line.startswith("data:") or line=="data: [DONE]": continue
            d=json.loads(line[5:])
            if d.get("usage"): usage=d["usage"]
            ch=d.get("choices") or []
            if ch and (ch[0].get("delta",{}).get("content") or ch[0].get("delta",{}).get("reasoning_content")):
                n+=1; out.append((ch[0]["delta"].get("content") or "")+"|"+(ch[0]["delta"].get("reasoning_content") or ""))
                if first is None: first=time.time()
    t1=time.time()
    pt=usage["prompt_tokens"] if usage else None
    print(f"rep {rep}: prompt_tokens={pt} ttft={first-t0:.2f}s chunks={n} decode={(n-1)/(t1-first):.1f} tok/s prefill~{(pt or 0)/(first-t0):.0f} tok/s text {hashlib.sha256("".join(out).encode()).hexdigest()[:12]}")
