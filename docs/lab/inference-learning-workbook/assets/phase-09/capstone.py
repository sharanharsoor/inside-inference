"""Record a direct and a routed result with the same synthetic prompt."""
import argparse, json, time, http.client, pathlib
def ask(port, path, payload=None):
    c=http.client.HTTPConnection("127.0.0.1", port,timeout=25)
    t=time.perf_counter()
    try:
        c.request('POST' if payload else 'GET',path,json.dumps(payload) if payload else None,{'Content-Type':'application/json'})
        resp=c.getresponse()
        text=resp.read().decode()
        headers={k.lower():v for k,v in resp.getheaders() if k.lower().startswith(('x-vsr-', 'x-request-id','x-envoy-upstream'))}
        try:r=json.loads(text)
        except ValueError:r={}
        first=(r.get('choices') or [{}])[0]
        return dict(status=resp.status,ms=round(1000*(time.perf_counter()-t),2),headers=headers,model=r.get('model'),
                    answer=(first.get('message') or {}).get('content'),usage=r.get('usage'),health=r.get('status'),
                    error=(r.get('error') or {}).get("type") if isinstance(r.get('error'),dict) else None)
    except (OSError,http.client.HTTPException) as e:return dict(status=None,error=type(e).__name__)
    finally:c.close()
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--port',type=int,default=18010)
    a.add_argument('--stage',choices=['healthy','down','restored'],required=True)
    a.add_argument('--output',type=pathlib.Path,required=True)
    opts=a.parse_args()
    prompts=['Reply only with the word Blue.','Name the capital of France.','What is 14 plus 8? Answer with a number.']
    rows=[]
    for prompt in prompts[:3 if opts.stage=='healthy' else 1]:
        r={'input':prompt}
        for mode,port,model in [('direct',opts.port,'lab-engine'),('routed',9099,'auto')]:
            r[mode]=ask(port,'/v1/chat/completions',{'model':model, 'messages':[dict(role='user',content=prompt)],'temperature':0,'max_tokens':40,'stream':False})
        r['management']=ask(8280,'/health')
        print(r['direct']['status'],r['routed']['status'],r['management']['status'],r['routed'].get('answer'),r['routed'].get('error'))
        rows.append(r)
    with opts.output.open("x") as f:json.dump(rows,f,indent=2)
    for r in rows:
        assert r['management']['status']==200
        if opts.stage=='down':
            assert r['direct']['status'] is None and r['routed']['status'] in (502,503,504)
        else:
            assert r['direct']['status']==r['routed']['status']==200
            assert r['direct']['answer'] and r['routed']['answer']
            assert r['routed']['headers'].get('x-vsr-selected-decision')=='local-default'
            assert r['routed']['headers'].get('x-vsr-selected-model')=='local-engine-lab'
if __name__=='__main__':main()
