"""Smoke test a running CPU service. Persists one benchmark."""
import json,sys,urllib.request
def call(endpoint,payload=None):
    req=urllib.request.Request(sys.argv[1]+'/api/'+endpoint,data=payload,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=60) as response:
        return json.load(response)
assert call('ready')['ready']
assert call('status')['hardware']['cuda'] is None
sample=call('infer/torch',b'')
assert len(sample['map'])==24576
keys=['torch','tree','onnx','fused','int8']
record=call('benchmark?batch=1024',json.dumps(keys).encode())
assert record['status']=='passed',record.get('error')
assert len(record['results'])==len(keys)
assert call('report/'+record['id'])==record
print(record['id'])
