"""Smoke test a running CPU service. Persists one benchmark.

Usage: live_cpu.py URL [FILE], where FILE receives the benchmark record.
"""
import json,sys,urllib.request
def call(endpoint,payload=None):
    req=urllib.request.Request(sys.argv[1]+'/api/'+endpoint,data=payload,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=60) as response:
        return json.load(response)
assert call('ready')['ready']
assert call('status')['hardware']['cuda'] is None
keys=['torch','tree','onnx','fused','int8']
for key in keys:
    sample=call('infer/'+key,b'')
    assert len(sample['map'])==len(sample['raw'])==24576
    assert sample['map']==[min(max(v,0),1) for v in sample['raw']]
record=call('benchmark?batch=1024',json.dumps(keys).encode())
assert record['status']=='passed',record.get('error')
assert len(record['results'])==len(keys)
assert call('report/'+record['id'])==record
assert [r['engine'] for r in record['results']]==keys
if len(sys.argv)>2:
    with open(sys.argv[2],'w') as f:
        json.dump(record,f)
print('Synthetic benchmark',record['id'],'batch',record['batch'],record['hardware']['cpu'],record['hardware']['os'])
print('| Engine | P50 ms | P95 ms | P99 ms | Spectra/s | MAE | Raw MAE | Raw max delta | Out of range |')
print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
for r in record['results']:
    print(f"| {r['engine']} | {r['p50']:.5f} | {r['p95']:.5f} | {r['p99']:.5f} | {r['spectra_s']} | {r['mae']:.6f} | {r['raw_mae']:.6f} | {r['max_delta']:.3g} | {r['out_of_range']} |")
