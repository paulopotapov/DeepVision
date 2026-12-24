"""Check the registry of a running CPU service from end to end.

Usage: live_registry.py URL EXPORT   convert, promote, roll back and export a benchmark
       live_registry.py URL --after  confirm the history and exports after a restart
"""
import io,json,sys,urllib.error,urllib.request,zipfile
def call(endpoint,payload=None,raw=False):
    data=None if payload is None else json.dumps(payload).encode()
    req=urllib.request.Request(sys.argv[1]+'/api/'+endpoint,data=data,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=60) as response:
        return response.read() if raw else json.load(response)
def members(overview):
    return next(r['members'] for r in overview['releases'] if r['id']==overview['active'])
def experiment(endpoint,payload):
    r=call(endpoint,payload)
    assert r['status']=='passed',r.get('error')
    traced=call('trace/'+r['id'])
    assert traced['complete'],traced['problems']
    return r

before=call('registry')
if sys.argv[2]=='--after':
    assert [r['action'] for r in before['releases']][:2]==['rollback','promotion']
    done=next(r for r in call('status')['history'] if r['kind']=='benchmark' and 'provenance' in r)
    assert call('trace/'+done['id'])['complete']
    assert call('registry/verify')=={'intact':True,'problems':[]}
    print('After restart: release',before['active'],'active, history and stored files intact')
    sys.exit()

start=members(before)
made=experiment('convert/fused',{})['provenance']['outputs'][0]['version']
assert members(call('registry'))==start,'Conversion changed the active release'
if made==start['fused']:
    # Same bytes as the active version, so there is nothing new to promote
    raise SystemExit('Conversion reproduced the active graph. Promotion was not exercised')
promoted=call('registry/promote',{'members':{'fused':made},'expected':before['active'],'note':'Live check'})
assert members(promoted)=={**start,'fused':made}
try:
    call('registry/promote',{'members':{'fused':start['fused']},'expected':before['active']})
    raise SystemExit('An outdated promotion was accepted')
except urllib.error.HTTPError as exc:
    assert exc.code==409
record=experiment('benchmark?batch=1024',['torch','tree','onnx','fused','int8'])
assert {r['engine']:r['version'] for r in record['results']}=={**start,'fused':made}
back=call('registry/rollback',{'release':before['active'],'expected':promoted['active']})
assert members(back)==start
data=call('export/'+record['id'],raw=True)
assert json.loads(zipfile.ZipFile(io.BytesIO(data)).read('record.json'))==record
with open(sys.argv[2],'wb') as f:
    f.write(data)
print(f"Converted fused v{made}, promoted it as release {promoted['active']}, rolled back as release {back['active']}")
print('Exported benchmark',record['id'],len(data),'bytes, commit',record['provenance']['code']['commit'],'unpinned packages:',record['provenance']['environment']['unpinned'] or 'none')
