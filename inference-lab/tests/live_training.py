"""Trace and export the latest training run of a running service.

Usage: live_training.py URL EXPORT
"""
import json,sys,urllib.request
def get(endpoint):
    with urllib.request.urlopen(sys.argv[1]+'/api/'+endpoint,timeout=60) as response:
        return response.read()
runs=[r for r in json.loads(get('status'))['history'] if r['kind']=='training']
assert runs and runs[0]['status']=='passed',runs[:1]
traced=json.loads(get('trace/'+runs[0]['id']))
assert traced['complete'],traced['problems']
data=get('export/'+runs[0]['id'])
with open(sys.argv[2],'wb') as f:
    f.write(data)
print('Exported training',runs[0]['id'],len(data),'bytes, created',' '.join(f"{v['model']}=v{v['version']}" for v in traced['provenance']['outputs']))
