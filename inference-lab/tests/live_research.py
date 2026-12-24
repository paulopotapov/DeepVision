"""Import spectra into a running service, run a study and check its record.

Usage: live_research.py URL EXPORT
"""
import json,random,sys,urllib.error,urllib.parse,urllib.request
def call(endpoint,data=None,raw=False):
    req=urllib.request.Request(sys.argv[1]+'/api/'+endpoint,data=data,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=600) as response:
        return response.read() if raw else json.load(response)
def study(external):
    return call('research/study',json.dumps(dict(train=[dict(name='synthetic-study')],external=[dict(name=n) for n in external])).encode())
draw=random.Random(7)
rows=[[draw.uniform(.2,.9) for _ in range(3)] for _ in range(200)]
query=dict(name='live-random',fmt='csv',kind='simulated',source='Random numbers from the live check',authorization='Generated here',non_patient='true')
call('research/import?'+urllib.parse.urlencode(query),'\n'.join(['r660,r730,r850',*(','.join(map(str,r)) for r in rows)]).encode())
try:
    call('research/import?'+urllib.parse.urlencode({**query,'non_patient':'false'}),b'r660,r730,r850\n.4,.5,.6')
    raise AssertionError('Accepted data without the non-patient declaration')
except urllib.error.HTTPError as exc:
    assert exc.code==422
before=call('registry')
done=study(['live-random'])
assert done['status']=='passed',done.get('error')
assert call('trace/'+done['id'])['complete']
after=call('registry')
assert (before['active'],before['versions'])==(after['active'],after['versions']),'A study changed the deployable models'
mine=[c for c in after['candidates'] if c['experiment']==done['id']]
assert [c['sha256'] for c in mine]==[a['sha256'] for a in done['provenance']['artifacts']]!=[],'A trained model was not recorded as a candidate'
print(len(mine),'models recorded as candidates, none deployable')
for e in done['study']['results']['evaluations']:
    print(e['family'],'trained on',e['source'],'evaluated on',e['target'],f"MAE {e['mae']:.4f}, constant {e['baseline_mae']:.4f}, coverage {e['coverage']:.1%}" if 'mae' in e else 'no labels',f"outside training range {e['outside']:.1%}")
with open(sys.argv[2],'wb') as f:
    f.write(call('export/'+done['id'],raw=True))
