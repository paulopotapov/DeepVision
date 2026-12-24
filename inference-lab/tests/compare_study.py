"""Compare the newest local study with a recorded one, in Markdown.

Usage: compare_study.py RECORD, from the folder that holds experiments/.
Fails if any MAE differs by more than .01, or if the data differ in size.
"""
import json,sys
from pathlib import Path
recorded=json.loads(Path(sys.argv[1]).read_text())
studies=[r for r in (json.loads(p.read_text()) for p in Path('experiments').glob('*.json')) if r['kind']=='study' and r['status']=='passed']
new=max(studies,key=lambda r:r['date'])
sizes=lambda r:{n:(v['rows'],v['samples'],v['files_sha256'] if 'files_sha256' in v else None) for n,v in r['study']['datasets'].items()}
assert sizes(new)==sizes(recorded),'The datasets differ'
assert new['study']['protocol']==recorded['study']['protocol'],'The protocols differ'
same=sum(a==b for a,b in zip(new['provenance']['datasets'],recorded['provenance']['datasets']))
print(f"{len(sizes(new))} datasets read from the same source files, {same} with identical tables\n")
print('| Family | Trained on | Evaluated on | Recorded MAE | This run | Constant |\n|---|---|---|---:|---:|---:|')
worst=0
for a,b in zip(recorded['study']['results']['evaluations'],new['study']['results']['evaluations'],strict=True):
    key=('family','source','target','matched')
    assert [a[k] for k in key]==[b[k] for k in key]
    worst=max(worst,abs(a['mae']-b['mae']))
    print('|',a['family'],'|',a['source'],'|',a['target']+(', matched bands' if a['matched'] else ''),f"| {a['mae']:.4f} | {b['mae']:.4f} | {b['baseline_mae']:.4f} |")
print(f'\nLargest MAE difference: {worst:.2g}')
assert worst<=.01,'The results differ'
