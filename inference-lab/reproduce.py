"""Check an extracted experiment export and recompute its quality metrics.

Usage: python code/reproduce.py [--tolerance T] [--retrain]
Exit status: 0 reproduced, 1 different or damaged, 2 some engine could not run here.
"""
import argparse,hashlib,io,json,sys
from pathlib import Path

def damaged(root):
    """Compare the files present with the manifest, before importing any of them."""
    manifest=json.loads((root/'MANIFEST.json').read_text())
    present={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts}-{'MANIFEST.json'}
    problems=[f'{name}: missing' for name in manifest.keys()-present]+[f'{name}: not in the manifest' for name in present-manifest.keys()]
    return sorted(problems+[f'{name}: SHA-256 mismatch' for name in manifest.keys()&present if hashlib.sha256((root/name).read_bytes()).hexdigest()!=manifest[name]])

def study(record,contents,root,tolerance,retrain):
    """Evaluate the stored models of a study again, and optionally train them again first."""
    import datasets,research
    s,p=record['study'],record['provenance']
    shas={d['name']:d['sha256'] for d in p['datasets']}
    train,external=([datasets.Data(n,contents[shas[n]],s['datasets'][n]['columns']) for n in s[role]] for role in ('train','external'))
    models={}
    for a in p['artifacts']:
        models.setdefault((a['source'],a['family']),[]).append((root/'research'/a['name']).read_bytes())
    splits={x['source']:datasets.thaw((root/'splits'/f"{x['source']}.npy").read_bytes()) for x in p['splits']}
    found=research.analyse(models,train,external,s['protocol'],splits)
    problems=research.differences(s['results'],found,tolerance)
    print('REPRODUCED' if not problems else 'DIFFERENT ',f"{len(s['results']['evaluations'])} evaluations with the stored models")
    for problem in problems[:20]:
        print(problem)
    if retrain:
        again=research.analyse(research.fit(train,external,s['protocol'],splits),train,external,s['protocol'],splits)
        worst=max(abs(a['mae']-b['mae']) for a,b in zip(s['results']['evaluations'],again['evaluations']) if 'mae' in a)
        # Training repeats exactly on one platform. Elsewhere rounding differs, so this is a weaker check
        print('REPRODUCED' if worst<=.01 else 'DIFFERENT ',f'after training again. Largest MAE difference {worst:.3g}, accepted .01')
        problems+=[worst] if worst>.01 else []
    return int(bool(problems))

def main():
    args=argparse.ArgumentParser(description='Recompute the quality metrics of an exported experiment.')
    args.add_argument('--tolerance',type=float,default=1e-6,help='largest accepted absolute difference (default: 1e-6)')
    args.add_argument('--retrain',action='store_true',help='for a study, also train its models again')
    options=args.parse_args()
    tolerance=options.tolerance
    root=Path(__file__).resolve().parent.parent
    problems=damaged(root)
    if problems:
        print('\n'.join(problems))
        return 1
    print('Files match the manifest')
    sys.dont_write_bytecode=True
    import numpy as np
    import engines,provenance
    record=json.loads((root/'record.json').read_text())
    p=record['provenance']
    here,there=provenance.packages()['packages'],p['environment']['packages']
    changed=[f'{n} {there[n]} -> {here.get(n)}' for n in there if here.get(n)!=there[n]]
    print('Package differences:',', '.join(changed) or 'none')
    contents={hashlib.sha256(f.read_bytes()).hexdigest():f.read_bytes() for d in ('artifacts','datasets') if (root/d).is_dir() for f in (root/d).iterdir()}
    if 'study' in record:
        return study(record,contents,root,tolerance,options.retrain)
    result=0
    for item in p['evaluations']:
        label=f"{item['engine']} v{item['model']['version']} on {item['dataset']['name']} v{item['dataset']['version']}"
        if item['engine'] in engines.gpu and not engines.usable(item['engine']):
            print('SKIPPED   ',label,'- GPU unavailable')
            result=result or 2
            continue
        table=np.load(io.BytesIO(contents[item['dataset']['sha256']]),allow_pickle=False)
        metrics=engines.evaluate(engines.build(item['engine'],contents[item['model']['sha256']]),engines.build('torch',contents[item['reference']['sha256']]),table[:,:3],table[:,3:],item['batch'])
        worst=max(abs(metrics[k]-v) for k,v in item['metrics'].items())
        print('REPRODUCED' if worst<=tolerance else 'DIFFERENT ',label,f"- MAE {metrics['mae']:.6f}, largest metric difference {worst:.3g}")
        if worst>tolerance:
            result=1
    return result

if __name__=='__main__':
    sys.exit(main())
