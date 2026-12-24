"""Check an extracted experiment export and recompute its quality metrics.

Usage: python code/reproduce.py [--tolerance T]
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

def main():
    args=argparse.ArgumentParser(description='Recompute the quality metrics of an exported experiment.')
    args.add_argument('--tolerance',type=float,default=1e-6,help='largest accepted absolute difference (default: 1e-6)')
    tolerance=args.parse_args().tolerance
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
    contents={hashlib.sha256(f.read_bytes()).hexdigest():f.read_bytes() for d in ('artifacts','datasets') for f in (root/d).iterdir()}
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
