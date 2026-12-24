"""Command line for the model registry. Run it with --help."""
import argparse,json,sys
from pathlib import Path
import registry
import server

def finish(record):
    if record['status']!='passed':
        raise registry.Conflict(record['error'])
    return record

def convert_all(torch_version=None):
    """Create and validate ONNX, fused and INT8 candidates from one PyTorch version."""
    onnx=None
    for key in ('onnx','fused','int8'):
        record=finish(server.experiment('conversion',[key],0,source=torch_version if key=='onnx' else onnx))
        made=record['provenance']['outputs'][0]
        onnx=onnx or made['version']
        print(f"{key} v{made['version']} passed: {json.dumps(record['validation'])}")

def show():
    data=registry.overview()
    active={r['id']:r['members'] for r in data['releases']}.get(data['active'],{})
    print('Active release',data['active'])
    for v in data['versions']:
        checks=v['validations']
        state='passed' if checks and checks[-1]['passed'] else 'failed' if checks else 'none'
        print(f"{'*' if active.get(v['model'])==v['version'] else ' '} {v['model']:6} v{v['version']}  {v['sha256'][:12]}  {v['origin']:9} last validation: {state}")
    for r in data['releases']:
        source=f" of release {r['source']}" if r['source'] else ''
        print(f"release {r['id']}  {r['created'][:19]}  {r['action']}{source}  {' '.join(f'{m}={n}' for m,n in r['members'].items())}")
    for d in data['datasets']:
        print(f"dataset {d['name']} v{d['version']}  {d['sha256'][:12]}  {d['detail']['rows']} rows")

def pair(text):
    model,_,number=text.partition('=')
    if model not in registry.seeds or not number.isdigit():
        raise argparse.ArgumentTypeError(f'{text!r} is not MODEL=VERSION')
    return model,int(number)

def main():
    parser=argparse.ArgumentParser(description='Manage model versions. Conversion and validation need the web server to be stopped.')
    commands=parser.add_subparsers(dest='command',required=True)
    commands.add_parser('list',help='show versions, releases and datasets')
    commands.add_parser('verify',help='re-hash every stored object')
    c=commands.add_parser('convert',help='create ONNX, fused and INT8 candidates')
    c.add_argument('--torch',type=int,help='PyTorch version (default: active)')
    c=commands.add_parser('validate',help='validate an existing version')
    c.add_argument('model',choices=registry.seeds)
    c.add_argument('version',type=int)
    c.add_argument('--reference',type=int,help='PyTorch version to compare with (default: the one it derives from)')
    c=commands.add_parser('promote',help='activate validated versions together')
    c.add_argument('versions',nargs='+',type=pair,metavar='MODEL=VERSION')
    c.add_argument('--note',default='')
    c=commands.add_parser('rollback',help='activate the models of an earlier release')
    c.add_argument('release',type=int)
    c.add_argument('--note',default='')
    c=commands.add_parser('trace',help='check what an experiment identifies')
    c.add_argument('id')
    c=commands.add_parser('export',help='write a reproducible zip of an experiment')
    c.add_argument('id')
    c.add_argument('file')
    a=parser.parse_args()
    if a.command=='list':
        show()
    elif a.command=='verify':
        problems=registry.verify()
        print('\n'.join(problems) or 'All stored objects match their SHA-256')
        return bool(problems)
    elif a.command=='convert':
        convert_all(a.torch)
    elif a.command=='validate':
        print(json.dumps(finish(server.experiment('validation',[a.model],0,source=a.version,reference=a.reference))['validation']))
    elif a.command=='promote':
        print('Active release',server.promote(server.Promotion(members=dict(a.versions),note=a.note))['active'])
    elif a.command=='rollback':
        print('Active release',server.rollback(server.Rollback(release=a.release,note=a.note))['active'])
    elif a.command=='trace':
        result=server.provenance.trace(server.record(a.id))
        print(json.dumps(result,indent=1))
        return not result['complete']
    else:
        Path(a.file).write_bytes(server.provenance.bundle(server.record(a.id)))
        print('Wrote',a.file)

if __name__=='__main__':
    try:
        sys.exit(main())
    except (registry.Conflict,registry.NotFound,registry.IntegrityError,ValueError,server.HTTPException) as exc:
        sys.exit(f"Error: {getattr(exc,'detail',exc)}")
