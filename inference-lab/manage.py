"""Command line for the model registry. Run it with --help."""
import argparse,json,sys
from pathlib import Path
import datasets,registry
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
    for c in data['candidates']:
        print(f"candidate {c['name']}  {c['sha256'][:12]}  study {c['experiment'][:12]}  not deployable")

adapters=('pmcx-run','mcx-grid','csv','image','band-images')

def import_data(a):
    datasets.check_name(a.name)
    if a.format in ('pmcx-run','mcx-grid'):
        made=(datasets.pmcx_run if a.format=='pmcx-run' else datasets.mcx_grid)(*a.paths)
    elif len(a.paths)>1:
        raise ValueError(f'{a.format} takes one path')
    elif a.format=='band-images':
        made=datasets.band_images(a.paths[0],a.name)
    else:
        made=(datasets.spectra_csv if a.format=='csv' else datasets.image)(Path(a.paths[0]).read_bytes(),a.name)
    v=datasets.register(a.name,made,a.kind,a.source,a.authorization,a.non_patient)
    print(f"{v['name']} v{v['version']}: {v['detail']['rows']} spectra from {v['detail']['samples']} samples, {'labeled' if v['detail']['labeled'] else 'no labels'}, SHA-256 {v['sha256']}")

def show_acceleration(record):
    found=record['acceleration']
    print(f"{'engine':9}{'batch':>7}{'P50 ms':>10}{'P95 ms':>10}{'P99 ms':>10}{'total P50':>11}{'spectra/s':>12}{'max delta':>11}")
    for row in found['engines']:
        for b in row.get('batches',[]):
            print(f"{row['engine']:9}{b['batch']:7}{b['p50']:10.4f}{b['p95']:10.4f}{b['p99']:10.4f}{b['total_p50']:11.4f}{b['spectra_s']:12}{b['max_delta']:11.3g}")
        print(f"{row['engine']:9}{ {True:'equivalent',False:'FAILED: '+str(row['error']),None:'independent model'}[row['equivalent']]}")
    for c in found['comparisons']:
        print(f"{c['engine']} at batch {c['batch']}: {c['verdict']} than {c['reference']} ({c['ratio']:.2f}x)" if c['verdict']!='no clear difference' else f"{c['engine']} at batch {c['batch']}: no clear difference from {c['reference']}")
    print('CPU engines used one thread. The record also holds ONNX times for more threads')
    print('Measurement',record['id'])

def pair(text):
    model,_,number=text.partition('=')
    if model not in registry.seeds or not number.isdigit():
        raise argparse.ArgumentTypeError(f'{text!r} is not MODEL=VERSION')
    return model,int(number)

def main():
    parser=argparse.ArgumentParser(description='Manage model versions. Conversion, validation and studies need the web server to be idle.')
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
    c=commands.add_parser('import',help='store simulations, spectra or an image as a research dataset')
    c.add_argument('name')
    c.add_argument('format',choices=adapters,help='pmcx-run and mcx-grid read folders, band-images a file prefix')
    c.add_argument('paths',nargs='+')
    c.add_argument('--kind',required=True,choices=datasets.kinds)
    c.add_argument('--source',required=True,help='where the data come from')
    c.add_argument('--authorization',required=True,help='why they may be used here')
    c.add_argument('--non-patient',action='store_true',help='confirm that no patient data are included (required)')
    c=commands.add_parser('study',help='train on each source and compare the models')
    c.add_argument('--train',nargs='+',required=True,metavar='NAME')
    c.add_argument('--external',nargs='*',default=[],metavar='NAME')
    c=commands.add_parser('accelerate',help='measure engines in isolated processes and validate accelerated ones')
    c.add_argument('engines',nargs='*',help='default: every engine that this computer can run')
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
    elif a.command=='import':
        import_data(a)
    elif a.command=='accelerate':
        show_acceleration(finish(server.accelerate(a.engines or None)))
    elif a.command=='study':
        record=finish(server.study(server.Study(train=[dict(name=n) for n in a.train],external=[dict(name=n) for n in a.external])))
        for f in record['study']['results']['findings']:
            print('supported    ' if f['supported'] else 'not supported',f['topic']+':',f['text'])
        print('Study',record['id'])
    else:
        Path(a.file).write_bytes(server.provenance.bundle(server.record(a.id)))
        print('Wrote',a.file)

if __name__=='__main__':
    try:
        sys.exit(main())
    except (registry.Conflict,registry.NotFound,registry.IntegrityError,ValueError,OSError,server.HTTPException) as exc:
        sys.exit(f"Error: {getattr(exc,'detail',exc)}")
