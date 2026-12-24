"""Registry, promotion, rollback, provenance and exports. CPU engines and synthetic data only."""
import io,json,multiprocessing,os,sqlite3,subprocess,sys,unittest,zipfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import engines as e
import provenance
import registry
import server as s
from test_lab import Isolated,damage

def add_together(folder,start,i):
    os.chdir(folder)
    start.wait()
    registry.add_version('tree',f'model {i}'.encode(),'test',None,{})

class Registry(Isolated):
    def post(self,url,status=200,**body):
        r=self.c.post('/api/'+url,json=body or None)
        self.assertEqual(r.status_code,status,r.text)
        return r.json()
    def members(self):
        return {m:v['version'] for m,v in registry.current()['members'].items()}
    def new_torch(self):
        """A slightly different, still accurate PyTorch model. Returns its version."""
        m=e.reference(io.BytesIO(registry.get(e.active('torch')['sha256'])))
        with e.torch.no_grad():
            m[4].bias+=.01
        out=io.BytesIO()
        e.torch.save(m.state_dict(),out)
        return registry.add_version('torch',out.getvalue(),'test',None,{})
    def family(self):
        """Register and validate a complete set of models from a new PyTorch version."""
        n=self.new_torch()['version']
        self.assertEqual(self.post(f'registry/validate/torch/{n}')['status'],'passed')
        made={'torch':n}
        for k in ('onnx','fused','int8'):
            r=self.post(f"convert/{k}?source={n if k=='onnx' else made['onnx']}")
            self.assertEqual(r['status'],'passed',r)
            made[k]=r['provenance']['outputs'][0]['version']
        return made

    # Versions and storage
    def test_first_start_imports_shipped_models(self):
        release=registry.current()
        self.assertEqual((release['id'],set(self.members().values())),(1,{1}))
        for model,name in registry.seeds.items():
            self.assertEqual(registry.get(release['members'][model]['sha256']),Path('models',name).read_bytes())
        registry.adopt()
        self.assertEqual(len(registry.overview()['versions']),5)
    def test_changed_file_becomes_inactive_candidate(self):
        before=registry.current()
        Path('models/tree.ubj').write_bytes(b'something else')
        registry.adopt()
        self.assertEqual(registry.current(),before)
        self.assertEqual(registry.version('tree',2)['origin'],'imported')
        r=self.post('registry/validate/tree/2')
        self.assertEqual(r['status'],'failed')
        self.assertIn('failed validation',self.post('registry/promote',409,members={'tree':2})['detail'])
    def test_history_is_immutable(self):
        self.post('convert/onnx')
        db=sqlite3.connect('models/registry/registry.db')
        self.addCleanup(db.close)
        for table in registry.tables:
            self.assertGreater(db.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0],0,table)
            column=db.execute(f'SELECT * FROM {table}').description[0][0]
            for sql in (f'DELETE FROM {table}',f'UPDATE {table} SET {column}={column}'):
                with self.assertRaisesRegex(sqlite3.IntegrityError,'immutable'):
                    db.execute(sql)
    def test_registry_from_before_candidates_is_extended(self):
        registry.current()
        before=registry.overview()
        db=sqlite3.connect('models/registry/registry.db')
        db.executescript('DROP TABLE candidates; PRAGMA user_version=1;')
        db.close()
        self.assertEqual(registry.overview(),before)
        self.assertEqual(before['candidates'],[])
        registry.add_candidates('x',[dict(name='a',family='tree',sha256=registry.put(b'1'))])
        db=sqlite3.connect('models/registry/registry.db')
        with self.assertRaisesRegex(sqlite3.IntegrityError,'immutable'):
            db.execute('DELETE FROM candidates')
        db.close()
        self.assertEqual(len(registry.overview()['candidates']),1)
    def test_same_content_keeps_its_version(self):
        first=registry.add_version('tree',b'x','test',None,{})
        self.assertEqual(registry.add_version('tree',b'x','test',None,{'other':1}),first)
        self.assertEqual(registry.add_version('tree',b'y','test',None,{})['version'],first['version']+1)
    def test_concurrent_processes_get_distinct_versions(self):
        registry.current()
        context=multiprocessing.get_context('fork')
        start=context.Event()
        jobs=[context.Process(target=add_together,args=(os.getcwd(),start,i)) for i in range(8)]
        for j in jobs:
            j.start()
        start.set()
        for j in jobs:
            j.join(30)
            self.assertEqual(j.exitcode,0)
        found=[v['version'] for v in registry.overview()['versions'] if v['model']=='tree']
        self.assertEqual(found,list(range(1,10)))
    def test_failed_transaction_leaves_nothing(self):
        registry.current()
        with self.assertRaises(ZeroDivisionError):
            with registry.transaction() as db:
                registry.activate(db,'promotion',registry.members(db,1))
                1/0
        self.assertEqual(registry.current()['id'],1)
    def test_interrupted_write_leaves_no_object(self):
        with patch.object(registry.os,'replace',side_effect=OSError('disk full')):
            self.assertRaises(OSError,registry.put,b'partial')
        self.assertFalse(registry.path(registry.digest(b'partial')).exists())
        self.assertEqual(list(Path('models/registry/objects').glob('*.tmp')),[])
    def test_damage_is_detected_and_repaired_from_seed(self):
        self.assertTrue(self.c.get('/api/registry/verify').json()['intact'])
        damage(e.artifact('fused'))
        self.assertEqual(len(self.c.get('/api/registry/verify').json()['problems']),1)
        self.assertEqual(self.c.post('/api/infer/fused').status_code,503)
        r=self.c.post('/api/benchmark?batch=1024',json=['fused']).json()
        self.assertEqual((r['status'],r['results']),('failed',[]))
        with self.assertLogs(level='WARNING'):
            registry.adopt()
        self.assertTrue(self.c.get('/api/registry/verify').json()['intact'])
        self.assertEqual(self.c.post('/api/infer/fused').status_code,200)
    def test_damaged_database_is_reported(self):
        registry.current()
        Path('models/registry/registry.db').write_bytes(b'not a database'*100)
        self.assertEqual(self.c.get('/api/health').status_code,200)
        self.assertEqual(self.c.get('/api/ready').status_code,503)
        for url in ('status','registry'):
            r=self.c.get('/api/'+url)
            self.assertEqual((r.status_code,r.json()['detail']),(503,'Model registry unavailable'))

    # Promotion and rollback
    def test_conversion_does_not_change_active_models(self):
        before=registry.current()
        for k in ('onnx','fused','int8'):
            self.assertEqual(self.post('convert/'+k)['status'],'passed')
        self.assertEqual(registry.current(),before)
    def test_promotion_needs_validation(self):
        n=registry.add_version('tree',registry.get(e.active('tree')['sha256'])+b' ','test',None,{})['version']
        self.assertIn('no validation',self.post('registry/promote',409,members={'tree':n})['detail'])
        self.assertEqual(self.members()['tree'],1)
    def test_failed_gate_blocks_promotion(self):
        n=self.new_torch()['version']
        with patch.dict(e.gates,{'torch':{'mae':.001}}):
            r=self.post(f'registry/validate/torch/{n}')
        self.assertEqual(r['status'],'failed')
        self.assertIn('is above 0.001',r['error'])
        self.assertIn('failed validation',self.post('registry/promote',409,members={'torch':n})['detail'])
        # The latest result decides, in both directions
        self.assertEqual(self.post(f'registry/validate/torch/{n}')['status'],'passed')
        self.assertIn('fused v1 has no validation against torch',self.post('registry/promote',409,members={'torch':n})['detail'])
    def test_mismatched_family_is_rejected(self):
        made=self.family()
        # Valid against the new PyTorch model, but not against the active one
        self.assertIn('against torch v1',self.post('registry/promote',409,members={'onnx':made['onnx']})['detail'])
        r=self.post(f"registry/validate/onnx/{made['onnx']}?reference=1")
        self.assertEqual(r['status'],'failed')
        self.assertIn('max_delta',r['error'])
    def test_promote_and_roll_back_family(self):
        sample=lambda k:self.c.post('/api/infer/'+k).json()['raw']
        old={k:sample(k) for k in registry.seeds}
        made=self.family()
        self.assertEqual({k:sample(k) for k in old},old)
        self.assertEqual(self.post('registry/promote',members=made,expected=1,note='new family')['active'],2)
        self.assertEqual(self.members(),{**made,'tree':1})
        for k in old:
            self.assertEqual(sample(k)==old[k],k=='tree',k)
        r=self.c.post('/api/benchmark?batch=1024',json=['torch','onnx','fused','int8']).json()
        self.assertEqual(r['status'],'passed',r)
        self.assertEqual([x['version'] for x in r['results']],[made[k] for k in ('torch','onnx','fused','int8')])
        self.assertEqual(self.post('registry/rollback',release=1,expected=2)['active'],3)
        self.assertEqual({k:sample(k) for k in old},old)
        # A rollback is itself reversible, and nothing was removed
        self.assertEqual(self.post('registry/rollback',release=2)['active'],4)
        self.assertEqual([(x['id'],x['action'],x['source']) for x in registry.overview()['releases']],[(4,'rollback',2),(3,'rollback',1),(2,'promotion',None),(1,'initial',None)])
    def test_new_preprocessing_requires_new_validation(self):
        made=self.post('convert/fused')['provenance']['outputs'][0]['version']
        if made==1:
            self.skipTest('This platform reproduces the shipped fused graph')
        with patch.dict(provenance.processing,{'features':{**provenance.processing['features'],'sha256':'0'*64}}):
            self.assertIn('current preprocessing',self.post('registry/promote',409,members={'fused':made})['detail'])
        self.assertEqual(self.post('registry/promote',members={'fused':made})['active'],2)
    def test_outdated_or_invalid_requests(self):
        for url,status,body in (
            ('promote',409,dict(members={'tree':1})),
            ('promote',404,dict(members={'tree':9})),
            ('promote',409,dict(members={'tree':1},expected=7)),
            ('promote',422,dict(members={})),
            ('promote',422,dict(members={'cuda':1})),
            ('promote',422,dict(members={'tree':1},force=True)),
            ('rollback',404,dict(release=9)),
            ('rollback',409,dict(release=1)),
            ('rollback',422,dict(release=0))):
            with self.subTest(url=url,body=body):
                self.post('registry/'+url,status,**body)
        self.post('registry/validate/tree/9',404)
        self.post('convert/onnx?source=9',404)
        self.assertEqual(self.c.post('/api/registry/rollback',json={'release':1},headers={'Origin':'http://example.org'}).status_code,403)
        with s.lock:
            self.post('registry/rollback',409,release=1)
        self.assertEqual(registry.current()['id'],1)
    def test_rollback_refuses_damaged_target(self):
        made=self.family()
        old=e.artifact('onnx')
        self.post('registry/promote',members=made)
        damage(old)
        self.post('registry/rollback',503,release=1)
        self.assertEqual(registry.current()['id'],2)
    def test_release_is_fixed_during_a_benchmark(self):
        """Another process may promote mid-run. The run must keep, and record, its first models."""
        made=self.family()
        real=s.benchmark
        def promote_first(k,batch,**options):
            if k=='onnx':
                registry.promote(made,provenance.processing['features']['sha256'])
            return real(k,batch,**options)
        with patch.object(s,'benchmark',promote_first):
            r=self.c.post('/api/benchmark?batch=1024',json=['onnx','fused']).json()
        self.assertEqual(r['status'],'passed',r)
        self.assertEqual([x['version'] for x in r['results']],[1,1])
        self.assertEqual((r['provenance']['release'],registry.current()['id']),(1,2))
    def test_lock_covers_other_processes(self):
        code="import fcntl,sys,time;f=open('experiments/.lock','w');fcntl.flock(f,fcntl.LOCK_EX);print('locked',flush=True);sys.stdin.read()"
        with subprocess.Popen([sys.executable,'-c',code],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as p:
            p.stdout.readline()
            self.assertEqual(self.c.post('/api/infer/torch').status_code,409)
            p.stdin.close()
        self.assertEqual(self.c.post('/api/infer/torch').status_code,200)

    # Provenance and exports
    def benchmark(self,keys=('torch','tree','onnx','fused','int8')):
        r=self.c.post('/api/benchmark?batch=1024',json=list(keys)).json()
        self.assertEqual(r['status'],'passed',r)
        return r
    def test_every_kind_of_experiment_is_traceable(self):
        for r in (self.benchmark(),self.post('convert/int8'),self.post('registry/validate/tree/1')):
            with self.subTest(kind=r['kind']):
                t=self.c.get('/api/trace/'+r['id']).json()
                self.assertTrue(t['complete'],t['problems'])
                p=t['provenance']
                for item in p['models']+p['outputs']+p['datasets']:
                    registry.get(item['sha256'])
                self.assertEqual(p['processing']['name'],'features')
                self.assertEqual(p['environment']['packages']['numpy'],np.__version__)
                self.assertIn('engines.py',p['code']['files'])
                self.assertTrue(p['evaluations'])
    def test_training_is_traceable_and_reproducible(self):
        """Training starts from data alone, so its models are outputs and it uses no earlier model."""
        r=s.experiment('training',['torch','tree'],0)
        self.assertEqual(r['status'],'passed',r)
        self.assertEqual(r['provenance']['models'],[])
        self.assertEqual([v['model'] for v in r['provenance']['outputs']],['torch','tree'])
        t=self.c.get('/api/trace/'+r['id']).json()
        self.assertTrue(t['complete'],t['problems'])
        exported=self.c.get('/api/export/'+r['id'])
        self.assertEqual(exported.status_code,200,exported.text[:200])
        zipfile.ZipFile(io.BytesIO(exported.content)).extractall('export')
        for v in r['provenance']['outputs']:
            suffix=Path(registry.seeds[v['model']]).suffix
            self.assertEqual(registry.digest(Path(f"export/artifacts/{v['model']}-v{v['version']}{suffix}").read_bytes()),v['sha256'])
        out=self.reproduce()
        self.assertEqual(out.returncode,0,out.stdout+out.stderr)
        self.assertEqual(out.stdout.count('REPRODUCED'),2)
        # Integrity still applies to models that are outputs
        damage(registry.path(r['provenance']['outputs'][1]['sha256']))
        self.assertFalse(self.c.get('/api/trace/'+r['id']).json()['complete'])
        self.assertEqual(self.c.get('/api/export/'+r['id']).status_code,409)
    def test_each_kind_must_identify_what_it_used(self):
        """A record that is consistent with its digest is still incomplete if a reference is missing."""
        records=[self.benchmark(['tree']),self.post('convert/onnx'),self.post('registry/validate/tree/1'),s.experiment('training',['torch','tree'],0)]
        parts={'benchmark':['models'],'conversion':['models','outputs'],'validation':['models'],'training':['outputs']}
        for r in records:
            self.assertTrue(provenance.trace(r)['complete'],r['kind'])
            for part in [*parts[r['kind']],'datasets','evaluations']:
                with self.subTest(kind=r['kind'],missing=part):
                    edited=json.loads(json.dumps(r))
                    edited['provenance'][part]=[]
                    self.assertFalse(provenance.trace(provenance.seal(edited))['complete'])
            for part in ('model','reference','dataset'):
                with self.subTest(kind=r['kind'],undeclared=part):
                    edited=json.loads(json.dumps(r))
                    edited['provenance']['evaluations'][0][part]['sha256']='0'*64
                    self.assertIn('not declared',provenance.trace(provenance.seal(edited))['problems'][0])
        edited=json.loads(json.dumps(records[-1]))
        edited['provenance']['evaluations'].pop()
        self.assertIn('tree v2 was created but not evaluated',provenance.trace(provenance.seal(edited))['problems'])
        self.assertFalse(provenance.trace(provenance.seal({**records[0],'kind':'unknown'}))['complete'])
    def test_converted_version_records_its_lineage(self):
        made=self.family()
        d=registry.version('int8',made['int8'])['detail']
        self.assertEqual([(x['model'],x['version']) for x in d['parents']],[('onnx',made['onnx'])])
        self.assertEqual(d['torch']['version'],made['torch'])
        self.assertEqual(d['datasets'][0]['name'],'synthetic-calibration')
    def test_dataset_version_holds_the_exact_spectra(self):
        x,y,data=e.dataset('test')
        table=np.load(io.BytesIO(registry.get(data['sha256'])),allow_pickle=False)
        np.testing.assert_array_equal(table[:,:3],x)
        np.testing.assert_array_equal(table[:,3:],y)
        self.assertEqual(e.dataset('test')[2],data)
        with patch.dict(e.sets,{'test':(45,4096)}):
            self.assertEqual(e.dataset('test')[2]['version'],2)
    def test_inference_identifies_its_input(self):
        data=b'.4,.5,.6\n.5,.6,.7'
        p=self.c.post('/api/infer/onnx?fmt=csv',content=data).json()['provenance']
        self.assertEqual(p['input']['sha256'],registry.digest(data))
        self.assertEqual(p['input']['shape'],[2,1,3])
        self.assertEqual(p['models'],[registry.ref(e.active('onnx'))])
        self.assertEqual(p['processing']['name'],'fast')
        # Uploaded spectra are identified, never stored
        self.assertFalse(registry.path(registry.digest(data)).exists())
    def test_old_and_edited_records(self):
        r=self.benchmark(['tree'])
        path=Path('experiments',r['id']+'.json')
        path.write_text(json.dumps({**r,'batch':64}))
        self.assertIn('digest',self.c.get('/api/trace/'+r['id']).json()['problems'][0])
        self.assertEqual(self.c.get('/api/export/'+r['id']).status_code,409)
        path.write_text(json.dumps({k:v for k,v in r.items() if k not in ('provenance','digest')}))
        t=self.c.get('/api/trace/'+r['id']).json()
        self.assertFalse(t['complete'])
        self.assertIsNone(t['provenance'])
        self.assertEqual(self.c.get('/api/export/'+r['id']).status_code,409)
        self.assertEqual(self.c.get('/api/trace/'+'0'*32).status_code,404)
    def test_failed_experiment_still_identifies_its_inputs(self):
        with patch.object(s,'benchmark',side_effect=RuntimeError('simulated')):
            r=self.c.post('/api/benchmark',json=['tree']).json()
        self.assertEqual(r['status'],'failed')
        self.assertEqual([m['model'] for m in r['provenance']['models']],['tree','torch'])
        self.assertEqual(self.c.get('/api/export/'+r['id']).status_code,409)
    def reproduce(self):
        """Run an extracted export without this checkout, the registry or its working directory."""
        return subprocess.run([sys.executable,'export/code/reproduce.py'],capture_output=True,text=True,env={k:v for k,v in os.environ.items() if k!='PYTHONPATH'})
    def test_export_reproduces_elsewhere(self):
        r=self.benchmark()
        url='/api/export/'+r['id']
        data=self.c.get(url).content
        self.assertEqual(data,self.c.get(url).content)
        zipfile.ZipFile(io.BytesIO(data)).extractall('export')
        self.assertEqual(json.loads(Path('export/record.json').read_text()),r)
        out=self.reproduce()
        self.assertEqual(out.returncode,0,out.stdout+out.stderr)
        self.assertEqual(out.stdout.count('REPRODUCED'),5)
        record=json.loads(Path('export/record.json').read_text())
        record['provenance']['evaluations'][0]['metrics']['mae']+=.001
        Path('export/record.json').write_text(json.dumps(record))
        self.assertIn('record.json: SHA-256 mismatch',self.reproduce().stdout)
        manifest=json.loads(Path('export/MANIFEST.json').read_text())
        manifest['record.json']=registry.digest(Path('export/record.json').read_bytes())
        Path('export/MANIFEST.json').write_text(json.dumps(manifest))
        out=self.reproduce()
        self.assertEqual(out.returncode,1)
        self.assertEqual(out.stdout.count('DIFFERENT'),1)

    # Command line
    def test_command_line(self):
        def run(*args,code=0):
            r=subprocess.run([sys.executable,s.__file__.replace('server.py','manage.py'),*args],capture_output=True,text=True)
            self.assertEqual(r.returncode,code,r.stdout+r.stderr)
            return r.stdout+r.stderr
        n=self.new_torch()['version']
        run('validate','torch',str(n))
        run('convert','--torch',str(n))
        self.assertIn('no validation',run('promote',f'torch={n}','onnx=1',code=1))
        new={v['model']:v['version'] for v in registry.overview()['versions'] if v['model']!='tree'}
        self.assertIn('Active release 2',run('promote',*(f'{m}={v}' for m,v in new.items())))
        self.assertIn('Active release 3',run('rollback','1'))
        self.assertIn('match their SHA-256',run('verify'))
        self.assertIn('rollback of release 1',run('list'))
        damage(registry.path(registry.version('onnx',new['onnx'])['sha256']))
        self.assertIn('failed SHA-256',run('verify',code=1))
