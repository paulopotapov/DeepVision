"""Research datasets, leakage prevention, protocol and exports. All data are generated here."""
import csv,io,json,os,subprocess,sys,unittest,zipfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
import datasets as d
import engines as e
import registry
import research as r
import server as s
from spectral import draw,features,simulate
from test_lab import Isolated,damage

quick=dict(members=2,tree=dict(max_depth=3,eta=.1,subsample=.8,rounds=60,patience=20),mlp=dict(learning_rate=.01,batch=128,steps=200,check=50),bootstrap=dict(resamples=50,confidence=.95,seed=4),noise=[0,.01],sweeps=dict(depth=[.6,2.5]))
declared=dict(kind='simulated',source='Unit test',authorization='Generated here',non_patient=True)

def samples(seed,n):
    x,p=draw(seed,n)
    return x,p['y'].ravel(),p['depth'].ravel()

def data(name,seed,n=300,gain=1.):
    x,y,depth=samples(seed,n)
    a,columns=d.table(x*gain,y,{'depth':depth})
    return d.Data(name,d.pack(a),columns)

def write_run(folder,x,parameters):
    folder=Path(folder)
    folder.mkdir()
    with open(folder/'manifest.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['filename',*parameters])
        for i,row in enumerate(zip(*parameters.values())):
            w.writerow([f'{i:06d}.npy',*row])
    for i,v in enumerate(x):
        np.save(folder/f'{i:06d}.npy',v)
    return folder

def write_grid(folder,x,label,chb):
    """Detector grids whose sums over the detectors are x at 660, 730 and 850 nm."""
    folder=Path(folder)
    folder.mkdir()
    for v,y,c in zip(x,label,chb):
        a=np.zeros((6,4,5))
        for band,total in zip((0,1,3),v):
            a[band]=total/20
        a[[2,4,5]]=.9
        np.save(folder/f's_{y:.4f}_c_{c:.4f}.npy',a)
    return folder

class Adapters(Isolated):
    def test_pmcx_run(self):
        x,y,depth=samples(1,5)
        a,columns,detail=d.pmcx_run(write_run('run',x,{'sto2':y,'chb':depth}))
        np.testing.assert_allclose(a[:,:3],x)
        np.testing.assert_allclose(a[:,3],y)
        self.assertEqual(columns,[*d.bands,'label','chb','group'])
        self.assertEqual((detail['adapter'],detail['channels'],detail['files']),('pmcx-run',3,6))
    def test_manifest_units_and_label_origin(self):
        x,y,c=samples(1,5)
        run,grid=write_run('run',x,{'sto2':y,'chb':c}),write_grid('grid',x,y,c)
        for name,made,first in (('run',d.pmcx_run(run),'run/000000.npy'),('grid',d.mcx_grid(grid),'grid/'+min(p.name for p in grid.iterdir()))):
            with self.subTest(name=name):
                detail=d.register(name,made,**declared)['detail']
                self.assertEqual((detail['bands_nm'],detail['label_unit'],detail['units']),([660,730,850],'saturation fraction',{'chb':'g/L'}))
                self.assertIn('Simulation input',detail['label_source'])
                listing=json.loads(registry.get(detail['manifest']))
                self.assertEqual((len(listing['rows']),listing['rows'][0]),(5,first))
                for file,sha in listing['files'].items():
                    self.assertEqual(registry.digest(Path(file).read_bytes()),sha)
        made=d.pmcx_run(write_run('phantom',x,{'mua':y}))
        self.assertEqual((made[2]['label_source'],made[2]['units']),(None,{'mua':'not stated'}))
    def test_pmcx_63_wavelengths(self):
        # A flat spectrum in each window keeps its level, but for the far tails of the weights
        a,_,detail=d.pmcx_run(write_run('run',[np.repeat([.2,.4,.6],21)],{'sto2':[.5],'chb':[1]}))
        np.testing.assert_allclose(a[0,:3],[.2,.4,.6],rtol=1e-4)
        self.assertEqual(detail['channels'],63)
    def test_phantom_run_has_no_label(self):
        a,columns,_=d.pmcx_run(write_run('run',samples(1,2)[0],{'mua':[.1,.2],'mus':[1,2]}))
        self.assertTrue(np.isnan(a[:,3]).all())
        self.assertEqual(columns[4:6],['mua','mus'])
    def test_mcx_grid(self):
        x,y,c=samples(2,4)
        a,columns,_=d.mcx_grid(write_grid('grid',x,y,c))
        order=np.argsort(y)
        np.testing.assert_allclose(a[:,:3],x[order])
        np.testing.assert_allclose(a[:,3],y[order],atol=1e-4)
        self.assertEqual(columns[4],'chb')
    def test_formats_agree_on_the_identity_of_a_sample(self):
        x,y,c=samples(2,1)
        one=d.pmcx_run(write_run('run',x,{'sto2':y,'chb':c}))[0]
        # The same simulation after detector noise, in the other format
        two=d.mcx_grid(write_grid('grid',x*1.01,y,c))[0]
        self.assertEqual(one[0,-1],two[0,-1])
    def test_damaged_runs_are_refused(self):
        x,y,c=samples(3,3)
        parameters={'sto2':y,'chb':c}
        def edit(line,new):
            def change(f):
                rows=(f/'manifest.csv').read_text().splitlines()
                rows[line:line+1]=new
                (f/'manifest.csv').write_text('\n'.join(rows))
            return change
        class Payload:
            def __reduce__(self):
                return (os.mkdir,('executed',))
        cases=[
            ('manifest.csv not found',lambda f:(f/'manifest.csv').unlink()),
            ('missing',lambda f:(f/'000001.npy').unlink()),
            ('not in the manifest',lambda f:np.save(f/'extra.npy',x[0])),
            ('repeats a file',edit(2,['000000.npy,.5,1','000001.npy,.5,1'])),
            ('malformed',edit(1,['../run/000000.npy,.5,1'])),
            ('malformed',edit(1,['000000.npy,.5,1,9'])),
            ('not a number',edit(1,['000000.npy,.5,'])),
            ('not finite',edit(1,['000000.npy,.5,nan'])),
            (r'\[0,1\]',edit(1,['000000.npy,50,1'])),
            ('not a readable numeric array',lambda f:np.save(f/'000000.npy',np.array([Payload()],dtype=object),allow_pickle=True)),
            ('not a readable numeric array',lambda f:(f/'000000.npy').write_bytes(b'')),
            ('finite nonnegative',lambda f:np.save(f/'000000.npy',np.array([.1,np.nan,.1]))),
            ('finite nonnegative',lambda f:np.save(f/'000000.npy',np.array([.1,-.1,.1]))),
            ('63-vector',lambda f:np.save(f/'000000.npy',np.ones(5))),
            ('mix spectra',lambda f:np.save(f/'000000.npy',np.ones(63)*.5)),
            ('darker',lambda f:np.save(f/'000000.npy',np.zeros(3)))]
        for i,(message,change) in enumerate(cases):
            with self.subTest(message=message,case=i):
                f=write_run(f'run{i}',x,parameters)
                change(f)
                with self.assertRaisesRegex(ValueError,message):
                    d.pmcx_run(f)
        self.assertFalse(Path('executed').exists())
    def test_grid_names_must_describe_the_sample(self):
        for i,name in enumerate(('unknown_1.npy','s_0.5_c.npy','c_100.npy','s_0.5_sto_0.6.npy')):
            with self.subTest(name=name):
                Path(f'g{i}').mkdir()
                np.save(f'g{i}/{name}',np.full((6,2,2),.1))
                self.assertRaises(ValueError,d.mcx_grid,f'g{i}')
        Path('g9').mkdir()
        np.save('g9/s_0.5_c_100.npy',np.full((5,2,2),.1))
        with self.assertRaisesRegex(ValueError,'shape'):
            d.mcx_grid('g9')
    def test_csv(self):
        a,columns,detail=d.spectra_csv(b'\xef\xbb\xbfr660,R730,r850,sto2,group,mel\n.4,.5,.6,.7,A,1\n.41,.5,.6,.7,A,1\n.4,.6,.6,.8,B,2\n','one')
        self.assertEqual(columns,[*d.bands,'label','mel','group'])
        self.assertEqual(len(np.unique(a[:,-1])),2)
        self.assertTrue(detail['grouped'])
        for bad in (b'',b'.4,.5,.6\n',b'r660,r730,r850\n',b'r660,r730\n.1,.2\n',b'r660,r730,r850,r850\n1,1,1,1\n',b'r660,r730,r850\n.4,.5\n',b'r660,r730,r850\n.4,.5,x\n',b'r660,r730,r850\n.4,.5,1.5\n',b'r660,r730,r850,sto2\n.4,.5,.5,70\n',b'r660,r730,r850,group\n.4,.5,.5,\n',b'r660,r730,r850,label\n.4,.5,.5,1\n',b'\xff\xfe\x00'):
            with self.subTest(data=bad):
                self.assertRaises(ValueError,d.spectra_csv,bad,'one')
    def test_images(self):
        out=io.BytesIO()
        pixels=np.full((4,5,3),(100,130,140),'uint8')
        pixels[0,0]=0
        Image.fromarray(pixels).save(out,'PNG')
        a,columns,detail=d.image(out.getvalue(),'one')
        self.assertEqual((len(a),detail['black_pixels'],detail['height'],detail['width']),(19,1,4,5))
        self.assertEqual(len(np.unique(a[:,-1])),1)
        for nm,level in ((660,1000),(730,2000),(850,3000)):
            Image.fromarray(np.full((4,5),level,'uint16')).save(f'x_{nm}.tif')
        a,_,_=d.band_images('x','two')
        np.testing.assert_allclose(a[:,:3]*65535,np.tile([1000,2000,3000],(20,1)))
        Image.fromarray(np.full((4,6),1,'uint16')).save('x_850.tif')
        with self.assertRaisesRegex(ValueError,'different sizes'):
            d.band_images('x','two')
        os.unlink('x_850.tif')
        self.assertRaises(ValueError,d.band_images,'x','two')
    def test_declaration_is_required_and_stored(self):
        made=d.spectra_csv(b'r660,r730,r850\n.4,.5,.6\n','one')
        for change in (dict(non_patient=False),dict(non_patient='yes'),dict(source=' '),dict(authorization=''),dict(kind='clinical')):
            with self.subTest(change=change):
                self.assertRaises(ValueError,d.register,'one',made,**{**declared,**change})
        for name in ('synthetic-test','../x','A','a b c'):
            self.assertRaises(ValueError,d.register,name,made,**declared)
        self.assertEqual(registry.overview()['datasets'],[])
        found=d.register('one',made,**declared)['detail']
        self.assertEqual((found['authorization'],found['non_patient'],found['labeled']),('Generated here',True,False))

class Leakage(unittest.TestCase):
    def test_split_does_not_depend_on_order(self):
        ids=np.random.default_rng(0).integers(0,500,2000)
        order=np.random.default_rng(1).permutation(2000)
        part=d.split(ids,'x',[.6,.1,.15,.15])
        np.testing.assert_array_equal(d.split(ids[order],'x',[.6,.1,.15,.15]),part[order])
        for i in np.unique(ids):
            self.assertEqual(len(set(part[ids==i])),1)
        self.assertGreater(np.bincount(part,minlength=4).min(),100)
    def test_shares(self):
        part=d.split(np.arange(20000),'x',[.6,.1,.15,.15])
        np.testing.assert_allclose(np.bincount(part)/20000,[.6,.1,.15,.15],atol=.01)
    def test_equal_spectra_are_one_sample(self):
        one,two=data('one',1),data('two',2)
        # Same spectrum at another brightness, under another sample name
        two.x[0]=one.x[7]*.5
        a,b=d.link([one,two])
        self.assertEqual(a[7],b[0])
        self.assertEqual(len(np.intersect1d(a,b)),1)
        # The order of the datasets does not matter
        c,e_=d.link([two,one])
        np.testing.assert_array_equal((a,b),(e_,c))
    def test_shared_sample_or_spectrum_in_an_external_set_is_refused(self):
        one,clean=data('one',1),data('clean',3)
        r.check([one],[clean],r.protocol)
        noisy=data('noisy',1)
        noisy.x=r.noisy(noisy.x,.05,0)
        copy=data('copy',2)
        copy.x[4]=one.x[9]
        for other,n in ((noisy,300),(copy,1)):
            with self.assertRaisesRegex(ValueError,f'Data leakage: {n} of 300'):
                r.check([one],[clean,other],r.protocol)
    def test_a_sample_gets_the_same_part_in_every_source(self):
        one,two=data('one',1),data('two',1)
        two.x=r.noisy(two.x,.05,0)
        found=r.check([one,two],[],r.protocol)
        np.testing.assert_array_equal(found['one']['part'],found['two']['part'])
    def test_unsuitable_sources(self):
        unlabeled=data('u',1)
        unlabeled.labeled=False
        for train,external,message in (([],[],'at least one'),([data('one',1)],[data('one',2)],'only once'),([data('one',1,60)],[],'too small'),([unlabeled],[],'no saturation labels')):
            with self.subTest(message=message),self.assertRaisesRegex(ValueError,message):
                r.check(train,external,r.protocol)
        with patch.object(r,'maximum',299),self.assertRaisesRegex(ValueError,'more than 299'):
            r.check([data('one',1)],[],r.protocol)
    def test_training_never_reads_calibration_or_test(self):
        p={**r.protocol,**quick}
        one,two=data('one',1),data('one',1)
        hidden=r.check([one],[],p)['one']['part']>=2
        n=hidden.sum()
        two.x[hidden]=np.random.default_rng(5).uniform(.1,.9,(n,3))
        two.y[hidden]=np.random.default_rng(6).uniform(0,1,n)
        self.assertEqual(r.fit([one],[],p),r.fit([two],[],p))
        # The check itself can fail: the training part does matter
        two.y[~hidden]=.5
        self.assertNotEqual(r.fit([one],[],p),r.fit([two],[],p))
    def test_foreign_splits_are_refused(self):
        p={**r.protocol,**quick}
        one=data('one',1)
        splits=r.check([one],[],p)
        same={'one':d.thaw(d.freeze(**splits['one']))}
        self.assertIs(r.assigned([one],[],p,same),same)
        same['one']['part'][0]=(same['one']['part'][0]+1)%4
        for bad in (same,{},{'two':splits['one']}):
            with self.assertRaisesRegex(ValueError,'frozen'):
                r.fit([one],[],p,bad)
    def test_calibration_never_reads_test(self):
        p={**r.protocol,**quick}
        one,two=data('one',1),data('one',1)
        made=r.fit([one],[],p)
        test=r.check([one],[],p)['one']['part']==3
        two.y[test]=1-two.y[test]
        a,b=r.analyse(made,[one],[],p),r.analyse(made,[two],[],p)
        self.assertEqual(a['sources'],b['sources'])
        self.assertEqual([x['width'] for x in a['evaluations']],[x['width'] for x in b['evaluations']])
        self.assertNotEqual(a['evaluations'][0]['mae'],b['evaluations'][0]['mae'])

class Measures(unittest.TestCase):
    def test_conformal_quantile(self):
        scores=np.arange(1,20)/20
        # ceil(20 × .9) = 18th smallest of 19
        self.assertEqual(r.quantile(scores,.9),.9)
        self.assertEqual(r.quantile(np.array([.1,.2]),.9),.2)
    def test_conformal_coverage(self):
        g=np.random.default_rng(0)
        covered=[(abs(g.standard_t(3,200))<=r.quantile(abs(g.standard_t(3,200)),.9)).mean() for _ in range(300)]
        self.assertAlmostEqual(np.mean(covered),.9,delta=.01)
    def test_errors(self):
        class M:
            constant,scaled,floor=.15,1,.05
        got=r.errors(np.array([.5,.6,.9]),np.array([.05,.05,.35]),np.array([.4,.8,.6]),M)
        self.assertAlmostEqual(got['mae'],.2)
        self.assertAlmostEqual(got['rmse'],np.sqrt(.14/3))
        self.assertAlmostEqual(got['bias'],.2/3)
        self.assertAlmostEqual(got['coverage'],1/3)
        self.assertAlmostEqual(got['coverage_scaled'],2/3)
    def test_separation(self):
        self.assertEqual(r.separation(np.array([1,2]),np.array([3,4])),1)
        self.assertEqual(r.separation(np.array([3,4]),np.array([1,2])),0)
        self.assertEqual(r.separation(np.array([1,1]),np.array([1,1])),.5)
    def test_bootstrap_resamples_whole_samples(self):
        p=dict(resamples=500,confidence=.95,seed=1)
        v=np.random.default_rng(0).normal(size=(40,1))
        width=lambda interval:interval[0][1]-interval[0][0]
        single=width(r.resample(v,np.arange(40),p))
        # Ten copies of each sample add no information
        self.assertAlmostEqual(width(r.resample(np.repeat(v,10,0),np.repeat(np.arange(40),10),p)),single,places=9)
        self.assertLess(width(r.resample(np.repeat(v,10,0),np.arange(400),p)),single/2)
    def test_detector(self):
        f=features(simulate(1,2000)[0])
        found=r.Detector(f[:1000],f[1000:])
        self.assertAlmostEqual(found.outside(features(simulate(2,2000)[0])).mean(),.05,delta=.03)
        self.assertEqual(found.outside(features(np.array([[.9,.05,.05]]))).tolist(),[True])
    def test_noise(self):
        x=simulate(1,500)[0].astype('f8')
        np.testing.assert_array_equal(r.noisy(x,0,1),x)
        self.assertAlmostEqual((r.noisy(x,.01,1)/x-1).std(),.01,delta=.001)
        self.assertGreater(r.noisy(x,10,1).min(),0)
    def test_retrained(self):
        def result(near=.1,far=.3,supported=True):
            row=dict(family='mlp',source='a')
            return dict(evaluations=[dict(row,target='a',outside=.05,mae=near),dict(row,target='b',outside=.9,mae=far),dict(row,target='c',outside=1.)],findings=[dict(topic='Transfer',supported=supported,text='x')])
        self.assertEqual(r.retrained(result(),result(.105,.32))[1],[])
        for other in (result(.12),result(far=.34),result(supported=False)):
            self.assertEqual(len(r.retrained(result(),other)[1]),1)
    def test_differences(self):
        a=dict(mae=.1,outside=.5,l=[1,None],findings=['x'])
        self.assertEqual(r.differences(a,{**a,'findings':[]},0),[])
        self.assertEqual(r.differences(a,{**a,'outside':.51},1e-6),[])
        self.assertEqual(len(r.differences(a,{**a,'mae':.11},1e-6)),1)
        self.assertEqual(len(r.differences(a,{**a,'l':[1]},1e-6)),1)
    def test_unlabeled_external_set_gets_no_error_measures(self):
        p={**r.protocol,**quick}
        one,two=data('one',1),data('two',2)
        two.labeled=False
        two.y[:]=np.nan
        found=r.analyse(r.fit([one],[two],p),[one],[two],p)
        rows=[x for x in found['evaluations'] if x['target']=='two']
        self.assertEqual(len(rows),2)
        self.assertTrue(all('mae' not in x and 0<=x['outside']<=1 for x in rows))
        json.dumps(found,allow_nan=False)

class Studies(Isolated):
    def setUp(self):
        super().setUp()
        p=patch.dict(r.protocol,quick)
        p.start()
        self.addCleanup(p.stop)
    def csv(self,seed,n,gain=(1,1,1)):
        x,y,depth=samples(seed,n)
        out=io.StringIO()
        out.write('r660,r730,r850,sto2,depth\n')
        np.savetxt(out,np.column_stack([x*gain,y,depth]),delimiter=',',fmt='%.9g')
        return out.getvalue().encode()
    def load(self,name,content,status=200,fmt='csv',**change):
        got=self.c.post('/api/research/import',params=dict(name=name,fmt=fmt,**{**declared,**change}),content=content)
        self.assertEqual(got.status_code,status,got.text)
        return got.json()
    def study(self,train,external=(),status=200):
        got=self.c.post('/api/research/study',json=dict(train=[dict(name=n) for n in train],external=[dict(name=n) for n in external]))
        self.assertEqual(got.status_code,status,got.text)
        return got.json()
    def test_study_from_import_to_export(self):
        before=registry.overview()
        self.load('one',self.csv(1,400))
        self.load('two',self.csv(2,400,(1,.5,.8)))
        self.load('apart',self.csv(3,40))
        j=self.study(['one','two'],['apart'])
        self.assertEqual(j['status'],'passed',j.get('error'))
        found=j['study']['results']
        self.assertEqual({(x['source'],x['target'],x['matched']) for x in found['evaluations']},{(a,t,m) for a in ('one','two') for t,m in (('one',False),('two',False),('apart',False),('two' if a=='one' else 'one',True))})
        # Every model is a candidate, but never one that a release can contain
        after=registry.overview()
        self.assertEqual([(c['experiment'],c['name'],c['sha256']) for c in after['candidates']],[(j['id'],a['name'],a['sha256']) for a in j['provenance']['artifacts']])
        self.assertEqual({c['detail']['dataset']['sha256'] for c in after['candidates']},{x['sha256'] for x in j['provenance']['datasets'] if x['name']!='apart'})
        self.assertEqual(self.c.post('/api/registry/promote',json=dict(members={after['candidates'][0]['name']:1})).status_code,422)
        self.assertEqual((after['versions'],after['releases']),(before['versions'],before['releases']))
        t=self.c.get('/api/trace/'+j['id']).json()
        self.assertTrue(t['complete'],t['problems'])
        self.assertEqual(len(t['provenance']['artifacts']),8)
        shown=next(x for x in self.c.get('/api/status').json()['history'] if x['id']==j['id'])
        self.assertEqual(set(shown['study']),{'train','external'})
        zipfile.ZipFile(io.BytesIO(self.c.get('/api/export/'+j['id']).content)).extractall('export')
        self.assertEqual({p.name for p in Path('export/splits').iterdir()},{'one.npy','two.npy'})
        self.assertEqual(json.loads(Path('export/datasets/one-v1.manifest.json').read_text())['files'],{'one.csv':registry.digest(self.csv(1,400))})
        run=lambda *a:subprocess.run([sys.executable,'export/code/reproduce.py',*a],capture_output=True,text=True,env={k:v for k,v in os.environ.items() if k!='PYTHONPATH'})
        out=run('--retrain')
        self.assertEqual(out.returncode,0,out.stdout+out.stderr)
        self.assertEqual(out.stdout.count('REPRODUCED'),2)
        # A changed number is found even if the manifest is updated to match
        record=json.loads(Path('export/record.json').read_text())
        record['study']['results']['evaluations'][0]['mae']+=.001
        Path('export/record.json').write_text(json.dumps(record))
        manifest=json.loads(Path('export/MANIFEST.json').read_text())
        manifest['record.json']=registry.digest(Path('export/record.json').read_bytes())
        Path('export/MANIFEST.json').write_text(json.dumps(manifest))
        out=run()
        self.assertEqual(out.returncode,1)
        self.assertIn('/evaluations/0/mae',out.stdout)
        # Damage to a research model is noticed
        damage(registry.path(j['provenance']['artifacts'][0]['sha256']))
        self.assertFalse(self.c.get('/api/trace/'+j['id']).json()['complete'])
        self.assertEqual(self.c.get('/api/export/'+j['id']).status_code,409)
    def test_splits_are_on_record_before_training(self):
        self.load('one',self.csv(1,400))
        with patch.object(r,'fit',side_effect=RuntimeError('stopped')) as fit:
            j=self.study(['one'])
        self.assertEqual((j['status'],j['error']),('failed','stopped'))
        self.assertEqual(j['study']['protocol'],json.loads(json.dumps(r.protocol)))
        kept=d.thaw(registry.get(j['provenance']['splits'][0]['sha256']))
        used=fit.call_args.kwargs['splits']['one']
        for k in ('identity','part'):
            np.testing.assert_array_equal(kept[k],used[k])
        self.assertEqual(list(j['provenance']['splits'][0]['parts'].values()),np.bincount(kept['part']).tolist())
        self.assertEqual(registry.overview()['candidates'],[])
    def test_the_identified_dataset_is_the_one_consumed(self):
        self.load('one',self.csv(1,400))
        self.load('one',self.csv(2,400))
        with patch.object(r,'fit',side_effect=RuntimeError('stopped')) as fit:
            j=self.c.post('/api/research/study',json=dict(train=[dict(name='one',version=1)])).json()
        told=j['provenance']['datasets'][0]
        self.assertEqual(told['version'],1)
        used=fit.call_args.args[0][0]
        stored=np.load(io.BytesIO(registry.get(told['sha256'])))
        np.testing.assert_array_equal(used.x,stored[:,:3])
        np.testing.assert_array_equal(used.y,stored[:,3])
        damage(registry.path(told['sha256']))
        j=self.c.post('/api/research/study',json=dict(train=[dict(name='one',version=1)])).json()
        self.assertEqual(j['status'],'failed')
        self.assertIn('SHA-256',j['error'])
        self.assertNotIn('results',j['study'])
    def test_a_missing_manifest_is_noticed(self):
        self.load('one',self.csv(1,400))
        self.assertEqual(registry.verify(),[])
        registry.path(registry.dataset('one')['detail']['manifest']).unlink()
        self.assertEqual(len(registry.verify()),1)
    def test_another_declaration_is_not_ignored(self):
        first=self.load('one',self.csv(1,40))
        # Equal declarations give the existing version
        self.assertEqual(self.load('one',self.csv(1,40)),first)
        for change in (dict(authorization='Written permission'),dict(source='Elsewhere'),dict(kind='phantom')):
            with self.subTest(change=change):
                self.assertIn(f'another {next(iter(change))}',self.load('one',self.csv(1,40),422,**change)['detail'])
        self.assertEqual(registry.dataset('one')['detail'],first['detail'])
        self.assertEqual(self.load('two',self.csv(1,40),authorization='Written permission')['detail']['authorization'],'Written permission')
    def test_incomplete_study_is_not_complete(self):
        self.load('one',self.csv(1,400))
        self.load('two',self.csv(2,400))
        self.load('apart',self.csv(3,40))
        j=self.study(['one','two'],['apart'])
        self.assertEqual(s.provenance.trace(j)['problems'],[])
        def without(part,change):
            r=json.loads(json.dumps(j))
            change(r)
            s.provenance.seal(r)
            with self.subTest(part=part):
                problems=s.provenance.trace(r)['problems']
                self.assertEqual(len(problems),1,problems)
                self.assertIn(part,problems[0])
                with self.assertRaises(registry.Conflict):
                    s.provenance.bundle(r)
        without('evaluations',lambda r:r['study'].pop('results'))
        without('evaluations',lambda r:r['study']['results'].update(evaluations=[]))
        without('splits',lambda r:r['provenance'].pop('splits'))
        without('splits for two',lambda r:r['provenance']['splits'].pop())
        without('models',lambda r:r['provenance'].update(artifacts=r['provenance']['artifacts'][:4]))
        without('datasets for apart',lambda r:r['provenance'].update(datasets=[x for x in r['provenance']['datasets'] if x['name']!='apart']))
    def test_leakage_stops_a_study(self):
        self.load('one',self.csv(1,400))
        self.load('copy',b''.join(self.csv(1,400).splitlines(True)[:6]))
        j=self.study(['one'],['copy'])
        self.assertEqual(j['status'],'failed')
        self.assertIn('Data leakage: 5 of 5',j['error'])
        self.assertNotIn('results',j['study'])
        self.assertEqual(self.c.get('/api/export/'+j['id']).status_code,409)
    def test_generated_source_has_optical_sweeps(self):
        with patch.object(d,'analytic',lambda real=d.analytic:real(n=400)):
            j=self.study([d.generated])
        self.assertEqual(j['status'],'passed',j.get('error'))
        w=j['study']['results']['sweeps']
        self.assertEqual([x['parameter'] for x in w],['depth','depth'])
        self.assertGreater(w[0]['results'][1]['outside'],w[0]['results'][0]['outside'])
        self.assertEqual([x['name'] for x in self.c.get('/api/research').json()['datasets']],[d.generated])
    def test_invalid_requests(self):
        self.load('one',b'r660,r730,r850\n.4,.5,.6\n')
        for change in (dict(non_patient=False),dict(name='Bad name'),dict(name='synthetic-x'),dict(source=''),dict(kind='clinical')):
            with self.subTest(change=change):
                self.load(change.pop('name','two'),b'r660,r730,r850\n.4,.5,.6\n',422,**change)
        self.load('two',b'xx',422)
        self.load('two',b'xx',422,fmt='image')
        self.load('two',b'x'*4194305,413)
        self.study(['missing'],status=404)
        self.study([],status=422)
        e.dataset('test')
        self.study(['synthetic-test'],status=422)
        self.assertIn('no saturation labels',self.study(['one'])['error'])
        self.assertEqual(self.c.post('/api/research/import',params=dict(name='two',fmt='csv',**declared),content=b'',headers={'Origin':'http://example.org'}).status_code,403)
        with s.lock:
            self.study(['one'],status=409)
    def test_inference_reports_the_training_range(self):
        near='\n'.join(','.join(map(str,v)) for v in simulate(9,2000)[0]).encode()
        for k in ('torch','tree','onnx','int8'):
            with self.subTest(engine=k):
                j=self.c.post(f'/api/infer/{k}?fmt=csv',content=near).json()
                self.assertTrue(j['training_range']['known'])
                self.assertAlmostEqual(j['training_range']['share'],.05,delta=.03)
                self.assertEqual(sum(j['outside']),j['training_range']['outside'])
        far=self.c.post('/api/infer/torch?fmt=csv',content=b'.9,.05,.05').json()
        self.assertEqual(far['outside'],[1])
    def test_unknown_training_data_are_not_guessed(self):
        v=registry.add_version('tree',registry.get(e.active('tree')['sha256'])+b' ','test',None,{})
        with patch.object(s,'active',lambda k,release=None:v):
            shift,flags=s.training_range(v,None,features(simulate(1,5)[0]))
        self.assertEqual((shift['known'],flags),(False,None))
    def test_command_line(self):
        x,y,c=samples(4,5)
        write_run('run',x,{'sto2':y,'chb':c})
        def run(*args,code=0):
            got=subprocess.run([sys.executable,s.__file__.replace('server.py','manage.py'),*args],capture_output=True,text=True)
            self.assertEqual(got.returncode,code,got.stdout+got.stderr)
            return got.stdout+got.stderr
        told=['--kind','simulated','--source','Unit test','--authorization','Generated here']
        self.assertIn('non-patient',run('import','mine','pmcx-run','run',*told,code=1))
        self.assertIn('5 spectra from 5 samples, labeled',run('import','mine','pmcx-run','run',*told,'--non-patient'))
        self.assertIn('too small',run('study','--train','mine',code=1))
