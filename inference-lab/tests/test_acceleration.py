import io,json,subprocess,sys,unittest,zipfile
from unittest.mock import patch
import numpy as np
import acceleration as a
import engines as e
import provenance
import server as s
from spectral import features
from test_lab import Isolated

small=dict(a.protocol,batches=[1,4096],processes=2,warmups=1,repetitions=20,sweep=dict(a.protocol['sweep'],repetitions=3))

def process(ms=1.,delta=0.,domain=0.,change=0.):
    """What a measuring process of the shortened protocol returns."""
    return dict(import_ms=1.,load_ms=1.,first_ms=1.,memory=dict(before=1.,growth=1.,peak=2.),device_memory=None,device_sample=None,batches=[dict(batch=b,rows=[[ms/4,ms/2,ms/4,ms]]*20,max_delta=delta) for b in small['batches']],metrics=dict(mae=.04,mae_change=change,max_delta=delta),domain_delta=domain,profile={},executed={})

class Rules(unittest.TestCase):
    """Decisions about measurements, on invented numbers."""
    def setUp(self):
        p=patch.object(a,'protocol',small)
        p.start()
        self.addCleanup(p.stop)
    def row(self,k,*runs):
        return a.summary(k,list(runs))
    def test_speed_needs_every_process_to_agree(self):
        self.assertEqual(a.verdict([1,2],[3,4]),'faster')
        self.assertEqual(a.verdict([3,4],[1,2]),'slower')
        self.assertEqual(a.verdict([1,3],[2,4]),'no clear difference')
        self.assertEqual(a.verdict([1,2],[2,3]),'no clear difference')
    def test_gates(self):
        self.assertTrue(self.row('mps',process(delta=9e-4),process())['equivalent'])
        # One process or one batch size is enough to fail
        self.assertFalse(self.row('mps',process(),process(delta=2e-3))['equivalent'])
        self.assertIn('domain grid',self.row('cuda',process(domain=.5),process())['error'])
        self.assertIn('MAE',self.row('half',process(change=.004),process())['error'])
        # INT8 was calibrated on the training range, so its difference elsewhere is reported only
        r=self.row('int8',process(domain=.5),process())
        self.assertEqual((r['equivalent'],r['domain_delta']),(True,.5))
        self.assertIsNone(self.row('tree',process(delta=.9),process())['equivalent'])
    def test_every_engine_but_the_tree_has_a_limit(self):
        self.assertEqual(set(e.files)-set(e.limits),{'tree'})
        self.assertEqual(set(e.files),set(e.models))
    def test_failed_engines_get_no_speed_claim(self):
        rows=[self.row('torch',process(4),process(4)),self.row('onnx',process(2),process(2)),self.row('cuda',process(.1,delta=1),process(.1)),self.row('trt',dict(error='no library'))]
        self.assertEqual({c['engine'] for c in a.comparisons(rows)},{'onnx'})
    def test_accelerators_are_compared_with_the_fastest_cpu_engine(self):
        rows=[self.row('torch',process(4),process(4)),self.row('onnx',process(2),process(2)),self.row('cuda',process(3),process(3)),self.row('tree',process(1),process(1))]
        found={(c['engine'],c['reference']):c['verdict'] for c in a.comparisons(rows)}
        self.assertEqual(found,{('onnx','torch'):'faster',('cuda','torch'):'faster',('cuda','onnx'):'slower'})
    def test_percentiles_and_ceiling(self):
        r=self.row('onnx',process(1),process(3))
        b=r['batches'][0]
        self.assertEqual((b['n'],b['p50'],b['total_p50'],b['medians'],b['spectra_s']),(40,1.,2.,[1.,3.],500))
        self.assertAlmostEqual(b['ceiling'],2)
        self.assertAlmostEqual(sum(b['share'].values()),1)
    def test_operators_must_run_on_the_requested_provider(self):
        class Run:
            session=None
        self.assertRaises(RuntimeError,a.executed,'coreml',Run,{'CoreMLExecutionProvider':3,'CPUExecutionProvider':1})
        self.assertRaises(RuntimeError,a.executed,'trt',Run,{})
        self.assertEqual(a.executed('ort_gpu',Run,{'CUDAExecutionProvider':3}),{'providers':{'CUDAExecutionProvider':3}})
        class Model:
            model=e.reference(e.artifact('torch'))
        self.assertRaises(RuntimeError,a.executed,'cuda',Model,{})
    def test_domain_covers_every_valid_ratio(self):
        x=a.domain(64)
        self.assertEqual(x.shape,(65*66//2,3))
        self.assertTrue(np.isfinite(features(x)).all())
        for corner in np.eye(3):
            self.assertTrue((x==corner).all(1).any())

class Measurements(Isolated):
    """Real processes on this computer, with a shortened protocol."""
    def setUp(self):
        super().setUp()
        self.addCleanup(patch.stopall)
        patch.object(a,'protocol',small).start()
        isolated,self.jobs=a.isolated,[]
        def noted(job):
            self.jobs.append(job)
            return isolated(job)
        patch.object(a,'isolated',noted).start()
    def accelerate(self,*keys,status=200):
        r=self.c.post('/api/acceleration',json=list(keys))
        self.assertEqual(r.status_code,status,r.text[:300])
        return r.json()
    def test_measurement_from_request_to_export(self):
        r=self.accelerate('fused','tree','onnx')
        self.assertEqual(r['status'],'passed',r.get('error'))
        found=r['acceleration']
        self.assertEqual([x['engine'] for x in found['engines']],['torch','fused','tree','onnx'])
        self.assertEqual([x['equivalent'] for x in found['engines']],[True,True,None,True])
        # Two processes each, in rotating order, then the sweep
        self.assertEqual([j.get('engine') for j in self.jobs],['torch','fused','tree','onnx','fused','tree','onnx','torch',None])
        for row in found['engines']:
            self.assertEqual([len(b['samples']) for b in row['batches']],[2,2])
            self.assertGreater(min(row['cold']['import_ms']),0)
        torch_row,onnx=found['engines'][0],found['engines'][3]
        self.assertEqual(onnx['executed'],{'providers':{'CPUExecutionProvider':300}})
        self.assertEqual({o['name'] for o in onnx['profile']['operators']},{'Gemm','Relu','Sigmoid'})
        self.assertGreater(torch_row['half_on_cpu']['metrics']['max_delta'],0)
        self.assertTrue(all(q['max_delta']<=1e-5 for q in found['sweep']['rows']))
        # The dataset on record is the one that the processes read
        self.assertEqual({j['dataset'] for j in self.jobs},{r['provenance']['datasets'][0]['sha256']})
        self.assertTrue(self.c.get('/api/trace/'+r['id']).json()['complete'])
        status=self.c.get('/api/status').json()
        self.assertNotIn('acceleration',status['history'][0])
        zipfile.ZipFile(io.BytesIO(self.c.get('/api/export/'+r['id']).content)).extractall('export')
        out=subprocess.run([sys.executable,'export/code/reproduce.py'],capture_output=True,text=True)
        self.assertEqual((out.returncode,out.stdout.count('REPRODUCED')),(0,4),out.stdout+out.stderr)
    def test_a_failing_engine_is_reported_next_to_the_others(self):
        with patch.object(e,'usable',return_value=True):
            r=self.accelerate('cuda' if not s.torch.cuda.is_available() else 'mps')
        self.assertEqual(r['status'],'passed')
        reference,failed=r['acceleration']['engines']
        self.assertTrue(reference['equivalent'])
        self.assertFalse(failed['equivalent'])
        self.assertTrue(failed['error'])
        self.assertEqual(len(r['provenance']['evaluations']),1)
        self.assertEqual(r['acceleration']['comparisons'],[])
    def test_requests(self):
        self.accelerate(status=422)
        self.accelerate('onnx','onnx',status=422)
        self.accelerate('unknown',status=422)
        with patch.object(e.torch.cuda,'is_available',return_value=False):
            self.accelerate('cuda',status=422)
    def test_timeout(self):
        with patch.object(a.subprocess,'run',side_effect=subprocess.TimeoutExpired('x',1)):
            self.assertIn('No result',a.isolated({})['error'])
        with patch.object(a.subprocess,'run',return_value=subprocess.CompletedProcess([],-9,'','')):
            self.assertIn('status -9',a.isolated({})['error'])

class States(Isolated):
    """When an accelerated engine counts as validated. A CPU engine stands in for the device."""
    def setUp(self):
        super().setUp()
        self.addCleanup(patch.stopall)
        usable,load=e.usable,e.load
        patch.object(e,'usable',lambda k:k=='mps' or usable(k)).start()
        patch.object(s,'load',lambda k,v=None:load('torch' if k=='mps' else k,v)).start()
        found=lambda members,data:dict(engines=[dict(engine=k,sha256=m,reference=r,equivalent=self.good or k=='torch',error=None if self.good else 'Difference',metrics=dict(mae=.04)) for k,(m,r) in members.items()])
        patch.object(a,'run',found).start()
        self.good=True
    def state(self):
        return self.c.get('/api/status').json()['models']['mps']['state']
    def infer(self):
        return self.c.post('/api/infer/mps').status_code
    def measure(self):
        r=self.c.post('/api/acceleration',json=['mps']).json()
        self.assertEqual(r['status'],'passed',r)
        return r
    def test_cpu_engines_need_no_certificate(self):
        self.assertEqual({k for k,v in self.c.get('/api/status').json()['models'].items() if v['state']=='validated'},{'torch','tree','onnx','fused','int8'})
    def test_experimental_until_measured(self):
        self.assertEqual((self.state(),self.infer()),('experimental',422))
        self.measure()
        self.assertEqual((self.state(),self.infer()),('validated',200))
    def test_a_later_failure_withdraws_the_state(self):
        self.measure()
        self.good=False
        self.measure()
        self.assertEqual((self.state(),self.infer()),('experimental',422))
    def test_other_conditions_withdraw_the_state(self):
        r=self.measure()
        here=provenance.conditions(r['provenance'])
        self.assertTrue(self.certificate(r,here)['equivalent'])
        for part in here:
            with self.subTest(changed=part):
                self.assertIsNone(self.certificate(r,{**here,part:'other'}))
        self.assertIsNone(a.certificate('mps',dict(sha256='other'),e.active('torch'),[r],here))
        self.assertIsNone(a.certificate('mps',e.active('mps'),dict(sha256='other'),[r],here))
    def certificate(self,r,conditions):
        return a.certificate('mps',e.active('mps'),e.active('torch'),[r],conditions)
    def test_an_edited_record_validates_nothing(self):
        self.good=False
        r=self.measure()
        path=s.root/(r['id']+'.json')
        r['acceleration']['engines'][1]['equivalent']=True
        path.write_text(json.dumps(r))
        self.assertEqual(self.state(),'experimental')

class Hardware(Isolated):
    def test_accelerated_engines(self):
        """The whole protocol on every accelerated engine that this computer has. A skip is not a pass."""
        for k in sorted(e.accelerated):
            with self.subTest(engine=k):
                if not e.available(k):
                    self.skipTest(f'{k}: device or provider unavailable')
                r=self.c.post('/api/acceleration',json=[k]).json()
                self.assertEqual(r['status'],'passed',r.get('error'))
                self.assertIsNone(r['acceleration']['engines'][1]['error'])
                self.assertEqual(self.c.post('/api/infer/'+k).status_code,200)
