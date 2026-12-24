import os,shutil,tempfile,unittest,io,json,subprocess,sys
from unittest.mock import patch
from fastapi.testclient import TestClient
from PIL import Image
import server as s
import engines as e
from spectral import *
from optimize_pre import fast

def damage(path):
    """Overwrite a stored file, which is read-only to prevent exactly this."""
    path.chmod(0o644)
    path.write_bytes(b'bad')

class Isolated(unittest.TestCase):
    """Run in a temporary folder with the shipped models and an empty registry."""
    def setUp(self):
        old=os.getcwd()
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir,old)
        shutil.copytree('models',tmp.name+'/models',ignore=shutil.ignore_patterns('registry'))
        os.chdir(tmp.name)
        os.mkdir('experiments')
        # As at server start
        e.registry.adopt()
        self.c=TestClient(s.app)
        self.addCleanup(self.c.close)

class Lab(Isolated):
    def test_features(self):
        from import_spectra import reduce_bands
        np.testing.assert_allclose(reduce_bands(np.ones(63)),np.ones(3))
        self.assertRaises(ValueError,reduce_bands,np.ones(62))
        x,y=simulate(42,128)
        np.testing.assert_array_equal(x,simulate(42,128)[0])
        self.assertFalse(np.array_equal(x,simulate(43,128)[0]))
        np.testing.assert_allclose(features(x),fast(x),atol=2e-6)
        for bad in (np.zeros((2,3)),np.full((2,3),np.nan),np.ones((2,2))):
            self.assertRaises(ValueError,features,bad)
    def test_train(self):
        subprocess.run([sys.executable,s.__file__.replace('server.py','spectral.py')],check=True)
        x,y=simulate(44,4096)
        for k in ('torch','tree'):
            made=e.registry.version(k,2)
            self.assertEqual(made['origin'],'trained')
            self.assertLess(abs(e.load(k,made)(features(x))-y).mean(),.06)
            self.assertEqual(e.active(k)['version'],1)
    def test_conversion(self):
        for k in ('onnx','fused','int8'):
            r=self.c.post('/api/convert/'+k).json()
            self.assertEqual(r['status'],'passed',r)
            self.assertLess(r['validation']['max_delta'],.06 if k=='int8' else 1e-5)
        self.assertEqual(self.c.post('/api/convert/int4').status_code,422)
    def test_upload(self):
        for fmt in ('PNG','TIFF'):
            data=io.BytesIO()
            Image.new('RGB',(3,5),(100,130,140)).save(data,fmt)
            j=self.c.post('/api/infer/torch?fmt=image',content=data.getvalue()).json()
            self.assertEqual(len(j['map']),15)
        self.assertEqual(self.c.post('/api/infer/tree?fmt=csv',content=b'.4,.5,.6').status_code,200)
        for fmt,b in [('image',b'xxx'),('csv',b'1,2'),('csv',b'nan,.1,.2'),('csv',b'0,0,0')]:
            self.assertEqual(self.c.post('/api/infer/torch?fmt='+fmt,content=b).status_code,422)
        self.assertEqual(self.c.post('/api/infer/torch',content=b'x'*4194305).status_code,413)
    def test_api(self):
        self.assertEqual(self.c.post("/api/convert/onnx",headers={"Origin":"http://example.org"}).status_code,403)
        for name in ('health','ready','status'):
            self.assertEqual(self.c.get('/api/'+name).status_code,200)
        for batch in (0,-1,3,8192):
            self.assertEqual(self.c.post('/api/benchmark?batch='+str(batch),json=['torch']).status_code,422)
        j=self.c.post('/api/benchmark?batch=1024',json=['torch','fused']).json()
        self.assertEqual(j['status'],'passed')
        r=j['results'][0]
        self.assertEqual(len(r['raw_ms']),50)
        self.assertAlmostEqual(r['p95'],np.percentile(np.array(r['raw_ms'])[:,1],95))
        self.assertEqual(j,self.c.get('/api/report/'+j['id']).json())
        with s.lock:
            self.assertEqual(self.c.post('/api/benchmark',json=['torch']).status_code,409)
    def test_corruption(self):
        orig=e.artifact('onnx').read_bytes()
        damage(e.artifact('torch'))
        self.assertEqual(self.c.post('/api/infer/torch').status_code,503)
        self.assertEqual(self.c.get('/api/ready').status_code,503)
        self.assertEqual(self.c.post('/api/convert/onnx').json()['status'],'failed')
        self.assertEqual(e.artifact('onnx').read_bytes(),orig)
    def test_gpu_failure(self):
        with patch.object(torch.cuda,'is_available',return_value=False):
            for k in sorted(e.gpu):
                self.assertEqual(self.c.post('/api/infer/'+k).status_code,422)
        with patch.object(s,'benchmark',side_effect=torch.cuda.OutOfMemoryError('simulated')):
            j=self.c.post('/api/benchmark',json=['torch']).json()
            self.assertEqual(j['status'],'failed')
            self.assertEqual(j['results'],[])
    def test_interrupted(self):
        with patch.object(s,'benchmark',side_effect=KeyboardInterrupt):
            self.assertRaises(KeyboardInterrupt,s.experiment,'benchmark',['torch'],1)
        self.assertEqual(s.status()['history'][0]['status'],'running')
        import importlib
        importlib.reload(s)
        self.assertEqual(s.status()['history'][0]['status'],'interrupted')
    def test_cuda(self):
        # One result per GPU engine, so an unavailable provider is never counted as a pass.
        for k in sorted(e.gpu):
            with self.subTest(engine=k):
                if not e.available(k):
                    self.skipTest(f'{k}: NVIDIA device or provider unavailable')
                e.benchmark(k,256)

class Predictions(Isolated):
    """Raw and post-processed outputs, using stub engines on synthetic spectra."""
    x=simulate(44,4096)[0]
    csv=b'.4,.5,.6\n.5,.6,.7\n.6,.7,.8'
    def stub(self,fn):
        """Replace the tree engine, which has no equivalence gate. Keep the reference."""
        load=e.load
        fake=lambda k,version=None:fn if k=='tree' else load(k,version)
        for module in (e,s):
            p=patch.object(module,'load',fake)
            p.start()
            self.addCleanup(p.stop)
    def infer(self):
        return self.c.post('/api/infer/tree?fmt=csv',content=self.csv)
    def rejected(self,fn,message):
        self.stub(fn)
        with self.assertRaisesRegex(ValueError,message):
            e.benchmark('tree',1024,reps=1)
        r=self.infer()
        self.assertEqual(r.status_code,422)
        self.assertRegex(r.json()['detail'],message)
    def test_shape_flat(self):
        self.rejected(lambda z:np.full(len(z),.5,'f'),'shape')
    def test_shape_extra_column(self):
        self.rejected(lambda z:np.full((len(z),2),.5,'f'),'shape')
    def test_shape_missing_row(self):
        self.rejected(lambda z:np.full((len(z)-1,1),.5,'f'),'shape')
    def compensating(self,good):
        """After `good` valid calls, drop one row and add it to the next batch."""
        sizes=[]
        def fn(z):
            i=len(sizes)-good
            n=len(z)+(0 if i<0 else -1 if i%2==0 else 1)
            sizes.append((len(z),n))
            return np.full((n,1),.5,'f')
        self.stub(fn)
        return sizes
    def test_compensating_batches_inference(self):
        sizes=self.compensating(0)
        data=b'.4,.5,.6\n'*8192
        r=self.c.post('/api/infer/tree?fmt=csv',content=data)
        self.assertEqual(r.status_code,422)
        self.assertRegex(r.json()['detail'],r'shape \(4095, 1\), expected \(4096, 1\)')
        self.assertEqual(sizes,[(4096,4095)])
    def test_compensating_batches_benchmark(self):
        # One timed repetition and five warm-ups are valid, so only quality evaluation can fail.
        sizes=self.compensating(6)
        with self.assertRaisesRegex(ValueError,r'shape \(1023, 1\), expected \(1024, 1\)'):
            e.benchmark('tree',1024,reps=1)
        self.assertEqual(sizes[6:],[(1024,1023)])
    def test_non_finite(self):
        for bad in (np.nan,np.inf,-np.inf):
            with self.subTest(value=bad):
                def fn(z):
                    raw=np.full((len(z),1),.5,'f')
                    raw[-1]=bad
                    return raw
                self.rejected(fn,'Non-finite')
    def test_postprocess(self):
        raw=np.array([[-.25],[0],[.5],[1],[1.5]],'f')
        kept=raw.copy()
        np.testing.assert_array_equal(e.postprocess(raw,5),np.array([[0],[0],[.5],[1],[1]],'f'))
        np.testing.assert_array_equal(raw,kept)
        self.assertEqual(e.out_of_range(raw),2)
    def test_out_of_range_inference(self):
        self.stub(lambda z:np.array([[-.25],[.5],[1.5]],'f'))
        j=self.infer().json()
        self.assertEqual(j['raw'],[-.25,.5,1.5])
        self.assertEqual(j['map'],[0,.5,1])
        self.assertEqual(j['mean'],.5)
        self.assertEqual(j['out_of_range'],2)
    def test_out_of_range_benchmark(self):
        self.stub(lambda z:np.full((len(z),1),1.5,'f'))
        r=e.benchmark('tree',1024,reps=1)
        y=simulate(44,4096)[1]
        self.assertAlmostEqual(r['mae'],float(abs(1-y).mean()),places=6)
        self.assertAlmostEqual(r['raw_mae'],float(abs(1.5-y).mean()),places=6)
        self.assertEqual((r['raw_min'],r['raw_max'],r['out_of_range']),(1.5,1.5,4096))
    def test_clipping_cannot_hide_raw_difference(self):
        ref=np.full((4,1),1,'f')
        q=e.compare(ref+.5,ref,ref)
        self.assertEqual((q['mae'],q['mae_change'],q['max_delta']),(0,0,.5))
    def test_benchmark_and_inference_agree(self):
        """Every CPU engine: the same spectra give the same raw and clipped values."""
        data=io.BytesIO()
        np.savetxt(data,self.x,delimiter=',',fmt='%.9g')
        for k in ('torch','tree','onnx','fused','int8'):
            with self.subTest(engine=k):
                raw=e.load(k)(fast(self.x))
                j=self.c.post(f'/api/infer/{k}?fmt=csv',content=data.getvalue()).json()
                np.testing.assert_array_equal(np.array(j['raw'],'f'),raw.ravel())
                np.testing.assert_array_equal(np.array(j['map'],'f'),raw.clip(0,1).ravel())
                self.assertEqual(j['out_of_range'],e.out_of_range(raw))
