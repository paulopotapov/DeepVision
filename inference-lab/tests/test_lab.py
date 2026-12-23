import os,shutil,tempfile,unittest,io,json,subprocess,sys
from unittest.mock import patch
from fastapi.testclient import TestClient
from PIL import Image
import server as s
import engines as e
from spectral import *
from optimize_pre import fast

class Lab(unittest.TestCase):
    def setUp(self):
        old=os.getcwd()
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir,old)
        shutil.copytree('models',tmp.name+'/models')
        os.chdir(tmp.name)
        os.mkdir('experiments')
        self.c=TestClient(s.app)
        self.addCleanup(self.c.close)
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
            self.assertLess(abs(e.load(k)(features(x))-y).mean(),.06)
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
        e.artifact('torch').write_bytes(b'bad')
        self.assertEqual(self.c.get('/api/ready').status_code,503)
        self.assertEqual(self.c.post('/api/convert/onnx').json()['status'],'failed')
        self.assertEqual(e.artifact('onnx').read_bytes(),orig)
    def test_gpu_failure(self):
        with patch.object(torch.cuda,'is_available',return_value=False):
            for k in e.gpu:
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
    @unittest.skipUnless(torch.cuda.is_available(),'NVIDIA required')
    def test_cuda(self):
        for k in e.gpu:
            if e.available(k):
                e.benchmark(k,256)
