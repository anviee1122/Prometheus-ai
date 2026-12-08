import unittest, tempfile, os
from pathlib import Path
try:
    import main
    from fastapi.testclient import TestClient
except ModuleNotFoundError as exc:
    main=None
    missing=str(exc)

@unittest.skipIf(main is None, 'Backend dependencies unavailable')
class APITests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.old=os.environ.get('PROMETHEUS_DB')
        os.environ['PROMETHEUS_DB']=str(Path(self.tmp.name)/'test.db')
        self.client=TestClient(main.app)
    def tearDown(self):
        self.client.close()
        if self.old is None: os.environ.pop('PROMETHEUS_DB',None)
        else: os.environ['PROMETHEUS_DB']=self.old
        self.tmp.cleanup()
    def test_status(self):
        self.assertEqual(self.client.get('/api/status').json()['runs'],0)
    def test_logic(self):
        r=self.client.post('/api/run',json={'mode':'logic','query':'iff(A,B)\nA\nB'})
        self.assertEqual(r.status_code,200)
        self.assertTrue(r.json()['answer'].startswith('Entailed'))
    def test_counterexample(self):
        self.assertIn('Counterexample',main.logic('implies(A,B)\nB\nA'))
    def test_origin(self):
        self.assertEqual(self.client.post('/api/run',headers={'Origin':'https://example.com'},json={'query':'test'}).status_code,403)
    def test_invalid_pdf(self):
        self.assertEqual(self.client.post('/api/upload',files={'file':('bad.pdf',b'bad','application/pdf')}).status_code,400)
