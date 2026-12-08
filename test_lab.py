import unittest
from lab import EXAMPLES,run
class LabTests(unittest.TestCase):
 def test_examples(self):
  for mode,(_,_,query) in EXAMPLES.items():
   with self.subTest(mode=mode):
    answer,series,graph=run(mode,query)
    self.assertTrue(answer)
if __name__=='__main__': unittest.main()

class AccuracyTests(unittest.TestCase):
 def test_exponential(self):
  import json
  x=list(range(12)); y=[2**v for v in x]
  answer,points,_=run('regression',json.dumps({'x':x,'y':y}))
  self.assertIn('Best candidate: exponential',answer)
  for point in points: self.assertAlmostEqual(point['y'],2**point['x'],places=7)
 def test_quadratic(self):
  import json
  x=list(range(12)); answer,points,_=run('regression',json.dumps({'x':x,'y':[v*v for v in x]}))
  for point in points: self.assertAlmostEqual(point['y'],point['x']**2,places=7)
 def test_neural_finite(self):
  import math
  answer,points,_=run('neural',EXAMPLES['neural'][2])
  self.assertIn('Convergence warning:',answer)
  self.assertTrue(points)
  self.assertTrue(all(math.isfinite(p['y']) for p in points))
