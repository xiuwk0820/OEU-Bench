import unittest
try:
 import torch
 from scope.model import SCOPE,prediction_loss
 from scope.data import validity
 from scope.train import joint_loss
 import numpy as np
except ImportError:
 torch=None

@unittest.skipIf(torch is None,'Install requirements-scope.txt to test SCOPE')
class ScopeTests(unittest.TestCase):
 def test_shapes_and_causality(self):
  torch.set_num_threads(2);torch.manual_seed(42)
  model=SCOPE().eval();x=torch.randn(2,32,512);mask=validity([10,10],'cpu')
  with torch.no_grad():
   a=model(x,mask)
   changed=x.clone();changed[:,-1]=1000
   b=model(changed,mask)
  torch.testing.assert_close(a['predicted'],b['predicted'])
  self.assertEqual(a['predicted'].shape,(2,3,512))
  self.assertTrue(bool((a['correction'].abs()<=2).all()))
  with torch.no_grad():z=model(x,torch.zeros(2,3,dtype=torch.bool))
  torch.testing.assert_close(z['correction'],torch.zeros(2))
 def test_joint_gradients(self):
  torch.set_num_threads(2);model=SCOPE().train()
  x=torch.randn(8,32,512);ends=np.arange(8)+5;labels=torch.tensor([0,1])
  cfg=dict(rank_margin=.5,branch_mil_coefficient=.5,prediction_coefficient=.2,rank_coefficient=.2,temporal_coefficient=.5)
  loss,_=joint_loss(model,x,ends,labels,4,x[:2],ends[:2],torch.tensor([0.,1.]),cfg,'cpu')
  loss.backward()
  self.assertTrue(torch.isfinite(loss))
  self.assertTrue(model.predict_delta[-1].weight.grad.abs().sum()>0)
  self.assertTrue(model.encoder.readout[-1].weight.grad.abs().sum()>0)
  self.assertTrue(model.context_gate[-1].weight.grad.abs().sum()>0)
if __name__=='__main__':unittest.main()
