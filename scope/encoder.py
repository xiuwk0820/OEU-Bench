"""Current-state understanding through causal temporal convolution and gated readout."""
import math
import torch
from torch import nn
from torch.nn import functional as F

class CausalBlock(nn.Module):
 def __init__(self,dim,dilation):
  super().__init__();self.dilation=dilation;self.norm=nn.BatchNorm1d(dim);self.depth=nn.Conv1d(dim,dim,3,dilation=dilation,groups=dim);self.expand=nn.Conv1d(dim,dim*2,1);self.project=nn.Conv1d(dim,dim,1);self.gain=nn.Parameter(torch.full((1,dim,1),.1));self.drop=nn.Dropout(.2)
 def forward(self,x):
  y=self.norm(x);y=self.depth(F.pad(y,(2*self.dilation,0)));y=F.glu(self.expand(y),dim=1);return x+self.gain*self.drop(self.project(y))

class Encoder(nn.Module):
 def __init__(self,angular=False):
  super().__init__();self.angular=angular;self.blocks=nn.ModuleList([CausalBlock(512,d) for d in [1,2,4,8]])
  self.context_gate=nn.Sequential(nn.Linear(1024,128),nn.GELU(),nn.Linear(128,3));self.mix=nn.Linear(1536,512)
  self.readout=nn.Sequential(nn.Dropout(.5),nn.Linear(514,256),nn.ReLU(),nn.Dropout(.5),nn.Linear(256,64),nn.ReLU(),nn.Dropout(.5),nn.Linear(64,1))
 def features(self,x):
  raw=x
  if self.angular:x=F.normalize(x,dim=-1)
  y=x.transpose(1,2)
  for block in self.blocks:y=block(y)
  y=y.transpose(1,2)
  pools=[y[:,-1],y[:,-4:].mean(1),y[:,-16:].mean(1)];weights=self.context_gate(torch.cat((y[:,-1],y[:,-1]-y[:,-2]),-1)).softmax(-1)
  pooled=(torch.stack(pools,1)*weights[:,:,None]).sum(1)
  f=y[:,-1]+.25*self.mix(torch.cat((pooled,y[:,-1],y[:,-1]-y[:,-2]),-1))
  if self.angular:f=F.normalize(f,dim=-1)
  magnitude=torch.log1p(f.norm(dim=-1));motion=torch.log1p((raw[:,-1]-raw[:,-2]).norm(dim=-1))
  if self.angular:magnitude=torch.zeros_like(magnitude);motion=torch.zeros_like(motion)
  return f,torch.stack((magnitude,motion),-1),y
 def classify(self,f,stats):return self.readout(torch.cat((f,stats),-1)).squeeze(-1)
 def forward(self,x):
  f,stats,sequence=self.features(x);return dict(features=f,logits=self.classify(f,stats),stats=stats,sequence=sequence)
