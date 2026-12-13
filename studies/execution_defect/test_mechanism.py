import copy
import itertools
import json
from pathlib import Path

import torch
import mechanism as M
from tools.permframe_certify import layer0_token_operators
from zoology.config import ModelConfig
from zoology.model import LanguageModel


class EmptyInner(torch.nn.Module):
    def __init__(self, **kwargs): super().__init__()
    def forward(self,x,**kwargs): return x


def test_operators_match_original_extractor():
    for task in ['a5','s5']:
        for seed in range(12311,12316):
            ck=torch.load(M.SOURCE/f'results/pushback/PB-{task}-orbit-gdp-nh4-lr1e-3-s{seed}.pt',map_location='cpu')
            cfg=copy.deepcopy(ck['config']['model'])
            cfg['sequence_mixer']['kwargs']['inner']={'name':'test_mechanism.EmptyInner','kwargs':{}}
            model=LanguageModel(ModelConfig(**cfg)).cpu().eval()
            omitted=model.load_state_dict(ck['state_dict'],strict=False)
            assert not omitted.missing_keys
            assert all('.sequence_mixer.inner.' in k for k in omitted.unexpected_keys)
            Q,s,_,_,_=M.load(task,seed)
            _,original,original_s=layer0_token_operators(model,len(Q))
            assert torch.equal(Q,original)
            assert torch.equal(s,original_s)


def test_moments_against_all_words(monkeypatch):
    monkeypatch.setattr(M,'LENGTHS',[1,2,3,4])
    Q=torch.tensor([[[.9,.2],[-.1,1.]],[[1.,-.3],[.2,.8]]],dtype=torch.float64)
    start=torch.tensor([.7,-.2],dtype=torch.float64)
    T=torch.tensor([[1,2,0],[2,0,1]])
    C=torch.tensor([[.2,.4],[.5,-.7],[-.3,.6]],dtype=torch.float64)
    predicted=M.moments(Q,start,T,C)
    for L,p in zip(M.LENGTHS,predicted):
        errors=[]
        for word in itertools.product(range(2),repeat=L):
            x=start.clone(); g=0
            for a in word: x=Q[a]@x; g=int(T[a,g])
            errors.append(float((x-C[g]).square().sum()))
        assert abs(p-sum(errors)/len(errors))<1e-12
