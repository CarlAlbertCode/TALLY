import random
import numpy as np
from aalpy.base import SUL
from aalpy.learning_algs import run_Lstar
from aalpy.oracles import StatePrefixEqOracle
from studies.followup.active_extraction import export_hypothesis,verify_native

class Cycle(SUL):
    def __init__(self):super().__init__();self.state=0
    def pre(self):self.state=0
    def post(self):pass
    def step(self,a):self.state=(self.state+a)%5;return self.state


def test_published_learning_and_export_on_exact_machine():
    random.seed(7);sul=Cycle();oracle=StatePrefixEqOracle([0,1],sul,walks_per_state=5,walk_len=5)
    hyp=run_Lstar([0,1],sul,oracle,'mealy',print_level=0)
    data=export_hypothesis(hyp,[0,1]);truth=np.array([np.arange(5),(np.arange(5)+1)%5])
    result=verify_native(data['delta'],data['native_outputs'],data['start'],truth,0)
    assert result['passed'] and result['reachable_pairs']==5
    data['native_outputs'][1,data['start']]=4
    assert not verify_native(data['delta'],data['native_outputs'],data['start'],truth,0)['passed']


def test_counterexample_refinement_is_exercised():
    class HiddenCycle(Cycle):
        def step(self,a):self.state=(self.state+a)%8;return int(self.state==0)
    random.seed(19);sul=HiddenCycle();oracle=StatePrefixEqOracle([0,1],sul,walks_per_state=10,walk_len=16)
    hyp,info=run_Lstar([0,1],sul,oracle,'mealy',print_level=0,return_data=True)
    assert info['learning_rounds']>1 and len(hyp.states)==8
    data=export_hypothesis(hyp,[0,1])
    from itertools import product
    for word in product((0,1),repeat=8):
        q=data['start'];total=0
        for a in word:
            total=(total+a)%8
            assert data['native_outputs'][a,q]==int(total==0)
            q=data['delta'][a,q]
