import numpy as np
from studies.rebuttal.matched_extraction import scan,name_readout,verify,select,transition_votes


def test_split_states_are_allowed_by_exact_verifier():
    truth=np.array([[1,0],[0,1]])
    delta=np.array([[1,0,3,2],[2,3,0,1]])
    out=np.array([0,1,0,1])
    result=verify(delta,out,0,truth,0)
    assert result["passed"] and result["reachable_pairs"]==4
    out[3]=0
    result=verify(delta,out,0,truth,0)
    assert not result["passed"] and result["word"]


def test_missing_transitions_do_not_wrap_to_final_state():
    table=np.array([[1,-1]])
    assert scan(table,np.array([[0,0,0]]),0).tolist()==[[1,2,2]]
    assert not verify(table,np.array([0,1]),0,np.array([[1,0]]),0)["passed"]


def test_readout_and_transition_learning_on_known_machine():
    truth=np.array([[1,0],[0,1]])
    words=np.array([[0,1,0,0],[1,0,1,0],[0,0,1,1]])
    labels=scan(truth,words,0)
    recovered,meta=transition_votes(labels,words,0,2)
    assert np.array_equal(recovered,truth) and meta["missing"]==0
    readout,stats=name_readout(recovered,0,words,labels)
    assert readout.tolist()==[0,1] and stats["named_states"]==2
    assert verify(recovered,readout,0,truth,0)["passed"]


def test_selection_has_no_task_truth_input():
    candidates=[dict(id="large",K=20,missing=0,selection_agreement=.9999,task_pass=True),
                dict(id="small",K=10,missing=0,selection_agreement=.999,task_pass=False),
                dict(id="incomplete",K=1,missing=2,selection_agreement=1.,task_pass=True)]
    assert select(candidates)=={"relative":"small","strict":"small"}
    for c in candidates:c["task_pass"]=not c["task_pass"]
    assert select(candidates)=={"relative":"small","strict":"small"}


def test_codebook_can_be_built_without_labels_or_task_order():
    import torch
    from types import SimpleNamespace
    from tools.regenerative_eval import build_codebook
    operators=torch.tensor([[[1.]], [[-1.]], [[1.]], [[-1.]]])
    make=lambda:SimpleNamespace(collected=[operators],collected_states=[operators[:,:,0]])
    blind=make();labelled=make()
    result=build_codebook(blind,None,0,.5,.05,16)
    other=build_codebook(labelled,torch.tensor([3,5,3,5]),6,.5,.05,16)
    assert result['regenerated'] and result['codebook_size']==2
    assert torch.equal(blind.codebook,labelled.codebook)
    assert 'diagnostic_labels_seen' not in result
