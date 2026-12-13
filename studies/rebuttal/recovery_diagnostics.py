"""Diagnose recovery limits on explicitly regenerated checkpoints."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.regenerative_eval import load_model,make_problem,task_vocab,build_codebook,nearest
from tools.permframe_certify import layer0_token_operators
from tools.prove_all_lengths import task_transitions
from tools.restoration_eval import transport_fields
from zoology.mixers.tally_orbit import prefix_operator_scan,householder_pair
from studies.rebuttal.matched_extraction import sha,scan,name_readout,verify,predictions


@torch.no_grad()
def product(checkpoint,destination):
    model=load_model(checkpoint,'','a5xz7','cuda')
    f,Q,start=layer0_token_operators(model,4)
    words=torch.tensor(np.random.default_rng(2026110621).integers(4,size=(1024,128)),device='cuda')
    operators=Q.float()
    prefixes=prefix_operator_scan(operators[words])
    f.collected=[prefixes.reshape(-1,8,8)]
    f.collected_states=[(prefixes@start.float()).reshape(-1,8)]
    geometry=build_codebook(f,None,0,.5,.05,8192)
    record={'checkpoint_sha256':sha(checkpoint),'new_reproduction':True,'codebook':geometry,'source_sha256':sha(Path(__file__))}
    if hasattr(f,'codebook'):
        C=f.codebook;V=f.subspace
        token_actions=V.T@operators@V
        delta=torch.stack([nearest((q@C).flatten(1),C.flatten(1)) for q in token_actions]).cpu().numpy()
        initial=int(nearest(torch.eye(C.shape[-1],device='cuda').reshape(1,-1),C.flatten(1))[0])
        structure=destination.with_suffix('.npz')
        np.savez_compressed(structure,delta=delta,start=initial,codebook=C.cpu().numpy(),subspace=V.cpu().numpy())
        record['structure_sha256']=sha(structure)
        destination.write_text(json.dumps(record,indent=2)+'\n')
        truth,e=task_transitions('a5xz7');truth=truth.numpy()
        naming=np.random.default_rng(2026110622).integers(4,size=(2048,128))
        readout,named=name_readout(delta,initial,naming,scan(truth,naming,e))
        record.update(naming=named,verification=verify(delta,readout,initial,truth,e))
        np.savez_compressed(destination.with_name(destination.stem+'-readout.npz'),readout=readout)
        record['evaluation']={}
        for L in (128,2048,32768):
            x=np.random.default_rng(2026110623+L).integers(4,size=(64,L))
            y=scan(truth,x,e);pred=predictions(delta,readout,initial,x)
            record['evaluation'][str(L)]={'positions':int(y.size),'errors':int((pred!=y).sum())}
    destination.write_text(json.dumps(record,indent=2)+'\n')
    print(checkpoint.name,geometry,record.get('verification'),flush=True)


@torch.no_grad()
def collect(model,field,task,n,length,seed):
    problem=make_problem(task,task_vocab(task),n,length,seed)
    states=[];hidden=[];outputs=[]
    for i in range(0,n,16):
        h=model(problem.inputs[i:i+16].cuda(),return_embeddings=True)
        states.append(field.last_state.cpu().numpy().reshape(-1,field.dim))
        hidden.append(h.cpu().numpy().reshape(-1,h.shape[-1]))
        outputs.append(model.lm_head(h).argmax(-1).cpu().numpy().ravel())
    return np.concatenate(states),np.concatenate(hidden),np.concatenate(outputs),problem.labels.numpy().ravel()


def partial(checkpoint,destination):
    task='z6b1';model=load_model(checkpoint,'',task,'cuda');field=transport_fields(model)[0]
    train_s,train_h,_,y=collect(model,field,task,512,128,2026110631)
    test={L:collect(model,field,task,128,L,2026110632+L) for L in (128,2048)}
    record={'checkpoint_sha256':sha(checkpoint),'new_reproduction':True,'source_sha256':sha(Path(__file__)),
            'training_words':512,'test_words_per_length':128,'probes':{},'full_network':{}}
    for L,(_,_,pred,labels) in test.items():
        record['full_network'][str(L)]={'accuracy':float((pred==labels).mean()),
                    'tail_accuracy':float((pred==labels).reshape(128,L)[:,-64:].mean())}
    for kind,states,index in [('transport',train_s,0),('network',train_h,1)]:
        for name,estimator in [('linear',LogisticRegression(C=1.,max_iter=500)),
                               ('mlp',MLPClassifier(hidden_layer_sizes=(64,64),max_iter=100,early_stopping=True,
                                      validation_fraction=.1,n_iter_no_change=10,batch_size=512,random_state=2026110633))]:
            with threadpool_limits(limits=2):
                fitted=make_pipeline(StandardScaler(),estimator).fit(states,y)
                result={str(L):float((fitted.predict(values[index])==values[3]).mean()) for L,values in test.items()}
            record['probes'][kind+'_'+name]=result
            print(checkpoint.name,kind,name,result,flush=True)
    truth,e=task_transitions(task);truth=truth.numpy();K=truth.shape[1]
    centers=np.stack([train_s[y==g].mean(0) for g in range(K)])
    within=np.linalg.norm(train_s-centers[y],axis=1)
    separation=np.linalg.norm(centers[:,None]-centers[None],axis=-1)+np.eye(K)*1e9
    with torch.no_grad():
        block=model.backbone.layers[0]
        inputs=block.norm1(model.backbone.embeddings(torch.arange(len(truth),device='cuda')[None]))
        z=field.head_input(inputs)
        u,v=field.operator_head(z).float().chunk(2,-1)
        Q=householder_pair(u,v)[0].cpu().numpy()
        gate=torch.sigmoid(field.gate_head(z).float())[0].cpu().numpy()
        start=(field.start.float()/field.start.float().norm()).cpu().numpy()
        if field.reset_anchors:
            anchors=field.anchors.float()/field.anchors.float().norm(dim=-1,keepdim=True)
            target=(torch.softmax(field.anchor_head(z).float(),-1)@anchors)[0].cpu().numpy()
        else:target=np.broadcast_to(start,(len(Q),len(start)))
    images=np.stack([gate[a]*(centers@Q[a].T)+(1-gate[a])*target[a] for a in range(len(Q))])
    distances=np.linalg.norm(images[:,:,None]-centers[None,None],axis=-1)
    delta=distances.argmin(-1)
    initial=int(np.linalg.norm(centers-start,axis=1).argmin())
    epsilon=float(np.linalg.norm(images-centers[truth],axis=-1).max())
    record['supervised_center_diagnostic']={'uses_labels_to_construct_states':True,'states':K,
          'within_class_radius_max':float(within.max()),'within_class_radius_p95':float(np.quantile(within,.95)),
          'separation_min':float(separation.min()),'one_step_target_residual_max':epsilon,
          'center_transition_accuracy':float((delta==truth).mean()),'initial_label':initial,
          'finite_table_check':verify(delta,np.arange(K),initial,truth,e),
          'interpretation':'A diagnostic using label-defined centres, not blind extraction or a proof of neural execution.'}
    destination.write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--kind',choices=['product','partial'],required=True)
    args=p.parse_args();torch.set_num_threads(2)
    out=args.checkpoint.with_name(args.checkpoint.stem+'-diagnostic.json')
    started=time.time()
    (product if args.kind=='product' else partial)(args.checkpoint,out)
    record=json.loads(out.read_text());record['seconds']=time.time()-started;out.write_text(json.dumps(record,indent=2)+'\n')
