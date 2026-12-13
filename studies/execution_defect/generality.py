"""Train the initial pair or amended pair of GRU transport controls."""
import argparse
import copy
import hashlib
import json
import random
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import mechanism as M
from zoology.config import ModelConfig
from zoology.model import LanguageModel
from zoology.data.word_problems import build_group,_compose

OUT=Path(__file__).parent/'generality'


def tasks():
    identity,gens,index=build_group('a5'); elems=sorted(index,key=index.get)
    base=torch.tensor([[index[_compose(g,e)] for e in elems] for g in [identity]+gens])
    rng=random.Random(20260922)
    order2=[g for g in elems if g!=identity and _compose(g,g)==identity]
    order3=[g for g in elems if g!=identity and _compose(g,_compose(g,g))==identity]
    while True:
        gg=[rng.choice(order2),rng.choice(order3)]; seen={identity}; front=[identity]
        while front:
            e=front.pop()
            for g in gg:
                h=_compose(g,e)
                if h not in seen: seen.add(h); front.append(h)
        if len(seen)==60: break
    tab=torch.tensor([[index[_compose(g,e)] for e in elems] for g in [identity]+gg])
    labels=list(range(60)); rng.shuffle(labels); labels=torch.tensor(labels)
    permuted=torch.zeros_like(tab); permuted[:,labels]=labels[tab]
    label_only=torch.zeros_like(base); label_only[:,labels]=labels[base]
    return [('canonical',base,index[identity],gens,list(range(60))),
            ('randomized',permuted,int(labels[index[identity]]),gg,labels.tolist()),
            ('labels',label_only,int(labels[index[identity]]),gens,labels.tolist()),
            ('generators',tab,index[identity],gg,list(range(60)))]


def data(T,e,n,L,seed):
    x=torch.randint(len(T),(n,L),generator=torch.Generator().manual_seed(seed))
    y=torch.empty_like(x); state=torch.full((n,),e,dtype=torch.long)
    for t in range(L): state=T[x[:,t],state]; y[:,t]=state
    return x,y


def main():
    global OUT
    parser=argparse.ArgumentParser()
    parser.add_argument('--amendment',action='store_true')
    parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args(); OUT=args.out
    OUT.mkdir(parents=True,exist_ok=True); torch.set_num_threads(4)
    template=torch.load(M.SOURCE/'results/pushback/PB-a5-orbit-gdp-nh4-lr1e-3-s12311.pt',map_location='cpu')['config']
    for name,T,e,gens,labels in tasks():
        if (name in ['labels','generators']) != args.amendment: continue
        if (OUT/f'{name}.pt').exists(): raise SystemExit(f'Refusing to overwrite {name}')
        torch.manual_seed(23401); np.random.seed(23401); random.seed(23401)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        cfg=copy.deepcopy(template); mc=cfg['model']; mc['name']='orbit-gru'
        mc['sequence_mixer']['kwargs']['inner']={'name':'zoology.mixers.rnn_baselines.GRUMixer','kwargs':{'hidden_size':64}}
        model=LanguageModel(ModelConfig(**mc)).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.001)
        X,Y=data(T,e,20000,128,23401); VX,VY=data(T,e,1024,128,23402)
        X,Y,VX,VY=[x.cuda() for x in (X,Y,VX,VY)]
        task={'transitions':T.tolist(),'start':e,'generators':gens,'label_permutation':labels}
        (OUT/f'{name}-task.json').write_text(json.dumps(task,indent=2))
        best=float('inf'); step=0; log=[]; begin=time.time()
        for epoch in range(2):
            order=torch.randperm(len(X),device='cuda')
            for lo in range(0,len(X),64):
                model.train(); ix=order[lo:lo+64]; pred=model(X[ix]); loss=F.cross_entropy(pred.flatten(0,1),Y[ix].flatten())
                opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); step+=1
                if step%100==0 or (epoch==1 and lo+64>=len(X)):
                    model.eval(); total=0.; hits=0
                    with torch.no_grad():
                        for j in range(0,len(VX),64):
                            z=model(VX[j:j+64]); yy=VY[j:j+64]
                            total+=float(F.cross_entropy(z.flatten(0,1),yy.flatten(),reduction='sum'))
                            hits+=int((z.argmax(-1)==yy).sum())
                    val=total/VY.numel(); acc=hits/VY.numel()
                    log.append({'step':step,'val_loss':val,'val_accuracy':acc,'seconds':time.time()-begin})
                    if val<best:
                        best=val
                        torch.save({'state_dict':{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},'config':cfg},OUT/f'{name}.pt')
                    print(name,step,round(val,5),round(acc,5),round(time.time()-begin,1),flush=True)
        (OUT/f'{name}-train.json').write_text(json.dumps({'seed':23401,'log':log,'source_sha256':M.sha(Path(__file__)),
          'checkpoint_sha256':M.sha(OUT/f'{name}.pt'),'task_sha256':M.sha(OUT/f'{name}-task.json'),
          'torch':torch.__version__,'best_val_loss':best},indent=2))

if __name__=='__main__':main()
