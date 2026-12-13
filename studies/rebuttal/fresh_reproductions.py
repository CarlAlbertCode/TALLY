"""Regenerate missing diagnostic checkpoints without replacing historical results."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
out=Path(__file__).parent/'results/reproductions';out.mkdir(parents=True,exist_ok=True)
runs=[('a5xz7','orbit-gdp-nh4-sc',s,'tools/product_train.py') for s in (12311,12312,12313)]
runs += [('z6b1','orbit-gdp-nh4-axis4-sc',12311,'tools/distract_train.py'),('z6b1','orbit-gdp-nh4-reset-sc',12312,'tools/distract_train.py')]
for task,arm,seed,tool in runs:
    name=f'{task}-{arm}-{seed}';checkpoint=out/(name+'.pt')
    if checkpoint.exists():continue
    env={**os.environ,'ZOOLOGY_STRICT_DETERMINISM':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2',
         'WANDB_MODE':'disabled','ARM':arm,'SAVE_CONFIG':'1','SAVE_CKPT':str(checkpoint),'ZOOLOGY_RESULTS_DIR':str(out)}
    command=[sys.executable,tool,task,str(seed),'1e-3','128,2048']
    record={'task':task,'arm':arm,'seed':seed,'command':command,'new_reproduction':True,'start':time.time()}
    (out/(name+'-provenance.json')).write_text(json.dumps(record,indent=2)+'\n')
    with (out/(name+'.log')).open('w') as log:
        result=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    record.update(returncode=result.returncode,seconds=time.time()-record['start'])
    (out/(name+'-provenance.json')).write_text(json.dumps(record,indent=2)+'\n')
    print(name,'exit',result.returncode,'seconds',round(record['seconds'],1),flush=True)
    if result.returncode:raise SystemExit(result.returncode)
