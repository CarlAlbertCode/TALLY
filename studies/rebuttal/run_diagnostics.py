import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
out=Path(__file__).parent/'results/reproductions'
runs=[('a5xz7','orbit-gdp-nh4-sc',s,'product') for s in (12311,12312,12313)]
runs += [('z6b1','orbit-gdp-nh4-axis4-sc',12311,'partial'),('z6b1','orbit-gdp-nh4-reset-sc',12312,'partial')]
for task,arm,seed,kind in runs:
    name=f'{task}-{arm}-{seed}';checkpoint=out/(name+'.pt');deadline=time.time()+3600
    while not checkpoint.exists():
        if time.time()>deadline:raise TimeoutError(str(checkpoint))
        time.sleep(5)
    diagnostic=out/(name+'-diagnostic.json')
    if not diagnostic.exists():
        subprocess.run([sys.executable,'-u','studies/rebuttal/recovery_diagnostics.py','--kind',kind,'--checkpoint',str(checkpoint)],cwd=ROOT,check=True)
    if kind=='product':
        frame=out/(name+'-frame.json')
        if not frame.exists():
            subprocess.run([sys.executable,'tools/permframe_certify.py','--checkpoint',str(checkpoint),'--task',task,'--seed',str(seed),
                            '--frame','axis','--out',str(frame)],cwd=ROOT,env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'2'},check=True)
