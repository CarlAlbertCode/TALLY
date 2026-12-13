"""Repeat the fixed larger-task cohort with the amended query budget."""
from pathlib import Path
import json
import sys
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from studies.followup import active_extraction as A
HERE=Path(__file__).parent

class ExtendedBudgetSUL(A.NetworkSUL):
    def __init__(self,model,alphabet,seconds=300,positions=10000000):
        super().__init__(model,alphabet,seconds=seconds,positions=positions)

if __name__=='__main__':
    torch.set_num_threads(4);A.NetworkSUL=ExtendedBudgetSUL
    for group in ('a6','a7'):
        for seed in (12301,12302,12303):
            out=HERE/'results/active_extended';directory=out/f'{group}-{seed}';directory.mkdir(parents=True,exist_ok=True)
            if (directory/'report.json').exists():continue
            budget={'logical_positions':10000000,'wall_seconds':300,'learning_rounds':10,'hypothesis_states':8192,
                    'source_sha256':A.M.sha(Path(__file__)),'adapter_sha256':A.M.sha(HERE/'active_extraction.py'),
                    'amendment_sha256':A.M.sha(HERE/'ACTIVE_BUDGET.md')}
            (directory/'budget.json').write_text(json.dumps(budget,indent=2)+'\n')
            A.run(group,seed,out)
