"""Generate revision figures and tables from saved measurements."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).parent
RESULTS=HERE/'results'
PAPER=ROOT/'paper'
plt.rcParams.update({'font.family':'serif','font.size':8,'axes.titlesize':9,'axes.labelsize':8,'legend.fontsize':7,
                     'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})


def mechanism():
    files=sorted(RESULTS.glob('mechanism-*-1231[123].json'))
    records=[json.loads(p.read_text()) for p in files if 'failure' not in p.name]
    assert len(records)==6 and all(len(r['arms'])==4 for r in records)
    fig,axes=plt.subplots(1,2,figsize=(6.5,2.5),layout='constrained')
    colors={'a5':'#245c9c','s5':'#ba592e'}
    original=ROOT/'studies/execution_defect/results'
    for task in ('a5','s5'):
        pairs=[]
        for seed in range(12311,12316):
            rec=json.loads((original/f'{task}-{seed}.json').read_text())
            pairs.extend((v['predicted_mse'],v['mse']) for v in rec['lengths'].values())
        x,y=np.array(pairs).T
        axes[0].scatter(x,y,s=12,alpha=.65,color=colors[task],label='$A_5$' if task=='a5' else '$S_5$',edgecolors='none')
    axes[0].plot([1e-5,15],[1e-5,15],color='.3',lw=.8,ls='--')
    axes[0].set(xscale='log',yscale='log',xlabel='Predicted mean squared error',ylabel='Measured mean squared error',
                title='(a) Error predicted from frozen operators')
    axes[0].legend(frameon=False)
    for rec in records:
        etas=(.5,1.,2.);horizons=[rec['arms'][str(e)]['first_below_90'] for e in etas]
        yy=[65536 if h is None else h for h in horizons]
        marker={12311:'o',12312:'s',12313:'D'}[rec['seed']]
        axes[1].plot(range(3),yy,color=colors[rec['task']],lw=1,marker=marker,markersize=3,alpha=.8,
                     ls='-' if rec['task']=='a5' else '--')
        for x,h in enumerate(horizons):
            if h is None:axes[1].scatter(x,65536,marker='^',s=35,color=colors[rec['task']],zorder=5)
    axes[1].set_yscale('log',base=2)
    axes[1].set_xticks([0,1,2],['Half','Original','Double'])
    axes[1].set_yticks([512,2048,8192,32768,65536],['512','2,048','8,192','32,768','>32,768'])
    axes[1].set(xlabel=r'Defect scale $\eta$',ylabel='First tested length below 90%',title='(b) Six paired interventions',ylim=(350,100000))
    axes[1].text(.98,.98,'Exact: no errors through 32,768',transform=axes[1].transAxes,ha='right',va='top',fontsize=7)
    fig.savefig(PAPER/'figures/revision-mechanism.pdf');fig.savefig(PAPER/'figures/revision-mechanism.png',dpi=200);plt.close(fig)
    rows=[];tex=['\\begin{tabular}{@{}llrrrr@{}}','\\toprule','Task & Seed & Half & Original & Double & Exact \\\\','\\midrule']
    for rec in records:
        vals=[rec['arms'][str(e)]['first_below_90'] for e in (.5,1.,2.,0.)]
        fmt=lambda v:('$>32{,}768$' if v is None else f'{v:,}')
        tex.append((' $A_5$' if rec['task']=='a5' else '$S_5$')+' & '+str(rec['seed'])+' & '+' & '.join(fmt(v) for v in vals)+r' \\')
        rows.append({'task':rec['task'],'seed':rec['seed'],**{str(e):rec['arms'][str(e)]['first_below_90'] for e in (0.,.5,1.,2.)}})
    tex+=['\\bottomrule','\\end{tabular}']
    (PAPER/'generated/tab_revision_mechanism.tex').write_text('\n'.join(tex)+'\n')
    biased=[v for r in records if 'biased_iid' in r for v in r['biased_iid']['observations'].values()]
    summary={'cohort':rows,'new_replication_cases':5,'previously_reported_cases':1,
             'biased_mean_relative_discrepancy':float(np.mean([abs(v['mse']-v['predicted_mse'])/v['predicted_mse'] for v in biased])),
             'biased_cells':len(biased),'exact_errors':0,
             'all_ordered':all((r['arms']['0.5']['first_below_90'] or 65536)>r['arms']['1.0']['first_below_90']>r['arms']['2.0']['first_below_90'] for r in records)}
    assert all(v['accuracy']==1. for r in records for v in r['arms']['0.0']['observations'].values())
    (RESULTS/'mechanism-summary.json').write_text(json.dumps(summary,indent=2)+'\n')





def matched():
    reports=[json.loads(p.read_text()) for p in sorted((RESULTS/'matched').glob('*/report.json'))]
    completed=[json.loads(p.read_text()) for p in sorted((RESULTS/'completion').glob('*/report.json'))]
    assert len(reports)==9 and len(completed)==3
    methods=[('operator','Operator recovery','Token matrices'),('kmeans','K-means++','Transport states'),
             ('leader','State clustering, leader init.','Transport states'),('completion','Clustering + successor queries','Transport states'),
             ('blackbox','Tolerant black box','Model outputs')]
    summary={};rows=[]
    for method,name,access in methods:
        cohort=completed if method=='completion' else reports
        counts={};details=[]
        for group in ('a5','a6','a7'):
            group_records=[r for r in cohort if r['group']==group]
            values=[]
            for record in group_records:
                picked=record['selection'][method]['relative']
                candidate=next((c for c in record['methods'][method] if c['id']==picked),None)
                passed=candidate is not None and candidate['task_verification']['passed']
                teacher=candidate is not None and candidate['teacher_verification']['passed']
                strict=record['selection'][method]['strict']
                strict_candidate=next((c for c in record['methods'][method] if c['id']==strict),None)
                details.append({'group':group,'seed':record['seed'],'selected':picked,'passed':passed,'teacher_passed':teacher,
                                'strict_passed':strict_candidate is not None and strict_candidate['task_verification']['passed'],
                                'errors_32768':None if candidate is None else candidate['tests']['32768']['task_readout_errors']})
                values.append(passed)
            counts[group]={'passed':sum(values),'total':len(values)}
        summary[method]={'counts':counts,'details':details}
        small=sum(counts[g]['passed'] for g in ('a5','a6'));ns=sum(counts[g]['total'] for g in ('a5','a6'))
        a7=counts['a7'];teacher_a7=sum(d['teacher_passed'] for d in details if d['group']=='a7');rows.append([name,access,f'{small}/{ns}' if ns else '--',f"{a7['passed']}/{a7['total']}",f"{teacher_a7}/{a7['total']}"])
    tex=['\\begin{table}[ht]\\centering',
         r'\caption{Task correct selected machines under a common readout and verifier. The six smaller cases give identical counts with either naming source; the last two columns distinguish task labels from model predictions for the readout. Successor queries are an explicitly amended control on the three $A_7$ cases; the six smaller cases already pass without them. Passive rows retain the original failures.}\label{tab:matched}','\\begin{tabular}{@{}L{0.30\\linewidth}L{0.21\\linewidth}ccc@{}}',r'\toprule',
         'Method & Access & $A_5,A_6$ & \\shortstack{$A_7$\\\\labels} & \\shortstack{$A_7$\\\\predictions} \\\\',r'\midrule']
    tex += [' & '.join(row)+r' \\' for row in rows]
    tex += [r'\bottomrule',r'\end{tabular}',r'\end{table}',
    r'Operator recovery and the tolerant black box method both verify all nine checkpoints. Passive state clustering verifies the six smaller cases, but on $A_7$ its complete candidates fail. The geometrically initialised 2,520-state candidate has exactly one unobserved transition in each run. A documented amendment queries successors of representative prefixes. It fills that entry without changing any observed transition, and all three resulting machines verify. With task label naming, every verified selected machine has zero errors in the shared tests through 32,768. With prediction naming, operator recovery, completed state clustering and tolerant black box recovery all fail on the same output label in one $A_7$ checkpoint, leaving 2/3 verified. Correct transitions alone do not ensure correct answers.',
    '',r'This comparison does not establish exclusive recovery capability for operator geometry. It separates a sampling gap from a structural failure, and confirms recoverability through independent access routes. The earlier unmatched readouts understated the black box result. A strict 99.9\% teacher-agreement rule also rejects candidates with correct transitions on two $A_7$ checkpoints: agreement with an imperfect neural teacher is not a correctness criterion. The operator level contribution is the quantitative error analysis and intervention, alongside the compact execution representation. Protocols and implementation limits are in Appendix~\ref{app:matched}.']
    (PAPER/'generated/revision_comparison.tex').write_text('\n'.join(tex)+'\n')
    (RESULTS/'matched-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (RESULTS/'matched-summary.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['method','access','a5_a6_proved','a7_label_proved','a7_prediction_proved']);writer.writerows(rows)


if __name__=='__main__':
    mechanism()
    matched()
