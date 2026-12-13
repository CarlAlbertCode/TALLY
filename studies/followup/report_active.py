"""Summarise the full active learner alongside the retained matched comparison."""
import csv
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
HERE=Path(__file__).parent


def main():
    cases=[]
    for group in ('a5','a6','a7'):
        for seed in (12301,12302,12303):
            folder='active' if group=='a5' else 'active_extended'
            path=HERE/f'results/{folder}/{group}-{seed}/report.json'
            if not path.exists():raise RuntimeError(f'incomplete active cohort: {path.relative_to(ROOT)}')
            rec=json.loads(path.read_text());selected=rec['selection']['aalpy']['relative']
            candidate=next((c for c in rec['methods']['aalpy'] if c['id']==selected),None)
            last=rec['methods']['aalpy'][-1] if rec['methods']['aalpy'] else None
            cases.append({'group':group,'seed':seed,'source':str(path.relative_to(ROOT)),'termination':rec['termination'],
                          'hypotheses':len(rec['methods']['aalpy']),'selected':selected,'selected_states':candidate['K'] if candidate else None,
                          'task_passed':candidate['task_verification']['passed'] if candidate else False,
                          'prediction_passed':candidate['teacher_verification']['passed'] if candidate else False,
                          'native_passed':candidate['native_verification']['passed'] if candidate else False,
                          'last_native_passed':last['native_verification']['passed'] if last else False,
                          'last_task_passed':last['task_verification']['passed'] if last else False,
                          'logical_positions':rec['queries']['logical_positions'],'physical_positions':rec['queries']['physical_positions'],
                          'seconds':rec['seconds_learning'],'counterexamples':sum(bool(c.get('counterexample')) for c in rec['methods']['aalpy']),
                          'counterexamples_where_teacher_is_wrong':sum(c.get('counterexample_audit',{}).get('neural_output')!=c.get('counterexample_audit',{}).get('expected_task') for c in rec['methods']['aalpy'] if c.get('counterexample_audit'))})
    audit=json.loads((HERE/'results/independent-checks.json').read_text())
    for c in cases:
        matches=[d for d in audit['active']['details'] if d['group']==c['group'] and d['seed']==c['seed'] and d['id']==c['selected'] and d['states']==c['selected_states']]
        assert matches
        assert all(d['posthoc_task_map_diagnostic']==matches[0]['posthoc_task_map_diagnostic'] for d in matches)
        c['task_map_diagnostic']=matches[0]['posthoc_task_map_diagnostic']
    counts=lambda predicate,field:sum(c[field] for c in cases if predicate(c))
    total={key:sum(c[key] for c in cases) for key in ('task_passed','prediction_passed','native_passed','last_native_passed','last_task_passed','counterexamples','counterexamples_where_teacher_is_wrong')}
    total['consistent_task_maps']=sum(c['task_map_diagnostic']['consistent_task_map'] for c in cases)
    total['completed_sweeps']=sum(c['termination']=='no counterexample found' for c in cases)
    summary={'checkpoints':9,'reported_protocol':'original A5 budget and fixed larger-task extension','totals':total,'cases':cases}
    (HERE/'results/active-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (HERE/'results/active-summary.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(cases[0]));writer.writeheader();writer.writerows(cases)
    from studies.rebuttal.report import matched
    matched()
    path=ROOT/'paper/generated/revision_comparison.tex';text=path.read_text()
    row=(f"AALpy L$^\\ast$ & Model outputs & {counts(lambda c:c['group']!='a7','task_passed')}/6 & "
         f"{counts(lambda c:c['group']=='a7','task_passed')}/3 & {counts(lambda c:c['group']=='a7','prediction_passed')}/3"+r' \\')
    text=text.replace(r'\bottomrule',row+'\n'+r'\bottomrule',1)
    text=text.replace('Passive rows retain the original failures.','Passive rows retain the original failures. The AALpy row uses the stated bounded active protocol; see Appendix~\\ref{app:matched}.')
    text=text.split(r'\end{table}',1)[0]+r'\end{table}'+"\n"
    text+=r"""Operator recovery and the tolerant black box method verify 9/9 selected machines with task label naming,
and 8/9 with prediction naming; both fail on the same output label. Passive state clustering verifies the six
smaller cases. On $A_7$, the geometrically initialised 2,520-state candidate lacks exactly one transition per run.
A documented successor query amendment fills that entry without changing any observed transition: all three
then verify with task labels and two with predictions.

AALpy's published L$^\ast$ learner and counterexample oracle \citep{muskardin2022rnn,muskardin2022aalpy}
verify 7/9 selected machines with each shared naming source. All three $A_7$ searches reach the query cap.
A separate task-map diagnostic finds correct transitions in all nine selected hypotheses, including redundant
states; the two task-readout failures leave one and 97 states unnamed. This diagnostic uses the task specification
and does not repair the scored readouts. Native Mealy outputs verify on 6/9. These results distinguish learned
transitions, naming coverage and teacher errors; they do not establish exclusive recovery capability for operator
geometry or an intrinsic limit of active extraction. The earlier selection advantage does not persist under
this common protocol. The operator contribution is the quantitative error analysis,
intervention and compact execution representation. Appendix~\ref{app:matched} gives protocols and all outcomes.
"""
    path.write_text(text)
    lines=['\\begin{tabular}{@{}lrrrrrl@{}}',r'\toprule','Model & Tried & \\shortstack{Selected\\\\states} & Task & Prediction & Native & Stop \\\\',r'\midrule']
    for c in cases:
        label=f"${c['group'][0].upper()}_{c['group'][1:]}$/{c['seed']}"
        yes=lambda v:'yes' if v else 'no'
        reason={'no counterexample found':'complete','logical input positions':'query cap','wall time':'time cap','learning round cap':'round cap','hypothesis state cap':'state cap'}.get(c['termination'],c['termination'])
        lines.append(f"{label} & {c['hypotheses']} & {c['selected_states'] or '--'} & {yes(c['task_passed'])} & {yes(c['prediction_passed'])} & {yes(c['native_passed'])} & {reason}"+r' \\')
    lines.extend([r'\bottomrule',r'\end{tabular}'])
    (ROOT/'paper/generated/tab_active_extraction.tex').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='cases'},indent=2))

if __name__=='__main__':main()
