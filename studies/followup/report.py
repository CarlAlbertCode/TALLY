"""Build the held-out endpoint prediction figure and table from saved results."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).parent


def main():
    records=[json.loads(p.read_text()) for p in sorted((HERE/'results/curvature').glob('curvature-*.json')) if 'predictions' not in p.name]
    records=[r for r in records if r['partition']=='heldout'];assert len(records)==4
    rows=[x for r in records for x in r['observations']]
    summary={'checkpoints':len(records),'checkpoint_relation_pairs':len(rows),'censored':sum(x['first_wrong_endpoint'] is None for x in rows),'methods':{},'per_checkpoint':[]}
    for key in ('magnitude_proxy','directional_prediction','quadratic_prediction'):
        ratio=np.array([x[key]/x['first_wrong_endpoint'] for x in rows if x[key] and x['first_wrong_endpoint']])
        factor=np.maximum(ratio,1/ratio)
        summary['methods'][key]={'within_factor_two':int((factor<=2).sum()),'finite_predictions':len(factor),'median_error_factor':float(np.median(factor)),'maximum_error_factor':float(factor.max())}
    summary['optimistic_constant_factor_two']=0
    for rec in records:
        v=np.array([x['first_wrong_endpoint'] for x in rec['observations']])
        count=max(int(((v>=x)&(v<=4*x)).sum()) for x in v)
        summary['optimistic_constant_factor_two']+=count
        summary['per_checkpoint'].append({'task':rec['task'],'seed':rec['seed'],'pairs':len(v),'optimistic_constant_factor_two':count,'metrics':rec['metrics']})
    summary['quadratic_finite_upper_bounds']=sum(x['quadratic_guaranteed_wrong_by'] is not None for x in rows)
    summary['median_bound_safe_fraction']=float(np.median([x['quadratic_guaranteed_correct_endpoints']/x['first_wrong_endpoint'] for x in rows]))
    (HERE/'results/prediction-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    plt.rcParams.update({'font.size':8.5,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
    fig,axes=plt.subplots(1,2,figsize=(6.5,2.65),gridspec_kw={'wspace':.37})
    colors=['#266792','#58a6aa','#ba6a22','#9b4377'];markers=['o','s','^','D']
    ax=axes[0];limits=(7,2000);line=np.geomspace(*limits,100)
    ax.fill_between(line,line/2,line*2,color='#e8edf1',zorder=0)
    ax.plot(line,line,'k--',linewidth=.8)
    for rec,color,marker in zip(records,colors,markers):
        x=[v['first_wrong_endpoint'] for v in rec['observations']];y=[v['quadratic_prediction'] for v in rec['observations']]
        ax.scatter(x,y,s=16,c=color,marker=marker,alpha=.75,label=f"{rec['task'].upper()} / {rec['seed']}",edgecolors='none')
    ax.set(xscale='log',yscale='log',xlim=limits,ylim=limits,xlabel='Observed loop repetitions',ylabel='Predicted loop repetitions',title='(a) Second-order prediction')
    ax.legend(frameon=False,fontsize=6.6,loc='upper left',handletextpad=.3,labelspacing=.2)
    ax.text(.98,.03,f"{summary['methods']['quadratic_prediction']['within_factor_two']} / {len(rows)} within factor two",transform=ax.transAxes,ha='right',fontsize=7.5)
    ax=axes[1]
    for key,color,label in [('magnitude_proxy','#7d8792','Magnitude only'),('directional_prediction','#ba6a22','First order'),('quadratic_prediction','#266792','Second order')]:
        ratio=np.array([x[key]/x['first_wrong_endpoint'] for x in rows]);factor=np.sort(np.maximum(ratio,1/ratio))
        ax.step(factor,np.arange(1,len(factor)+1)/len(factor),where='post',color=color,label=label,linewidth=1.5)
    ax.axvline(2,color='k',linewidth=.6,linestyle=':');ax.set(xscale='log',xlim=(1,8),ylim=(0,1.02),xlabel='Multiplicative prediction error',ylabel='Fraction of cases',title='(b) Prediction errors')
    ax.set_xticks([1,1.25,2,4,8],['1','1.25','2','4','8']);ax.xaxis.set_minor_locator(NullLocator());ax.legend(frameon=False,fontsize=7,loc='lower right')
    fig.subplots_adjust(left=.09,right=.99,bottom=.21,top=.87)
    fig.savefig(ROOT/'paper/figures/endpoint-prediction.pdf');fig.savefig(ROOT/'paper/figures/endpoint-prediction.png',dpi=160);plt.close(fig)
    lines=['\\begin{tabular}{@{}lrrrrrr@{}}',r'\toprule','Model & Pairs & Constant$^\\ast$ & Magnitude & \\shortstack{First\\\\order} & \\shortstack{Second\\\\order} & \\shortstack{Median\\\\factor} \\\\',r'\midrule']
    for rec in summary['per_checkpoint']:
        m=rec['metrics'];label=f"${rec['task'][0].upper()}_5$/{rec['seed']}"
        lines.append(f"{label} & {rec['pairs']} & {rec['optimistic_constant_factor_two']} & {m['magnitude_proxy']['within_factor_two']} & {m['directional_prediction']['within_factor_two']} & {m['quadratic_prediction']['within_factor_two']} & {2**m['quadratic_prediction']['median_absolute_log2_error']:.3f}"+r' \\')
    lines.extend([r'\bottomrule',r'\end{tabular}'])
    (ROOT/'paper/generated/tab_endpoint_prediction.tex').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='per_checkpoint'},indent=2))

if __name__=='__main__':main()
