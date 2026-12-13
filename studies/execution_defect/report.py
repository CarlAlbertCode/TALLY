"""Rebuild the execution defect figure and audit the saved finite machines."""
import json
import argparse
from pathlib import Path
import hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def verify_machine(machine, task):
    delta, output, table = machine['transitions'], machine['readout'], task['transitions']
    assert len(delta) == len(table)
    assert output[machine['start']] == task['start']
    assert sorted(output) == list(range(len(output)))
    for a, row in enumerate(delta):
        assert len(row) == len(output)
        for g, h in enumerate(row):
            assert 0 <= h < len(output)
            assert output[h] == table[a][output[g]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=HERE/'results')
    parser.add_argument('--generality', type=Path, default=HERE/'generality')
    parser.add_argument('--paper', type=Path, default=ROOT/'paper')
    args = parser.parse_args()
    (args.paper/'figures').mkdir(parents=True, exist_ok=True)
    (args.paper/'generated').mkdir(parents=True, exist_ok=True)
    records = [json.loads(p.read_text()) for p in sorted(args.results.glob('*-123*.json'))]
    assert len(records) == 10
    threshold = json.loads((args.results/'frozen-threshold.json').read_text())['threshold']
    summary = []
    for row in records:
        lengths = sorted(map(int, row['lengths']))
        observed = next(n for n in lengths if row['lengths'][str(n)]['accuracy'] < .9)
        predicted = next(n for n in lengths if row['lengths'][str(n)]['predicted_mse']/row['margin']**2 >= threshold)
        summary.append({'task':row['task'], 'seed':row['seed'], 'observed':observed, 'predicted':predicted,
                        'factor':max(observed/predicted, predicted/observed),
                        'heldout':not (row['task'] == 'a5' and row['seed'] in [12311, 12312])})
    heldout = [r for r in summary if r['heldout']]
    intervention = json.loads((args.results/'intervention.json').read_text())
    error = [abs(v['mse']-v['predicted_mse'])/v['predicted_mse']
             for r in records for v in r['lengths'].values()]
    stats = {'mean_relative_mse_error': float(np.mean(error)),
             'heldout_factor_two': sum(r['factor'] <= 2 for r in heldout),
             'constant_8192_factor_two': sum(.5 <= r['observed']/8192 <= 2 for r in heldout),
             'heldout_count': len(heldout), 'intervention_failure_horizons': {}, 'prediction_records':summary}
    plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.45), constrained_layout=True)
    for task, marker, color in [('a5', 'o', '#176b9b'), ('s5', '^', '#be4d15')]:
        values = [v for r in records if r['task'] == task for v in r['lengths'].values()]
        axes[0].scatter([v['predicted_mse'] for v in values], [v['mse'] for v in values],
                        s=13, marker=marker, color=color, alpha=.7, label=task.upper())
    axes[0].plot([1e-5, 10], [1e-5, 10], color='.4', lw=1, ls='--')
    axes[0].set(xscale='log', yscale='log', xlim=(1e-5, 10), ylim=(1e-5, 10),
                xlabel='Predicted mean squared error', ylabel='Measured mean squared error',
                title='(a) Error from frozen operators')
    axes[0].legend(frameon=False, fontsize=8)
    for eta, color in [('0.0','#248457'), ('0.5','#176b9b'), ('1.0','#be4d15'), ('2.0','#884997')]:
        rows = intervention['arms'][eta]
        lengths = sorted(map(int, rows))
        acc = [rows[str(n)]['accuracy'] for n in lengths]
        stats['intervention_failure_horizons'][eta] = next((n for n, a in zip(lengths, acc) if a < .9), None)
        axes[1].plot(lengths, acc, '-o', ms=3, lw=1.3, color=color, label=rf'$\eta={float(eta):g}$')
    axes[1].axhline(.9, color='.5', ls=':', lw=1)
    axes[1].set(xscale='log', ylim=(-.03,1.04), xlabel='Sequence length',
                ylabel='Terminal transport accuracy', title='(b) Controlled execution defect')
    axes[1].legend(frameon=False, fontsize=8, loc='lower left')
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(args.paper/'figures/execution-defect.pdf')
    fig.savefig(args.paper/'figures/execution-defect.png', dpi=180)
    rows = []
    for name, label in [('canonical','Canonical'), ('labels','Labels permuted'),
                        ('randomized','Generators and labels changed'), ('generators','Generators changed')]:
        train = json.loads((args.generality/f'{name}-train.json').read_text())
        evaluation = json.loads((args.generality/f'{name}-evaluation.json').read_text())
        checkpoint_hash = hashlib.sha256((args.generality/f'{name}.pt').read_bytes()).hexdigest()
        certificate_hash = hashlib.sha256((args.generality/f'{name}-certificate.json').read_bytes()).hexdigest()
        assert checkpoint_hash == train['checkpoint_sha256'] == evaluation['checkpoint_sha256']
        assert certificate_hash == evaluation['frozen_certificate_sha256']
        best = min(train['log'], key=lambda v: v['val_loss'])
        if evaluation.get('proved'):
            machine = json.loads((args.generality/f'{name}-machine.json').read_text())
            task_path = args.generality/f'{name}-task.json'
            assert certificate_hash == machine['frozen_certificate_sha256']
            assert hashlib.sha256(task_path.read_bytes()).hexdigest() == machine['task_sha256']
            verify_machine(machine, json.loads(task_path.read_text()))
            tail = f"{evaluation['lengths']['32768']['neural_tail64_accuracy']:.3f}"
            states, proved = str(evaluation['states']), 'yes'
        else:
            tail, states, proved = '--', '--', 'no'
        rows.append(f'{label} & {best["val_accuracy"]:.3f} & {tail} & {states} & {proved} \\\\')
    table = '\\begin{tabular}{@{}L{0.30\\linewidth}cccc@{}}\n\\toprule\nPresentation & Validation & \\shortstack{Neural at\\\\32,768} & States & Proved \\\\\n\\midrule\n'
    table += '\n'.join(rows)+'\n\\bottomrule\n\\end{tabular}\n'
    (args.paper/'generated/tab_generality.tex').write_text(table)
    (args.results/'report.json').write_text(json.dumps(stats, indent=2)+'\n')
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
