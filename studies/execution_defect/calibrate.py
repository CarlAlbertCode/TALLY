"""Freeze the two calibration models' threshold before held out evaluation."""
import argparse
import json
import math
from pathlib import Path


def calibrate(directory):
    records = []
    for seed in [12311, 12312]:
        row = json.loads((directory/f'a5-{seed}.json').read_text())
        lengths = sorted(map(int, row['lengths']))
        index = next(i for i, n in enumerate(lengths) if row['lengths'][str(n)]['accuracy'] < .9)
        if index == 0:
            raise ValueError('Failure has no lower bracketing horizon')
        bracket = lengths[index-1:index+1]
        normalized = [row['lengths'][str(n)]['predicted_mse']/row['margin']**2 for n in bracket]
        records.append({'seed':seed, 'bracket':bracket, 'normalized_mse_bracket':normalized})
    threshold = math.exp(sum(math.log(x) for r in records for x in r['normalized_mse_bracket'])/4)
    return {'threshold':threshold,
            'rule':'geometric mean of normalized predicted MSE at the bracketing horizons, averaged geometrically over two calibration models',
            'calibration':records}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    directory = parser.parse_args().directory
    target = directory/'frozen-threshold.json'
    if target.exists():
        raise SystemExit('Threshold already frozen; use a fresh output directory.')
    target.write_text(json.dumps(calibrate(directory), indent=2)+'\n')
