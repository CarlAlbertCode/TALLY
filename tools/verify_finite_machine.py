"""Check an exported integer machine against a task transition table."""
import argparse
from collections import deque
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def verify(table, readout, start, task_table, task_start, alphabet=None):
    if not table or not readout or len(table) != len(task_table):
        raise ValueError("empty machine or token count mismatch")
    n = len(readout)
    if type(start) is not int or not 0 <= start < n:
        raise ValueError("invalid start state")
    if any(len(row) != n or any(type(v) is not int or not 0 <= v < n for v in row) for row in table):
        raise ValueError("invalid transition table")
    alphabet = list(range(len(table))) if alphabet is None else alphabet
    if not alphabet or any(type(t) is not int or not 0 <= t < len(table) for t in alphabet):
        raise ValueError("invalid alphabet")
    pair = {start: int(task_start)}
    queue = deque([start])
    transitions = 0
    while queue:
        s = queue.popleft()
        q = pair[s]
        if readout[s] != q:
            return dict(proved=False, reason="readout mismatch", state=s)
        for t in alphabet:
            target, expected = table[t][s], int(task_table[t][q])
            transitions += 1
            if target in pair:
                if pair[target] != expected:
                    return dict(proved=False, reason="transition conflict", state=s, token=t)
            else:
                pair[target] = expected
                queue.append(target)
    return dict(proved=True, reachable_states=len(pair), transitions_checked=transitions,
                one_to_one=len(set(pair.values())) == len(pair))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--certificate', type=Path, required=True)
    parser.add_argument('--task', required=True)
    args = parser.parse_args()
    from prove_all_lengths import task_transitions
    cert = json.loads(args.certificate.read_text())
    task, start = task_transitions(args.task)
    result = verify(cert['token_table'], cert['readout'], cert['start_state'], task.tolist(), start,
                    cert.get('alphabet'))
    print(json.dumps(result, indent=2))
    sys.exit(0 if result['proved'] else 1)
