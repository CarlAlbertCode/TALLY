"""The comparison's scoring helpers, on a true group table, before any real model is scored."""
import pathlib, sys
import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tools.compare_extraction import internal_selection, internal_structure, score
from tools.synthetic_teachers import group_automaton


def _bfs(T, s0):
    order, words, front = {s0: 0}, [()], [s0]
    while front:
        nxt = []
        for s in front:
            for a in range(T.shape[0]):
                t = int(T[a, s])
                if t not in order:
                    order[t] = len(words)
                    words.append(words[order[s]] + (a,))
                    nxt.append(t)
        front = nxt
    inv = {j: s for s, j in order.items()}
    table = np.array([[order[int(T[a, inv[j]])] for j in range(len(words))] for a in range(T.shape[0])])
    return torch.from_numpy(table), words


def test_the_true_table_is_scored_as_exact():
    T, s0 = group_automaton("a4")
    table, words = _bfs(T, s0)
    s = internal_structure(table, words, T, s0)
    assert s == {"bijective": True, "transitions_correct": 1.0, "start_correct": True}


def test_a_wrong_transition_is_caught():
    T, s0 = group_automaton("a4")
    table, words = _bfs(T, s0)
    table[1, 3] = (table[1, 3] + 1) % table.shape[1]
    assert internal_structure(table, words, T, s0)["transitions_correct"] < 1.0


def test_score_separates_correctness_from_agreement():
    Y = np.zeros((2, 100), dtype=int)
    teacher = Y.copy()
    teacher[0, 10] = 5                        # the teacher is wrong once
    pred = Y.copy()                           # the prediction is right everywhere
    s = score(pred, Y, teacher)
    assert s["errors"] == 0 and s["tail_errors"] == 0 and s["agree_teacher"] == 1 - 1 / 200


def test_selection_rules():
    log = [{"status": "ok", "K": 60, "agree": 0.9988, "tol": 0.1},
           {"status": "ok", "K": 1, "agree": 0.02, "tol": 1.0},
           {"status": "inconsistent", "K": 30, "agree": 1.0, "tol": 0.4}]
    assert internal_selection(log, "k1b") is None
    assert internal_selection(log, "relative")["K"] == 60


def test_correct_transitions_do_not_imply_correct_outputs():
    from tools.compare_report import recovered, task_correct
    arm={'status':'ok','K':60,'structure':{'bijective':True,'transitions_correct':1.0,
           'start_correct':True,'outputs_correct':59/60}}
    assert recovered(arm,60)
    assert not task_correct(arm,60)
    arm['structure']['outputs_correct']=1.0
    assert task_correct(arm,60)
    arm['structure']['start_correct']=False
    assert not task_correct(arm,60)
