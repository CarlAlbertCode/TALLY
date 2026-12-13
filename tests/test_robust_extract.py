"""The noise-tolerant extractor and its synthetic teachers, on small groups, before any real model."""
import pathlib, sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tools.robust_extract import extract, structure
from tools.synthetic_teachers import SyntheticTeacher

SMALL = dict(dev="cpu", m_prefix=600, len_range=(1, 10), n_rand=8, kmax=300)


def _witness(teacher, seed=3):
    W = np.random.default_rng(seed).integers(0, teacher.nt, (32, 40))
    return W, teacher.predict(W)


def test_exact_teacher_reproduces_the_benchmark_labels():
    from zoology.data.word_problems import build_word_problem
    pr = build_word_problem(group="s4", vocab_size=32, num_examples=8, input_seq_len=50, seed=5)
    assert np.array_equal(SyntheticTeacher("s4").run(pr.inputs.numpy()), pr.labels.numpy())


def test_errors_are_persistent_and_at_about_the_rate():
    t = SyntheticTeacher("s4", "flip", 0.1, seed=1)
    X = np.random.default_rng(0).integers(0, t.nt, (400, 30))
    a, b = t.run(X), t.run(X)
    assert np.array_equal(a, b)                                  # the same query always gets the same answer
    wrong = (a != SyntheticTeacher("s4").run(X)).mean()
    assert 0.07 < wrong < 0.13


def test_misread_letters_carry_into_every_continuation():
    t, e = SyntheticTeacher("s4", "input", 0.05, seed=2), SyntheticTeacher("s4")
    X = np.random.default_rng(1).integers(0, t.nt, (400, 40))
    bad = t.run(X) != e.run(X)
    first = bad.argmax(1)
    hit = bad.any(1)
    # once the state has diverged, later positions are mostly wrong too
    later = np.array([bad[i, first[i]:].mean() for i in np.nonzero(hit)[0]])
    assert later.mean() > 0.5


def test_robust_extraction_recovers_the_exact_automaton():
    t = SyntheticTeacher("s4")
    W, ref = _witness(t)
    r = extract(t, t.nt, W, ref, rho_grid=(0.1,), **SMALL)
    sel = r["primary"]
    assert sel is not None and sel["K"] == 24 and sel["agree"] == 1.0
    s = structure(sel, r["table"], t.T, t.s0)
    assert s["bijective"] and s["transitions_correct"] == 1.0 and s["outputs_correct"] == 1.0 and s["start_correct"]


def test_robust_survives_random_flips_that_split_the_faithful_arm():
    t = SyntheticTeacher("s4", "flip", 0.03, seed=4)
    W, ref = _witness(t)
    rob = extract(t, t.nt, W, ref, rho_grid=(0.1, 0.2, 0.3), **SMALL)
    fai = extract(t, t.nt, W, ref, faithful=True, **SMALL)["candidates"][0]
    sel = rob["secondary"]                  # 3% errors: no automaton can agree 0.999 with this teacher
    assert rob["primary"] is None and sel is not None and sel["K"] == 24
    s = structure(sel, rob["table"], t.T, t.s0)
    assert s["bijective"] and s["transitions_correct"] == 1.0 and s["outputs_correct"] == 1.0
    assert fai["K"] is None or fai["K"] > 24
