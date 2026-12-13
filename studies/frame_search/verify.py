"""Verify the stored product frames and their integer executors."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from tools.prove_all_lengths import task_transitions
from tools.verify_finite_machine import verify


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def enumerate_maps(permutations, signs):
    count, axes = permutations.shape
    if signs.shape != permutations.shape or not np.all(np.abs(signs) == 1):
        raise ValueError("Invalid signed map")
    if any(not np.array_equal(np.sort(p), np.arange(axes)) for p in permutations):
        raise ValueError("Token map is not a permutation")
    identity = (tuple(range(axes)), (1,) * axes)
    elements, index, rows = [identity], {identity: 0}, []
    for p, s in elements:
        row = []
        for a in range(count):
            nxt = (tuple(int(permutations[a, p[j]]) for j in range(axes)),
                   tuple(int(signs[a, p[j]] * s[j]) for j in range(axes)))
            if nxt not in index:
                index[nxt] = len(elements)
                elements.append(nxt)
            row.append(index[nxt])
        rows.append(row)
        if len(elements) > 10000:
            raise ValueError("Enumeration cap exceeded")
    return np.asarray(rows, dtype=np.int64).T


def frame_table(path):
    with np.load(path, allow_pickle=False) as data:
        frame, actions = data["frame"], data["actions"]
        permutations, signs = data["permutations"], data["signs"]
    assert np.issubdtype(permutations.dtype, np.integer)
    assert np.all((signs == -1) | (signs == 1))
    assert np.allclose(np.linalg.norm(frame, axis=0), 1, atol=1e-10)
    gram = np.abs(frame.T @ frame)
    np.fill_diagonal(gram, 0)
    half_separation = np.sqrt(max(0.0, 2 - 2 * gram.max())) / 2
    residual = max(np.linalg.norm(a @ frame - frame[:, p] * s, axis=0).max()
                   for a, p, s in zip(actions, permutations, signs))
    assert residual < half_separation
    return enumerate_maps(permutations, signs), float(residual), float(half_separation)


def task(order=None):
    truth, start = task_transitions("a5xz7")
    truth = np.asarray(truth, dtype=np.int64)
    if order is not None:
        truth = truth[np.asarray(order)]
    return truth, int(start)


def check(delta, readout, start, order=None):
    truth, initial = task(order)
    return verify(delta.tolist(), readout.tolist(), int(start), truth.tolist(), initial)


def task_names(delta, order=None):
    truth, initial = task(order)
    names = np.full(delta.shape[1], -1, dtype=np.int64)
    names[0] = initial
    pending = [0]
    for state in pending:
        for a in range(len(delta)):
            nxt = int(delta[a, state])
            if names[nxt] < 0:
                names[nxt] = truth[a, names[state]]
                pending.append(nxt)
    assert np.all(names >= 0)
    return names


def audit():
    provenance = load(HERE / "provenance.json")
    for relative, record in provenance["files"].items():
        assert sha(HERE / relative) == record["sha256"], relative
        if record.get("source") == "tally/tools/permframe.py":
            assert sha(ROOT / "tools/permframe.py") == record["source_sha256"]
    for relative, record in provenance["shared_inputs"].items():
        assert sha(ROOT / relative) == record["sha256"], relative
    cases = load(HERE / "cases.json")
    records = []
    for case in cases:
        record = load(HERE / case["record"])
        path = HERE / case["frame"]
        assert sha(path) == record["structure_sha256"]
        assert not record["old_frame_found"] and record["new_frame_found"]
        delta, residual, separation = frame_table(path)
        with np.load(HERE / case["executor"], allow_pickle=False) as data:
            assert np.array_equal(delta, data["delta"])
            readout, start = data["readout"], int(data["start"])
        order = record.get("token_order")
        result = check(delta, readout, start, order)
        assert result["proved"], (case["name"], result)
        assert delta.shape == (4, 420)
        assert len(np.unique(readout)) == 420
        bad = readout.copy()
        bad[start] = (int(bad[start]) + 1) % 420
        assert not check(delta, bad, start, order)["proved"]
        changed = delta.copy()
        changed[0, start] = (int(changed[0, start]) + 1) % 420
        assert not check(changed, readout, start, order)["proved"]
        if "input" in case:
            input_path = HERE / case["input"]
            assert sha(input_path) == record["input_sha256"]
            with np.load(input_path, allow_pickle=False) as data:
                basis, token_order, moved = data["basis"], data["token_order"], data["actions"]
            assert np.array_equal(token_order, order)
            assert np.allclose(basis.T @ basis, np.eye(len(basis)), atol=1e-12)
            with np.load(HERE / "records" / (case["base"] + ".npz"), allow_pickle=False) as data:
                original = data["actions"]
            expected = np.einsum("ji,ajk,kl->ail", basis, original[token_order], basis)
            assert np.allclose(expected, moved, atol=1e-12)
            with np.load(path, allow_pickle=False) as data:
                assert np.allclose(moved, data["actions"], atol=1e-12)
        records.append({"case": case["name"], "proved": True, "states": 420,
                        "transitions": 1680, "residual": residual,
                        "half_separation": separation})
    assert len(records) == 16
    return records


if __name__ == "__main__":
    rows = audit()
    print(json.dumps({"cases": len(rows), "raw_models": 3, "exact_examples": 1,
                      "coordinate_controls": 12, "all_proved": True,
                      "corruptions_rejected": 2 * len(rows)}, indent=2))
